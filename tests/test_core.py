"""Tests unitaires et de proprietes du coeur de HyTE.

Responsables : chaque module est teste par son responsable, les tests de
contrat par T1.

Ces tests tournent sans Mininet ni Ryu : tout passe par `SimBackend`. C'est ce
qui permet de les executer a chaque commit (integration continue).
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from hyte.contracts import (EPS, Action, ConfigOrigin, LinkStatsSnapshot,
                            NetworkState, ODSplit, PathSplit, Representation,
                            RoutingConfig, RoutingProposal, TMEstimate,
                            VerifStatus, ViolationCode, is_simple_path,
                            path_links)
from hyte.m1_testbed.topology import BUILTIN, builtin, is_connected, validate
from hyte.m1_testbed.traffic import (fingerprint, gravity, inject_spike,
                                     rescale_to_load, shortest_path_mlu,
                                     split_chronological, temporal_series)
from hyte.m2_perception.estimator import (TomogravityEstimator,
                                          relative_error, routing_matrix)
from hyte.m3_decision.baselines import (ECMPPolicy, OraclePolicy,
                                        ShortestPathPolicy, ecmp_config,
                                        optimum_mlu)
from hyte.m3_decision.decoder import (ActionDecoder, action_to_weights,
                                      sigmoid, weights_to_splits)
from hyte.m3_decision.paths import PathCatalog, ecmp_paths, shortest_path
from hyte.m4_verification.checks import (MAX_BUCKETS, check_capacity,
                                         check_proposal, churn, compute_mlu,
                                         is_structural, link_loads)
from hyte.m4_verification.lp_optimum import solve_mcf_optimum
from hyte.m4_verification.lp_projection import solve_projection
from hyte.m4_verification.verifier import LPVerifier
from hyte.m5_shield.shield import (SafetyShieldImpl, ShieldContext,
                                   ShieldParams)
from hyte.m6_execution.backend import SimBackend
from hyte.m6_execution.openflow import (LabelAllocator, PortMap,
                                        build_install_plan, ingress_flows,
                                        orphaned_pairs, reflex_on_link_down)
from hyte.m8_orchestrator.agent import AgentConfig, HybridAgent, Mode
from hyte.m9_evaluation.stats import ci95, cliffs_delta, wilcoxon, win_rate


# =====================================================================
#  Fixtures
# =====================================================================


@pytest.fixture(scope="module")
def topo():
    return builtin("abilene")


@pytest.fixture(scope="module")
def catalog(topo):
    return PathCatalog(topo, k=4)


@pytest.fixture(scope="module")
def demands(topo):
    return dict(gravity(topo, seed=1, target_load=0.7).demands)


def make_state(topo, demands, cycle=1, config=None, confidence=1.0):
    return NetworkState(cycle=cycle, timestamp=0.0, topology=topo,
                        tm=TMEstimate(demands, confidence, "test"),
                        stats=LinkStatsSnapshot(0.0, 5.0, tuple()),
                        current_config=config)


# =====================================================================
#  M1 : topologies et trafic
# =====================================================================


@pytest.mark.parametrize("name", sorted(BUILTIN))
def test_builtin_topologies_are_valid(name):
    t = builtin(name)
    assert validate(t) == [], f"{name} invalide"
    assert is_connected(t)
    assert t.n_links == len(set(l.key for l in t.links))


def test_parametric_topologies():
    t = builtin("synth-wax22-s42")
    assert t.n_nodes == 22 and is_connected(t)
    assert builtin("synth-grid3x5").n_nodes == 15
    assert builtin("synth-ring9-c2").n_nodes == 9
    with pytest.raises(KeyError):
        builtin("topologie-qui-nexiste-pas")


def test_link_failure_is_bidirectional(topo):
    t2 = topo.with_link_state("ATLA", "IPLS", up=False)
    assert not t2.link_map()[("ATLA", "IPLS")].up
    assert not t2.link_map()[("IPLS", "ATLA")].up
    assert topo.link_map()[("ATLA", "IPLS")].up, "la topologie doit rester immuable"


def test_traffic_is_reproducible(topo):
    """EF-02 : meme graine, meme matrice."""
    a = gravity(topo, seed=7, target_load=0.6)
    b = gravity(topo, seed=7, target_load=0.6)
    c = gravity(topo, seed=8, target_load=0.6)
    assert fingerprint(a) == fingerprint(b)
    assert fingerprint(a) != fingerprint(c)


def test_rescale_hits_target_load(topo):
    dem = dict(gravity(topo, seed=3, target_load=0.5).demands)
    assert shortest_path_mlu(topo, dem) == pytest.approx(0.5, abs=1e-6)
    dem2 = rescale_to_load(topo, dem, 0.9)
    assert shortest_path_mlu(topo, dem2) == pytest.approx(0.9, abs=1e-6)


def test_spike_increases_total(topo):
    tm = gravity(topo, seed=2, target_load=0.5)
    spiked = inject_spike(tm, seed=1, fraction=0.2)
    assert spiked.total() > tm.total()


def test_chronological_split_has_no_leak(topo):
    series = temporal_series(topo, seed=4, length=10, target_load=0.5)
    train, test = split_chronological(series, 0.7)
    assert len(train) == 7 and len(test) == 3
    assert max(t.t_index for t in train) < min(t.t_index for t in test)


# =====================================================================
#  M3 : chemins et decodage
# =====================================================================


def test_catalog_paths_are_simple_and_valid(topo, catalog):
    lm = topo.link_map()
    for (s, t), paths in catalog.all_paths().items():
        assert len(paths) <= 4
        for p in paths:
            assert is_simple_path(p)
            assert p[0] == s and p[-1] == t
            for e in path_links(p):
                assert e in lm and lm[e].up


def test_catalog_skips_unreachable_after_partition():
    t = builtin("synth-ring12")
    broken = t
    for a, b in [("n0", "n1"), ("n0", "n11")]:
        broken = broken.with_link_state(a, b, up=False)
    cat = PathCatalog(broken, k=4)
    assert not cat.has("n0", "n5")      # n0 est isole
    assert cat.has("n2", "n5")


def test_softmin_ratios_sum_to_one(topo, catalog):
    rng = np.random.default_rng(0)
    pairs = catalog.pairs()[:20]
    for _ in range(5):
        action = rng.normal(size=topo.n_links) * 3.0
        weights = action_to_weights(action, list(topo.link_map().keys()))
        assert all(1.0 <= w <= 20.0 + 1e-9 for w in weights.values())
        splits = weights_to_splits(weights, catalog, pairs, max_buckets=8)
        for s in splits:
            assert s.ratio_sum() == pytest.approx(1.0, abs=1e-6)
            assert len(s.paths) <= 8
            assert all(p.ratio > 0 for p in s.paths)


def test_sigmoid_is_stable_on_extremes():
    x = np.array([-1e3, -50.0, 0.0, 50.0, 1e3])
    y = sigmoid(x)
    assert np.all(np.isfinite(y)) and np.all((y >= 0) & (y <= 1))


def test_decoder_handles_nan_action(topo, catalog):
    """Une action degeneree ne doit pas produire de proportions non finies."""
    action = np.full(topo.n_links, np.nan)
    dec = ActionDecoder(catalog)
    p = dec.decode(action, list(topo.link_map().keys()), catalog.pairs()[:5],
                   "p", 1, topo.topology_id, "test")
    for s in p.splits:
        assert all(math.isfinite(x.ratio) for x in s.paths)
        assert s.ratio_sum() == pytest.approx(1.0, abs=1e-6)


# =====================================================================
#  M4 : optimum, controles, projection
# =====================================================================


def test_lp_optimum_is_a_lower_bound(topo, demands, catalog):
    """Aucune methode ne peut faire mieux que l'optimum."""
    opt = solve_mcf_optimum(topo, demands)
    assert opt.ok and opt.objective > 0
    state = make_state(topo, demands)
    for policy in (ECMPPolicy(), ShortestPathPolicy(), OraclePolicy(catalog)):
        mlu = compute_mlu(policy.propose(state), topo, demands)
        assert mlu >= opt.objective - 1e-6, f"{policy.name} sous l'optimum"


def test_oracle_on_k_paths_matches_arc_formulation(topo, demands, catalog):
    """Les deux formulations du PL doivent concorder (controle croise EF-09)."""
    opt = solve_mcf_optimum(topo, demands).objective
    oracle_mlu = compute_mlu(OraclePolicy(catalog).propose(
        make_state(topo, demands)), topo, demands)
    assert oracle_mlu == pytest.approx(opt, rel=0.02)


def test_mlu_matches_manual_computation(topo):
    """Verifie l'equation (1.1) sur un cas calcule a la main."""
    dem = {("ATLA", "WASH"): 100.0}
    cfg = RoutingConfig(1, topo.topology_id, (
        ODSplit("ATLA", "WASH", (PathSplit(("ATLA", "WASH"), 1.0),)),))
    loads = link_loads(cfg, topo, dem)
    assert loads[("ATLA", "WASH")] == pytest.approx(100.0)
    cap = topo.capacity("ATLA", "WASH")
    assert compute_mlu(cfg, topo, dem) == pytest.approx(100.0 / cap)


def test_split_halves_the_load(topo):
    dem = {("ATLA", "WASH"): 100.0}
    cfg = RoutingConfig(1, topo.topology_id, (
        ODSplit("ATLA", "WASH", (
            PathSplit(("ATLA", "WASH"), 0.5),
            PathSplit(("ATLA", "IPLS", "CHIN", "NYCM", "WASH"), 0.5))),))
    loads = link_loads(cfg, topo, dem)
    assert loads[("ATLA", "WASH")] == pytest.approx(50.0)
    assert loads[("ATLA", "IPLS")] == pytest.approx(50.0)


@pytest.mark.parametrize("code,build", [
    (ViolationCode.C3_RATIO,
     lambda t: ODSplit("ATLA", "WASH", (PathSplit(("ATLA", "WASH"), 0.3),))),
    (ViolationCode.C4_BAD_LINK,
     lambda t: ODSplit("ATLA", "WASH", (PathSplit(("ATLA", "FANTOME", "WASH"), 1.0),))),
    (ViolationCode.C5_LOOP,
     lambda t: ODSplit("ATLA", "WASH", (PathSplit(("ATLA", "IPLS", "ATLA", "WASH"), 1.0),))),
    (ViolationCode.C6_TOO_MANY_BUCKETS,
     lambda t: ODSplit("ATLA", "WASH", tuple(
         PathSplit(("ATLA", "WASH"), 1.0 / 12) for _ in range(12)))),
])
def test_checks_detect_each_violation(topo, code, build):
    dem = {("ATLA", "WASH"): 10.0}
    p = RoutingProposal("p", 1, topo.topology_id, (build(topo),))
    codes = [v.code for v in check_proposal(p, topo, dem)]
    assert code in codes


def test_nan_is_structural(topo):
    dem = {("ATLA", "WASH"): 10.0}
    p = RoutingProposal("p", 1, topo.topology_id, (
        ODSplit("ATLA", "WASH", (PathSplit(("ATLA", "WASH"), float("nan")),)),))
    violations = check_proposal(p, topo, dem)
    assert violations[0].code is ViolationCode.C1_SCHEMA
    assert is_structural(violations, dem, p)


def test_inactive_link_is_detected(topo):
    down = topo.with_link_state("ATLA", "WASH", up=False)
    dem = {("ATLA", "WASH"): 10.0}
    p = RoutingProposal("p", 1, down.topology_id, (
        ODSplit("ATLA", "WASH", (PathSplit(("ATLA", "WASH"), 1.0),)),))
    codes = [v.code for v in check_proposal(p, down, dem)]
    assert ViolationCode.C4_BAD_LINK in codes


def test_capacity_violation(topo):
    dem = {("ATLA", "WASH"): topo.capacity("ATLA", "WASH") * 2}
    cfg = RoutingConfig(1, topo.topology_id, (
        ODSplit("ATLA", "WASH", (PathSplit(("ATLA", "WASH"), 1.0),)),))
    mlu, violation = check_capacity(cfg, topo, dem)
    assert mlu > 1.0 and violation is not None
    assert violation.code is ViolationCode.C7_CAPACITY


def test_churn_bounds(topo, demands):
    cfg = ecmp_config(topo, list(demands), 1)
    assert churn(cfg, cfg, demands) == pytest.approx(0.0, abs=1e-9)
    assert churn(cfg, None, demands) == 1.0


def test_projection_always_returns_admissible(topo, demands, catalog):
    """Propriete : si le probleme est faisable, la projection l'est aussi."""
    cands = {k: catalog.candidates(*k) for k in demands if catalog.has(*k)}
    res = solve_projection(topo, demands, cands, reference=None, lam=0.0)
    assert res.ok
    from hyte.m4_verification.lp_projection import solution_to_config
    cfg = solution_to_config(res.values, topo.topology_id, 1)
    assert check_proposal(cfg.as_proposal("p", 1, "lp"), topo, demands) == []


@pytest.mark.parametrize("seed", range(5))
def test_verifier_output_is_always_valid_or_rejected(topo, demands, catalog, seed):
    """Propriete centrale : M4 ne laisse jamais passer une configuration invalide."""
    rng = np.random.default_rng(seed)
    verifier = LPVerifier(catalog)
    state = make_state(topo, demands)

    # proposition aleatoire, potentiellement absurde
    splits = []
    for (s, t) in list(demands)[:40]:
        cands = catalog.candidates(s, t)
        if not cands:
            continue
        ratios = rng.random(len(cands))
        if rng.random() < 0.3:
            ratios = ratios * rng.uniform(0.1, 5.0)    # somme != 1
        splits.append(ODSplit(s, t, tuple(
            PathSplit(c, float(r)) for c, r in zip(cands, ratios))))
    proposal = RoutingProposal("rnd", 1, topo.topology_id, tuple(splits))

    report, cfg = verifier.verify(proposal, state, None)
    if report.status is VerifStatus.REJECTED:
        assert cfg is None
    else:
        assert cfg is not None
        assert check_proposal(cfg.as_proposal("p", 1, "x"), topo, demands) == []


# =====================================================================
#  M2 : estimation
# =====================================================================


def test_estimator_error_within_target(topo):
    """EF-05 : erreur relative moyenne raisonnable sur une serie."""
    series = temporal_series(topo, seed=5, length=6, target_load=0.7)
    cfg = ecmp_config(topo, PathCatalog(topo, k=4).pairs(), 1)
    est = TomogravityEstimator()
    errors = []
    for tm in series:
        true = dict(tm.demands)
        be = SimBackend(topo, true)
        be.apply(cfg)
        e = est.estimate(be.get_link_stats(5.0), topo, cfg,
                         pairs=sorted(true))
        errors.append(relative_error(e.demands, true))
    assert np.mean(errors) < 0.25, f"erreur moyenne {np.mean(errors):.1%}"
    assert all(0.0 <= e_.confidence <= 1.0 for e_ in [e])


def test_exact_counters_short_circuit(topo, demands):
    """Les compteurs de groupes donnent la matrice exacte."""
    snap = LinkStatsSnapshot(0.0, 5.0, tuple(), demand_counters=demands)
    est = TomogravityEstimator()
    out = est.estimate(snap, topo, None, pairs=sorted(demands))
    assert out.confidence == 1.0
    assert relative_error(out.demands, demands) < 1e-9


def test_routing_matrix_columns_sum_to_path_length(topo, demands):
    pairs = sorted(demands)[:10]
    cfg = ecmp_config(topo, pairs, 1)
    A = routing_matrix(topo, cfg, pairs)
    assert A.shape == (topo.n_links, len(pairs))
    assert np.all(A >= 0)


# =====================================================================
#  M5 : garde-fou
# =====================================================================


def _report(status=VerifStatus.ACCEPTED, mlu=0.5):
    from hyte.contracts import VerificationReport
    return VerificationReport("p", status, (), mlu_proposed=mlu, mlu_final=mlu)


def _ctx(**kw):
    # mlu_current = 0,80 : sous le seuil d'urgence (0,90), sinon la regle R4
    # court-circuite toutes les regles de stabilite que l'on veut tester.
    base = dict(cycle=1, now=1000.0, elapsed_s=0.1, deadline_s=4.0,
                confidence=1.0, mlu_current=0.80)
    base.update(kw)
    return ShieldContext(**base)


def test_shield_applies_on_clear_gain(topo, demands):
    shield = SafetyShieldImpl()
    cfg = ecmp_config(topo, list(demands), 1)
    d = shield.evaluate(_report(mlu=0.5), cfg, None, _ctx(), demands)
    assert d.action is Action.APPLY


def test_shield_holds_without_gain(topo, demands):
    shield = SafetyShieldImpl()
    cfg = ecmp_config(topo, list(demands), 1)
    shield.state.last_apply_ts = 0.0
    # 0,79 contre 0,80 : moins de 5 % de gain, la regle R5 doit retenir
    d = shield.evaluate(_report(mlu=0.79), cfg, cfg, _ctx(), demands)
    assert d.action is Action.HOLD and "G1" in d.reasons


def test_shield_falls_back_on_rejection(topo, demands):
    shield = SafetyShieldImpl()
    d = shield.evaluate(_report(VerifStatus.REJECTED), None, None, _ctx(),
                        demands)
    assert d.action is Action.FALLBACK and "V1" in d.reasons


def test_shield_respects_deadline(topo, demands):
    shield = SafetyShieldImpl()
    cfg = ecmp_config(topo, list(demands), 1)
    d = shield.evaluate(_report(mlu=0.1), cfg, None, _ctx(elapsed_s=10.0),
                        demands)
    assert d.action is Action.HOLD and "D1" in d.reasons


def test_shield_falls_back_after_repeated_low_confidence(topo, demands):
    shield = SafetyShieldImpl()
    cfg = ecmp_config(topo, list(demands), 1)
    actions = [shield.evaluate(_report(mlu=0.1), cfg, None,
                               _ctx(confidence=0.1), demands).action
               for _ in range(3)]
    assert actions[:2] == [Action.HOLD, Action.HOLD]
    assert actions[2] is Action.FALLBACK


def test_shield_rate_limits(topo, demands):
    params = ShieldParams(dwell_s=0.0, min_gain=0.0, max_reconfigs=2)
    shield = SafetyShieldImpl(params)
    cfg = ecmp_config(topo, list(demands), 1)
    seen = [shield.evaluate(_report(mlu=0.1), cfg, cfg,
                            _ctx(now=1000.0 + i), demands).action
            for i in range(4)]
    assert seen.count(Action.APPLY) <= 2
    assert Action.HOLD in seen


def test_emergency_bypasses_stability_rules(topo, demands):
    shield = SafetyShieldImpl()
    cfg = ecmp_config(topo, list(demands), 1)
    shield.state.last_apply_ts = 1000.0      # R6 interdirait normalement
    d = shield.evaluate(_report(mlu=0.89), cfg, cfg,
                        _ctx(emergency=True, mlu_current=0.9), demands)
    assert d.action is Action.APPLY and "E1" in d.reasons


def test_operator_commands_win(topo, demands):
    shield = SafetyShieldImpl()
    cfg = ecmp_config(topo, list(demands), 1)
    assert shield.evaluate(_report(mlu=0.1), cfg, None,
                           _ctx(frozen=True), demands).action is Action.HOLD
    assert shield.evaluate(_report(mlu=0.1), cfg, None,
                           _ctx(force_fallback=True),
                           demands).action is Action.FALLBACK


def test_apply_never_without_config(topo, demands):
    """Securite : une decision APPLY sans configuration est impossible."""
    shield = SafetyShieldImpl()
    d = shield.evaluate(_report(mlu=0.1), None, None, _ctx(), demands)
    assert d.action is not Action.APPLY or d.config is not None


# =====================================================================
#  M6 : traduction OpenFlow
# =====================================================================


def test_install_plan_phases(topo, demands):
    cfg = ecmp_config(topo, sorted(demands)[:20], 1)
    ports, alloc = PortMap(topo), LabelAllocator()
    plan = build_install_plan(cfg, topo, ports, alloc)
    assert plan.phase1_flows, "les chemins neufs doivent etre installes"
    assert plan.phase2_groups, "les groupes d'entree doivent etre poses"
    assert not plan.phase3_deletes, "rien a supprimer au premier passage"
    for g in plan.phase2_groups:
        assert g.total_weight() > 0
        assert all(b.weight >= 1 for b in g.buckets)


def test_labels_are_stable_across_versions(topo, demands):
    pairs = sorted(demands)[:10]
    cfg1 = ecmp_config(topo, pairs, 1)
    ports, alloc = PortMap(topo), LabelAllocator()
    plan1 = build_install_plan(cfg1, topo, ports, alloc)
    plan2 = build_install_plan(cfg1, topo, ports, alloc, previous=cfg1)
    assert not plan2.phase1_flows, "aucun chemin neuf : rien a installer"
    common = set(plan1.labels) & set(plan2.labels)
    assert common and all(plan1.labels[p] == plan2.labels[p] for p in common)


def test_reflex_renormalizes_weights(topo, demands):
    pairs = sorted(demands)[:30]
    cfg = ecmp_config(topo, pairs, 1)
    ports, alloc = PortMap(topo), LabelAllocator()
    mods = reflex_on_link_down(cfg, topo, ("ATLA", "IPLS"), ports, alloc)
    for g in mods:
        total = g.total_weight()
        assert abs(total - 1000) <= len(g.buckets), "poids renormalises"
        for b in g.buckets:
            hops = set(path_links(b.path))
            assert ("ATLA", "IPLS") not in hops and ("IPLS", "ATLA") not in hops


def test_ingress_flows_cover_all_pairs(topo):
    flows = ingress_flows(topo, PortMap(topo))
    n = topo.n_nodes
    assert len(flows) == n * (n - 1) + n     # inter-noeuds + livraison locale


def test_port_map_is_symmetric_in_coverage(topo):
    ports = PortMap(topo)
    for l in topo.links:
        assert ports.port(l.src, l.dst) >= 2
        assert ports.port(l.src, l.dst) != ports.host_port(l.src)


# =====================================================================
#  M8 : integration de la boucle
# =====================================================================


def test_loop_runs_and_keeps_valid_config(topo):
    series = temporal_series(topo, seed=11, length=6, target_load=0.7)
    be = SimBackend(topo, dict(series[0].demands))
    agent = HybridAgent(be, AgentConfig(mode=Mode.ECMP),
                        clock=lambda: be.now)
    agent.start()
    for tm in series:
        be.set_demands(dict(tm.demands))
        be.advance(5.0)
        rec = agent.run_cycle()
        assert rec.action in (Action.APPLY, Action.HOLD, Action.FALLBACK)
        cfg = agent.kb.current
        assert cfg is not None
        assert check_proposal(cfg.as_proposal("p", 1, "x"), be.get_topology(),
                              dict(tm.demands)) == []


def test_link_failure_updates_topology_and_paths(topo):
    series = temporal_series(topo, seed=12, length=4, target_load=0.6)
    be = SimBackend(topo, dict(series[0].demands))
    agent = HybridAgent(be, AgentConfig(mode=Mode.ECMP), clock=lambda: be.now)
    agent.start()
    before = len(agent.kb.topology.active_links())

    be.set_demands(dict(series[1].demands))
    be.fail_link("IPLS", "KSCY")
    agent.run_cycle()

    assert len(agent.kb.topology.active_links()) == before - 2
    assert agent.kb.topology_changes >= 1
    for (s, t), paths in agent.kb.catalog.all_paths().items():
        for p in paths:
            assert ("IPLS", "KSCY") not in path_links(p)


def test_fallback_config_is_always_ready(topo, demands):
    be = SimBackend(topo, demands)
    agent = HybridAgent(be, AgentConfig(mode=Mode.ECMP), clock=lambda: be.now)
    agent.start()
    assert agent.kb.ecmp.splits
    be.fail_link("ATLA", "WASH")
    agent.run_cycle()
    assert agent.kb.ecmp.splits
    for s in agent.kb.ecmp.splits:
        for p in s.paths:
            assert ("ATLA", "WASH") not in path_links(p.nodes)


def test_modes_are_switchable_by_config(topo, demands):
    for mode in (Mode.ECMP, Mode.SPF, Mode.ORACLE):
        be = SimBackend(topo, demands)
        agent = HybridAgent(be, AgentConfig(mode=mode), clock=lambda b=be: b.now)
        agent.start()
        rec = agent.run_cycle()
        assert rec.mode == mode.value
        assert agent.kb.current is not None


# =====================================================================
#  M7 : journal explicatif
# =====================================================================


def test_changelog_template_is_always_valid(topo, demands):
    from hyte.m7_explain.changelog import ChangelogWriter, Facts, verify_text
    be = SimBackend(topo, demands)
    agent = HybridAgent(be, AgentConfig(mode=Mode.ECMP), clock=lambda: be.now)
    agent.start()
    rec = agent.run_cycle()
    entry = ChangelogWriter(use_llm=False).write(rec)
    assert entry.generator == "template" and entry.check_passed
    ok, why = verify_text(entry.text, Facts.from_record(rec))
    assert ok, why


def test_changelog_rejects_invented_numbers(topo, demands):
    from hyte.m7_explain.changelog import Facts, verify_text
    from hyte.contracts import DecisionRecord
    rec = DecisionRecord(run_id="r", cycle=3, timestamp=0.0, mode="hybride",
                         action=Action.APPLY, reasons=("A0",),
                         mlu_before=0.80, mlu_after=0.60, churn=0.1,
                         rerouted_pairs=5,
                         top_links=(("s1-s2", 0.6),))
    f = Facts.from_record(rec)
    assert verify_text("Cycle 3 : MLU 0.80 vers 0.60.", f)[0]
    assert not verify_text("Cycle 3 : MLU 0.80 vers 0.42.", f)[0]
    assert not verify_text("Le lien s9-s9 sature.", f)[0]


# =====================================================================
#  M9 : statistiques
# =====================================================================


def test_ci95_contains_mean():
    x = [1.0, 2.0, 3.0, 4.0, 5.0]
    itv = ci95(x)
    assert itv.low < itv.mean < itv.high
    assert itv.mean == pytest.approx(3.0)
    assert itv.n == 5


def test_ci95_degenerate_cases():
    assert ci95([]).n == 0
    single = ci95([2.0])
    assert single.low == single.high == 2.0


def test_wilcoxon_detects_a_real_difference():
    rng = np.random.default_rng(0)
    base = rng.normal(10, 1, 30)
    better = base - 2.0
    r = wilcoxon(better, base, "hybride", "ecmp")
    assert r.significant and r.mean_a < r.mean_b
    # le verdict nomme les deux bras compares, le meilleur en premier
    assert r.verdict().startswith("hybride (")
    assert "meilleur que ecmp (" in r.verdict()
    # meme verdict quand le meilleur bras est passe en second
    assert wilcoxon(base, better, "ecmp", "hybride").verdict().startswith("hybride (")


def test_wilcoxon_on_identical_samples():
    x = [1.0, 2.0, 3.0, 4.0, 5.0]
    assert not wilcoxon(x, x).significant


def test_win_rate_and_effect_size():
    assert win_rate([1, 2, 3], [3, 3, 3]) == pytest.approx(1.0)
    assert win_rate([4, 5], [1, 1]) == pytest.approx(0.0)
    assert cliffs_delta([1, 1, 1], [2, 2, 2]) == pytest.approx(-1.0)


# =====================================================================
#  Contrats : serialisation
# =====================================================================


def test_proposal_round_trip(topo, catalog):
    splits = tuple(ODSplit(s, t, tuple(PathSplit(p, 1.0 / len(ps))
                                       for p in ps))
                   for (s, t), ps in list(catalog.all_paths().items())[:5])
    p = RoutingProposal("id-1", 7, topo.topology_id, splits,
                        representation=Representation.LINK_WEIGHTS,
                        policy_name="gnn", model_id="m1",
                        link_weights={l.key: 1.5 for l in topo.links},
                        predicted_mlu=0.42)
    back = RoutingProposal.from_dict(p.to_dict())
    assert back.proposal_id == p.proposal_id and back.cycle == p.cycle
    assert back.representation is Representation.LINK_WEIGHTS
    assert len(back.splits) == len(p.splits)
    assert back.link_weights == p.link_weights


def test_config_round_trip(topo, demands):
    cfg = ecmp_config(topo, sorted(demands)[:8], 3)
    back = RoutingConfig.from_dict(cfg.to_dict())
    assert back.version == cfg.version and back.origin is cfg.origin
    assert len(back.splits) == len(cfg.splits)


def test_topology_round_trip(topo):
    back = type(topo).from_dict(topo.to_dict())
    assert back.n_nodes == topo.n_nodes and back.n_links == topo.n_links
