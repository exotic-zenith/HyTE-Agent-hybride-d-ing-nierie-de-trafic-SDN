"""M8 - L'agent hybride : boucle MAPE-K, modes et machine a etats.

Responsable : T1 (chef de projet, integrateur).

C'est le module qui met les autres bout a bout. Il implemente l'algorithme 4
de la conception :

    Monitor  : lire les compteurs                              (M6 -> M2)
    Analyze  : estimer la matrice de trafic                    (M2)
    Plan     : proposer (M3), verifier (M4), filtrer (M5)
    Execute  : installer la configuration retenue              (M6)
    Knowledge: journaliser et mettre a jour la memoire         (M8)

Les cinq modes (EF-17) activent des sous-ensembles de modules, ce qui donne
directement les bras de l'ablation demandee par la fiche :

    hybride    estimation + politique apprise + verification + garde-fou
    ia_seule   estimation + politique apprise (controle C1 seulement)
    ecmp       politique classique seule
    spf        plus court chemin
    oracle     PL sur la matrice reelle (borne)
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Dict, List, Optional, Tuple

from ..contracts import (EPS, Action, ApplyResult, ConfigOrigin,
                         DecisionRecord, EventType, LinkStatsSnapshot,
                         NetworkEvent, NetworkState, ODPair, RoutingConfig,
                         RoutingProposal, TMEstimate, Topology,
                         VerificationReport, VerifStatus)
from ..m2_perception.estimator import TomogravityEstimator
from ..m3_decision.baselines import (ECMPPolicy, OraclePolicy,
                                     ShortestPathPolicy)
from ..m4_verification.checks import (check_proposal, compute_mlu,
                                      rerouted_pairs, utilizations)
from ..m4_verification.checks import churn as churn_metric
from ..m4_verification.verifier import LPVerifier
from ..m5_shield.shield import SafetyShieldImpl, ShieldContext, ShieldParams
from ..m6_execution.backend import NetworkBackend
from .knowledge import KnowledgeBase


class Mode(str, Enum):
    HYBRID = "hybride"
    AI_ONLY = "ia_seule"
    ECMP = "ecmp"
    SPF = "spf"
    ORACLE = "oracle"


class AgentState(str, Enum):
    INIT = "initialisation"
    MONITORING = "surveillance"
    DECIDING = "decision"
    APPLYING = "application"
    FALLBACK = "repli"
    FROZEN = "gele"
    DEGRADED = "degrade"


@dataclass
class AgentConfig:
    """Parametres de la boucle de controle."""

    mode: Mode = Mode.HYBRID
    period_s: float = 5.0
    deadline_ratio: float = 0.8        # echeance = 0.8 * periode
    k_paths: int = 4
    max_buckets: int = 8
    lam: float = 0.1
    lp_time_limit_s: float = 0.5
    use_true_matrix: bool = False      # ablation A8 : matrice reelle
    run_id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])

    @property
    def deadline_s(self) -> float:
        return self.period_s * self.deadline_ratio


class HybridAgent:
    """L'agent hybride complet."""

    def __init__(self, backend: NetworkBackend, cfg: AgentConfig,
                 policy=None,
                 shield_params: Optional[ShieldParams] = None,
                 clock: Optional[Callable[[], float]] = None) -> None:
        self.backend = backend
        self.cfg = cfg
        self.clock = clock or time.monotonic

        topo = backend.get_topology()
        self.kb = KnowledgeBase(topo, k_paths=cfg.k_paths,
                                max_buckets=cfg.max_buckets)
        self.estimator = TomogravityEstimator()
        self.verifier = LPVerifier(self.kb.catalog, lam=cfg.lam,
                                   time_limit_s=cfg.lp_time_limit_s,
                                   max_buckets=cfg.max_buckets)
        self.shield = SafetyShieldImpl(shield_params or ShieldParams(),
                                       reproject=self._reproject,
                                       fallback_config=self.kb.ecmp)
        self.policy = policy or self._default_policy()

        self.state = AgentState.INIT
        self.cycle = 0
        self.frozen = False
        self.force_fallback = False
        self._pending_event: Optional[NetworkEvent] = None
        self._last_state: Optional[NetworkState] = None
        self._last_demands: Dict[ODPair, float] = {}
        self.true_demands: Optional[Dict[ODPair, float]] = None
        self.events_seen: List[NetworkEvent] = []

        backend.subscribe(self._on_event)

    # -----------------------------------------------------------------
    def _default_policy(self):
        if self.cfg.mode is Mode.ECMP:
            return ECMPPolicy(self.cfg.max_buckets)
        if self.cfg.mode is Mode.SPF:
            return ShortestPathPolicy()
        if self.cfg.mode is Mode.ORACLE:
            return OraclePolicy(self.kb.catalog,
                                time_limit_s=max(self.cfg.lp_time_limit_s, 5.0),
                                max_buckets=self.cfg.max_buckets)
        raise ValueError(
            f"le mode {self.cfg.mode.value!r} exige une politique apprise ; "
            "passez-la a HybridAgent(policy=...)")

    # -----------------------------------------------------------------
    def start(self) -> None:
        """Installe la configuration ECMP de depart."""
        self.backend.apply(self.kb.ecmp)
        self.kb.set_current(self.kb.ecmp)
        self.state = AgentState.MONITORING

    # -----------------------------------------------------------------
    def _on_event(self, event: NetworkEvent) -> None:
        """Callback du backend (I7). Un evenement declenche un cycle d'urgence."""
        self.events_seen.append(event)
        if event.type in (EventType.LINK_DOWN, EventType.LINK_UP):
            self._pending_event = event
            self.kb.update_topology(self.backend.get_topology())
            self.verifier.set_catalog(self.kb.catalog)
            self.shield.set_fallback(self.kb.ecmp)
            if hasattr(self.policy, "set_catalog"):
                self.policy.set_catalog(self.kb.catalog)

    # -----------------------------------------------------------------
    def _observe(self) -> NetworkState:
        """Monitor + Analyze."""
        stats = self.backend.get_link_stats(self.cfg.period_s)
        topo = self.backend.get_topology()
        if topo.n_links != self.kb.topology.n_links or \
                len(topo.active_links()) != len(self.kb.topology.active_links()):
            self.kb.update_topology(topo)
            self.verifier.set_catalog(self.kb.catalog)
            self.shield.set_fallback(self.kb.ecmp)
            if hasattr(self.policy, "set_catalog"):
                self.policy.set_catalog(self.kb.catalog)

        if self.cfg.use_true_matrix and self.true_demands is not None:
            tm = TMEstimate(dict(self.true_demands), 1.0, "matrice-reelle")
        else:
            tm = self.estimator.estimate(stats, self.kb.topology,
                                         self.kb.current,
                                         pairs=self.kb.pairs())
        return NetworkState(cycle=self.cycle, timestamp=self.clock(),
                            topology=self.kb.topology, tm=tm, stats=stats,
                            current_config=self.kb.current)

    # -----------------------------------------------------------------
    def _reproject(self, churn_max: float):
        """Rappel utilise par la regle R8 : re-projeter sous contrainte de churn."""
        if self._last_state is None or self._last_proposal is None:
            return None
        report, cfg = self.verifier.verify(
            self._last_proposal, self._last_state, self.kb.current,
            churn_max=churn_max)
        if cfg is None or report.status is VerifStatus.REJECTED:
            return None
        return cfg, (report.mlu_final if report.mlu_final is not None
                     else report.mlu_proposed or 0.0)

    _last_proposal: Optional[RoutingProposal] = None

    # -----------------------------------------------------------------
    def run_cycle(self, emergency: bool = False) -> DecisionRecord:
        """Un tour complet de la boucle MAPE-K (algorithme 4)."""
        t0 = self.clock()
        # Le surcout (ENF-02) se mesure en temps reel, jamais sur l'horloge
        # du backend : en simulation celle-ci n'avance pas pendant un cycle,
        # et toutes les latences seraient nulles.
        wall0 = time.perf_counter()
        lat: Dict[str, float] = {}
        self.cycle += 1
        self.state = AgentState.DECIDING

        # ---- Monitor + Analyze ---------------------------------------
        t = time.perf_counter()
        state = self._observe()
        lat["perception"] = (time.perf_counter() - t) * 1000.0
        self._last_state = state
        demands = state.demands()
        self._last_demands = demands
        self.kb.record_tm(demands)

        mlu_before = state.stats.mlu() if state.stats.links else 0.0
        if self.kb.current is not None and demands:
            mlu_before = compute_mlu(self.kb.current, self.kb.topology, demands)

        emergency = emergency or self._pending_event is not None
        self._pending_event = None

        # ---- Plan : proposer -----------------------------------------
        t = time.perf_counter()
        proposal = self.policy.propose(state)
        lat["politique"] = (time.perf_counter() - t) * 1000.0
        self._last_proposal = proposal

        # ---- Plan : verifier -----------------------------------------
        report: Optional[VerificationReport] = None
        candidate: Optional[RoutingConfig] = None
        t = time.perf_counter()
        if self.cfg.mode is Mode.HYBRID:
            report, candidate = self.verifier.verify(proposal, state,
                                                     self.kb.current)
        else:
            # modes sans verification : seul C1 protege le plan de donnees
            violations = check_proposal(proposal, self.kb.topology, demands,
                                        max_buckets=self.cfg.max_buckets)
            fatal = [v for v in violations if v.code.value == "C1_SCHEMA"]
            if fatal or not proposal.splits:
                report = VerificationReport(proposal.proposal_id,
                                            VerifStatus.REJECTED,
                                            tuple(violations))
            else:
                mlu = compute_mlu(proposal, self.kb.topology, demands)
                candidate = RoutingConfig(
                    version=self.kb.next_version(),
                    topology_id=self.kb.topology.topology_id,
                    splits=proposal.splits,
                    origin=(ConfigOrigin.RL if self.cfg.mode is Mode.AI_ONLY
                            else ConfigOrigin.ECMP),
                    predicted_mlu=mlu)
                report = VerificationReport(proposal.proposal_id,
                                            VerifStatus.ACCEPTED,
                                            tuple(violations),
                                            mlu_proposed=mlu, mlu_final=mlu)
        lat["verification"] = (time.perf_counter() - t) * 1000.0

        # ---- Plan : filtrer ------------------------------------------
        t = time.perf_counter()
        if self.cfg.mode is Mode.HYBRID:
            ctx = ShieldContext(
                cycle=self.cycle, now=self.clock(),
                # temps reel ecoule : c'est lui que l'echeance borne (R2)
                elapsed_s=time.perf_counter() - wall0,
                deadline_s=self.cfg.deadline_s,
                confidence=state.tm.confidence, mlu_current=mlu_before,
                emergency=emergency, frozen=self.frozen,
                force_fallback=self.force_fallback)
            decision = self.shield.evaluate(report, candidate,
                                            self.kb.current, ctx, demands)
        else:
            from ..contracts import ShieldDecision
            if candidate is None:
                decision = ShieldDecision(Action.FALLBACK, ("V1",), None)
            else:
                # le churn est mesure dans tous les modes, pas seulement en
                # hybride : sans cela l'ablation comparerait la stabilite de
                # l'hybride a un zero qui n'est qu'une absence de mesure.
                ch = (churn_metric(candidate, self.kb.current, demands)
                      if self.kb.current is not None else 0.0)
                decision = ShieldDecision(Action.APPLY, ("A0",), candidate,
                                          churn=ch, mlu_current=mlu_before,
                                          mlu_candidate=report.mlu_final)
        lat["garde_fou"] = (time.perf_counter() - t) * 1000.0

        # ---- Execute --------------------------------------------------
        t = time.perf_counter()
        applied: Optional[ApplyResult] = None
        if decision.action is Action.APPLY and decision.config is not None:
            self.state = AgentState.APPLYING
            applied = self.backend.apply(decision.config)
            if applied.ok:
                self.kb.set_current(decision.config)
            else:
                self.backend.apply(self.kb.ecmp)
                self.kb.set_current(self.kb.ecmp)
        elif decision.action is Action.FALLBACK:
            applied = self.backend.apply(self.kb.ecmp)
            self.kb.set_current(self.kb.ecmp)
            self.state = AgentState.FALLBACK
        lat["execution"] = (time.perf_counter() - t) * 1000.0

        if self.state is not AgentState.FALLBACK:
            self.state = AgentState.MONITORING

        # ---- Knowledge -------------------------------------------------
        mlu_after = (compute_mlu(self.kb.current, self.kb.topology, demands)
                     if self.kb.current else None)
        util = (utilizations(self.kb.current, self.kb.topology, demands)
                if self.kb.current else {})
        top = tuple(sorted(((f"{a}-{b}", v) for (a, b), v in util.items()),
                           key=lambda kv: -kv[1])[:3])
        n_rerouted = (rerouted_pairs(decision.config, self.kb.current, demands)
                      if decision.config is not None else 0)

        record = DecisionRecord(
            run_id=self.cfg.run_id, cycle=self.cycle, timestamp=self.clock(),
            mode=self.cfg.mode.value, action=decision.action,
            reasons=decision.reasons,
            verif_status=report.status if report else None,
            mlu_before=mlu_before,
            mlu_predicted=decision.mlu_candidate,
            mlu_after=mlu_after, churn=decision.churn,
            config_version=(self.kb.current.version if self.kb.current else None),
            confidence=state.tm.confidence,
            latencies_ms={**lat,
                          "total": (time.perf_counter() - wall0) * 1000.0},
            top_links=top, rerouted_pairs=n_rerouted)
        self.kb.record_decision(record)

        # ---- R9 : controle apres application ----------------------------
        if (self.cfg.mode is Mode.HYBRID and decision.action is Action.APPLY
                and mlu_after is not None):
            post = self.shield.observe_after_apply(mlu_after, self.clock())
            if post is not None and post.action is Action.FALLBACK:
                self.backend.apply(self.kb.ecmp)
                self.kb.set_current(self.kb.ecmp)
                self.state = AgentState.FALLBACK

        # ---- sortie de repli ---------------------------------------------
        if self.cfg.mode is Mode.HYBRID and self.shield.in_fallback:
            self.shield.note_shadow_proposal(
                report is not None and report.status is not VerifStatus.REJECTED)
            if self.shield.can_exit_fallback(self.clock()):
                self.shield.state.in_fallback = False
                self.state = AgentState.MONITORING

        return record

    # -----------------------------------------------------------------
    #  Commandes operateur (EF-19)
    # -----------------------------------------------------------------
    def set_mode(self, mode: Mode, policy=None) -> None:
        self.cfg.mode = mode
        self.policy = policy or self._default_policy()

    def freeze(self) -> None:
        self.frozen = True
        self.state = AgentState.FROZEN

    def unfreeze(self) -> None:
        self.frozen = False
        self.state = AgentState.MONITORING

    def trigger_fallback(self) -> None:
        self.force_fallback = True

    def clear_fallback(self) -> None:
        self.force_fallback = False

    # -----------------------------------------------------------------
    def summary(self) -> Dict[str, object]:
        """Vue synthetique, utilisee par le tableau de bord et les tests."""
        recs = self.kb.decisions
        applied = [r for r in recs if r.action is Action.APPLY]
        return {
            "run_id": self.cfg.run_id,
            "mode": self.cfg.mode.value,
            "state": self.state.value,
            "cycles": len(recs),
            "applies": len(applied),
            "holds": len([r for r in recs if r.action is Action.HOLD]),
            "fallbacks": len([r for r in recs if r.action is Action.FALLBACK]),
            "mean_mlu": (sum(r.mlu_after for r in recs if r.mlu_after is not None)
                         / max(len([r for r in recs if r.mlu_after is not None]), 1)),
            **self.kb.stats(),
        }
