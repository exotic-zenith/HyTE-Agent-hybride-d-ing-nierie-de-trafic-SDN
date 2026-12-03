"""Tests de contrat : les fixtures JSON partagees doivent rester lisibles.

Responsable : T1.

Chaque module est developpe contre des simulacres de ses voisins. Ces tests
rejouent les fixtures de `contracts/fixtures/` : si quelqu'un modifie une
structure echangee sans changer le numero de version, ils cassent
immediatement, avant l'integration.

Les fixtures se regenerent avec `python scripts/make_contracts.py`.
"""

from __future__ import annotations

import json
import os

import pytest

from hyte.contracts import (SCHEMA_VERSION, RoutingConfig, RoutingProposal,
                            Topology, TrafficMatrix, VerifStatus)
from hyte.m1_testbed.topology import builtin
from hyte.m4_verification.checks import check_proposal

FIXTURES = os.path.join(os.path.dirname(__file__), "..", "contracts", "fixtures")


def load(name: str):
    path = os.path.join(FIXTURES, name)
    if not os.path.exists(path):
        pytest.skip(f"fixture absente : {name} "
                    "(lancer `python scripts/make_contracts.py`)")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def test_schema_version_is_stable():
    """Le numero majeur ne change qu'avec l'accord de T1 et des deux modules."""
    assert SCHEMA_VERSION.startswith("1."), (
        "changer le numero majeur du contrat impose de prevenir tous les "
        "responsables de modules et de regenerer les fixtures")


def test_topology_fixture_round_trip():
    d = load("topology.json")
    topo = Topology.from_dict(d)
    assert topo.n_nodes > 0 and topo.n_links > 0
    assert Topology.from_dict(topo.to_dict()).to_dict() == topo.to_dict()


def test_traffic_matrix_fixture_round_trip():
    tm = TrafficMatrix.from_dict(load("traffic_matrix.json"))
    assert tm.total() > 0
    assert all(v >= 0 for v in tm.demands.values())


def test_proposal_fixture_is_consumable_by_verifier():
    """I3 : une proposition valide doit passer les controles de M4."""
    topo = Topology.from_dict(load("topology.json"))
    tm = TrafficMatrix.from_dict(load("traffic_matrix.json"))
    proposal = RoutingProposal.from_dict(load("routing_proposal.json"))

    assert proposal.schema_version.split(".")[0] == SCHEMA_VERSION.split(".")[0]
    assert proposal.splits, "une proposition vide n'est pas un contrat valide"
    violations = check_proposal(proposal, topo, dict(tm.demands))
    assert violations == [], f"fixture invalide : {[str(v) for v in violations]}"


def test_invalid_proposal_fixture_is_rejected():
    """La fixture invalide doit etre detectee, sinon le garde-fou est aveugle."""
    topo = Topology.from_dict(load("topology.json"))
    tm = TrafficMatrix.from_dict(load("traffic_matrix.json"))
    raw = load("routing_proposal_invalide.json")

    # le ratio nul remplace le NaN a la serialisation : on le remet
    raw["splits"][0]["paths"][0]["ratio"] = float("nan")
    proposal = RoutingProposal.from_dict(raw)
    violations = check_proposal(proposal, topo, dict(tm.demands))
    assert violations, "une proposition contenant un NaN doit etre refusee"


def test_config_fixture_is_installable():
    """I6 : la configuration doit se traduire en regles OpenFlow."""
    from hyte.m6_execution.openflow import (LabelAllocator, PortMap,
                                            build_install_plan)
    topo = Topology.from_dict(load("topology.json"))
    cfg = RoutingConfig.from_dict(load("routing_config.json"))
    plan = build_install_plan(cfg, topo, PortMap(topo), LabelAllocator())
    assert plan.phase2_groups, "aucun groupe a installer"
    for g in plan.phase2_groups:
        assert g.buckets and g.total_weight() > 0


def test_fallback_fixture_covers_all_pairs():
    """ENF-05 : le repli doit etre pret et complet a tout instant."""
    topo = Topology.from_dict(load("topology.json"))
    cfg = RoutingConfig.from_dict(load("ecmp_fallback.json"))
    expected = topo.n_nodes * (topo.n_nodes - 1)
    assert len(cfg.splits) == expected
    for s in cfg.splits:
        assert abs(s.ratio_sum() - 1.0) < 1e-6


def test_verification_report_fixture():
    d = load("verification_report.json")
    assert d["status"] in {s.value for s in VerifStatus}
    assert "mlu_final" in d and "lp_solve_ms" in d


def test_fixtures_match_current_topology():
    """Les fixtures doivent decrire la topologie embarquee, pas une variante."""
    fixture = Topology.from_dict(load("topology.json"))
    current = builtin("abilene")
    assert fixture.nodes == current.nodes
    assert {l.key for l in fixture.links} == {l.key for l in current.links}
