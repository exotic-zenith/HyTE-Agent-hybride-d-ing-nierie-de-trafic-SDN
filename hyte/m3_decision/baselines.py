"""M3 - Politiques classiques : ECMP, plus court chemin, oracle PL.

Responsable : T3 (references et evaluation), avec T5 pour l'oracle.

La fiche impose une methode classique de reference et, quand elle existe, une
borne. On en fournit trois :

* `ECMPPolicy` : partage egal entre les plus courts chemins de meme cout. C'est
  la reference classique **et** le mode de repli du garde-fou.
* `ShortestPathPolicy` : tout sur un seul plus court chemin. Reference basse.
* `OraclePolicy` : resout le PL de flot multi-produits sur la matrice reelle.
  C'est la borne : aucune methode ne peut faire mieux.

Les trois exposent la meme interface `propose(state) -> RoutingProposal` que la
politique apprise, ce qui permet a l'orchestrateur de changer de mode par
configuration, sans modifier le code (EF-17).
"""

from __future__ import annotations

import time
from typing import Dict, List, Optional, Sequence, Tuple

from ..contracts import (EPS, ConfigOrigin, NetworkState, ODPair, ODSplit,
                         PathSplit, Representation, RoutingConfig,
                         RoutingProposal, Topology)
from ..m4_verification.lp_optimum import solve_mcf_optimum
from .paths import PathCatalog, ecmp_paths, shortest_path


class ECMPPolicy:
    """Partage egal entre plus courts chemins de meme cout."""

    name = "ecmp"

    def __init__(self, max_buckets: int = 8) -> None:
        self.max_buckets = max_buckets

    def propose(self, state: NetworkState) -> RoutingProposal:
        t0 = time.perf_counter()
        splits = ecmp_splits(state.topology, list(state.demands()),
                             self.max_buckets)
        return RoutingProposal(
            proposal_id=f"ecmp-c{state.cycle}", cycle=state.cycle,
            topology_id=state.topology.topology_id, splits=splits,
            representation=Representation.PATHS, policy_name=self.name,
            inference_ms=(time.perf_counter() - t0) * 1000.0)


def ecmp_splits(topo: Topology, pairs: Sequence[ODPair],
                max_buckets: int = 8) -> Tuple[ODSplit, ...]:
    """Repartition ECMP, calculee une fois par topologie."""
    out: List[ODSplit] = []
    for (s, t) in pairs:
        if s == t:
            continue
        paths = ecmp_paths(topo, s, t)
        if not paths:
            continue
        paths = paths[:max_buckets]
        r = 1.0 / len(paths)
        out.append(ODSplit(src=s, dst=t,
                           paths=tuple(PathSplit(p, r) for p in paths)))
    return tuple(out)


def ecmp_config(topo: Topology, pairs: Sequence[ODPair], version: int,
                max_buckets: int = 8) -> RoutingConfig:
    """Configuration ECMP prete a installer : c'est le repli du garde-fou.

    Elle est recalculee a chaque changement de topologie pour que le repli soit
    immediat et ne demande aucun calcul au moment ou il est declenche (ENF-05).
    """
    return RoutingConfig(version=version, topology_id=topo.topology_id,
                         splits=ecmp_splits(topo, pairs, max_buckets),
                         origin=ConfigOrigin.ECMP)


class ShortestPathPolicy:
    """Tout le trafic d'un couple sur un unique plus court chemin."""

    name = "spf"

    def propose(self, state: NetworkState) -> RoutingProposal:
        t0 = time.perf_counter()
        topo = state.topology
        splits: List[ODSplit] = []
        for (s, t) in state.demands():
            if s == t:
                continue
            p = shortest_path(topo, s, t)
            if p:
                splits.append(ODSplit(src=s, dst=t,
                                      paths=(PathSplit(p, 1.0),)))
        return RoutingProposal(
            proposal_id=f"spf-c{state.cycle}", cycle=state.cycle,
            topology_id=topo.topology_id, splits=tuple(splits),
            representation=Representation.PATHS, policy_name=self.name,
            inference_ms=(time.perf_counter() - t0) * 1000.0)


class OraclePolicy:
    """Borne : optimum du PL de flot multi-produits sur la matrice fournie.

    L'oracle travaille sur les chemins candidats du catalogue, ce qui le rend
    directement comparable aux autres politiques. La borne absolue (formulation
    par arcs, sans restriction aux K chemins) est donnee separement par
    `solve_mcf_optimum` et sert au calcul de l'ecart a l'optimum.
    """

    name = "oracle"

    def __init__(self, catalog: PathCatalog, time_limit_s: float = 10.0,
                 min_ratio: float = 0.01, max_buckets: int = 8) -> None:
        self.catalog = catalog
        self.time_limit_s = time_limit_s
        self.min_ratio = min_ratio
        self.max_buckets = max_buckets

    def set_catalog(self, catalog: PathCatalog) -> None:
        self.catalog = catalog

    def propose(self, state: NetworkState) -> RoutingProposal:
        from ..m4_verification.lp_projection import (solution_to_config,
                                                     solve_projection)
        t0 = time.perf_counter()
        demands = state.demands()
        cands = {k: self.catalog.candidates(*k)
                 for k in demands if self.catalog.has(*k)}
        res = solve_projection(state.topology, demands, cands, reference=None,
                               lam=0.0, time_limit_s=self.time_limit_s)
        ms = (time.perf_counter() - t0) * 1000.0
        if not res.ok or res.values is None:
            # repli : ECMP, pour que l'oracle ne casse jamais une campagne
            return ECMPPolicy().propose(state)
        cfg = solution_to_config(res.values, state.topology.topology_id, 0,
                                 origin=ConfigOrigin.LP,
                                 predicted_mlu=res.objective,
                                 min_ratio=self.min_ratio,
                                 max_buckets=self.max_buckets)
        return RoutingProposal(
            proposal_id=f"oracle-c{state.cycle}", cycle=state.cycle,
            topology_id=state.topology.topology_id, splits=cfg.splits,
            representation=Representation.PATHS, policy_name=self.name,
            predicted_mlu=res.objective, inference_ms=ms)


def optimum_mlu(topo: Topology, demands: Dict[ODPair, float],
                time_limit_s: float = 60.0) -> float:
    """Borne inferieure absolue de la MLU (formulation par arcs)."""
    r = solve_mcf_optimum(topo, demands, time_limit_s=time_limit_s)
    return r.objective if r.ok else float("inf")
