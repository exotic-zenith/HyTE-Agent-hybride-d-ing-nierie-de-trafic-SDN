"""M4 - PL-P : projection et affinage d'une proposition.

Responsable : T5.

C'est la piece qui fait de HyTE un agent *hybride* plutot qu'un agent RL de
plus : le PL ne remplace pas la proposition de l'agent, il la **projette** sur
l'ensemble admissible en restant aussi proche que possible d'elle.

    min  U + lambda * sum_k (d_k/D) * sum_p delta_{k,p}
    s.c. sum_p x_{k,p} = 1                             pour tout couple k
         sum_k sum_{p ni e} d_k x_{k,p} <= U c_e       pour tout lien e
         delta_{k,p} >= |x_{k,p} - r_{k,p}|            (linearise)
         x >= 0, delta >= 0

* `lambda` petit  : le PL vise l'optimum sur les chemins candidats ;
* `lambda` grand  : le PL reste colle a la proposition.

Deux usages :

* **affinage** (`refine`) : la proposition est deja admissible. On restreint
  les chemins a son support : le PL ne change que les proportions, garde les
  chemins choisis par l'agent, et reste tres petit.
* **projection** (`project`) : la proposition viole une contrainte. On ouvre
  tous les chemins candidats actifs et on cherche le point admissible le plus
  proche.

Option `churn_max` : contrainte de stabilite demandee par le garde-fou (regle
R8), qui borne la part de trafic deplacee par rapport a la configuration
courante.
"""

from __future__ import annotations

import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

from ..contracts import (EPS, ConfigOrigin, ODPair, ODSplit, PathNodes,
                         PathSplit, RoutingConfig, Topology, path_links)
from .lp_optimum import LPResult


def _build_index(candidates: Dict[ODPair, Tuple[PathNodes, ...]]
                 ) -> Tuple[List[ODPair], List[Tuple[int, PathNodes]], Dict[ODPair, Tuple[int, int]]]:
    """Aplatit le catalogue en une liste de variables (couple, chemin)."""
    pairs = sorted(candidates)
    flat: List[Tuple[int, PathNodes]] = []
    span: Dict[ODPair, Tuple[int, int]] = {}
    for ki, k in enumerate(pairs):
        start = len(flat)
        for p in candidates[k]:
            flat.append((ki, p))
        span[k] = (start, len(flat))
    return pairs, flat, span


def solve_projection(topo: Topology,
                     demands: Dict[ODPair, float],
                     candidates: Dict[ODPair, Tuple[PathNodes, ...]],
                     reference: Optional[Dict[ODPair, Dict[PathNodes, float]]] = None,
                     lam: float = 0.1,
                     churn_max: Optional[float] = None,
                     current: Optional[Dict[ODPair, Dict[PathNodes, float]]] = None,
                     time_limit_s: float = 0.5) -> LPResult:
    """Resout PL-P. `reference` est la proposition a approcher (None = optimum pur)."""
    t0 = time.perf_counter()

    # on ne garde que les couples demandes qui ont au moins un chemin candidat
    cands = {k: tuple(p for p in v if _path_active(topo, p))
             for k, v in candidates.items()
             if demands.get(k, 0.0) > EPS}
    cands = {k: v for k, v in cands.items() if v}
    if not cands:
        return LPResult(True, 0.0, (time.perf_counter() - t0) * 1000.0, "aucune demande")

    pairs, flat, span = _build_index(cands)
    nX = len(flat)
    total_demand = float(sum(demands[k] for k in pairs))
    links = [l for l in topo.links if l.up]
    link_pos = {(l.src, l.dst): i for i, l in enumerate(links)}
    nL = len(links)

    use_delta = reference is not None
    nD = nX if use_delta else 0
    use_churn = churn_max is not None and current is not None
    nC = nX if use_churn else 0

    # variables : [x (nX) | delta (nD) | gamma (nC) | U]
    off_delta = nX
    off_gamma = nX + nD
    u_col = nX + nD + nC
    nvar = u_col + 1

    # ---- egalites : somme des proportions = 1 -------------------------
    rows, cols, vals = [], [], []
    for ki, k in enumerate(pairs):
        a, b = span[k]
        for j in range(a, b):
            rows.append(ki); cols.append(j); vals.append(1.0)
    Aeq = coo_matrix((vals, (rows, cols)), shape=(len(pairs), nvar)).tocsr()
    beq = np.ones(len(pairs), dtype=float)

    # ---- inegalites ---------------------------------------------------
    rows, cols, vals, bub = [], [], [], []
    r = 0

    # capacite : sum_k sum_p d_k x_kp [e in p] - U c_e <= 0
    link_terms: Dict[int, List[Tuple[int, float]]] = {i: [] for i in range(nL)}
    for j, (ki, p) in enumerate(flat):
        dk = demands[pairs[ki]]
        for e in path_links(p):
            pos = link_pos.get(e)
            if pos is not None:
                link_terms[pos].append((j, dk))
    for ei in range(nL):
        for j, coef in link_terms[ei]:
            rows.append(r); cols.append(j); vals.append(coef)
        rows.append(r); cols.append(u_col); vals.append(-links[ei].capacity_mbps)
        bub.append(0.0)
        r += 1

    # fidelite : x - delta <= ref  et  -x - delta <= -ref
    if use_delta:
        for j, (ki, p) in enumerate(flat):
            ref = reference.get(pairs[ki], {}).get(p, 0.0)  # type: ignore[union-attr]
            rows.append(r); cols.append(j); vals.append(1.0)
            rows.append(r); cols.append(off_delta + j); vals.append(-1.0)
            bub.append(float(ref)); r += 1
            rows.append(r); cols.append(j); vals.append(-1.0)
            rows.append(r); cols.append(off_delta + j); vals.append(-1.0)
            bub.append(-float(ref)); r += 1

    # stabilite : |x - courant| <= gamma, puis somme ponderee <= churn_max
    if use_churn:
        for j, (ki, p) in enumerate(flat):
            cur = current.get(pairs[ki], {}).get(p, 0.0)  # type: ignore[union-attr]
            rows.append(r); cols.append(j); vals.append(1.0)
            rows.append(r); cols.append(off_gamma + j); vals.append(-1.0)
            bub.append(float(cur)); r += 1
            rows.append(r); cols.append(j); vals.append(-1.0)
            rows.append(r); cols.append(off_gamma + j); vals.append(-1.0)
            bub.append(-float(cur)); r += 1
        for j, (ki, _p) in enumerate(flat):
            w = demands[pairs[ki]] / max(total_demand, EPS)
            rows.append(r); cols.append(off_gamma + j); vals.append(0.5 * w)
        bub.append(float(churn_max))  # type: ignore[arg-type]
        r += 1

    Aub = coo_matrix((vals, (rows, cols)), shape=(r, nvar)).tocsr()
    bub_arr = np.asarray(bub, dtype=float)

    # ---- objectif ------------------------------------------------------
    c = np.zeros(nvar, dtype=float)
    c[u_col] = 1.0
    if use_delta:
        for j, (ki, _p) in enumerate(flat):
            c[off_delta + j] = lam * demands[pairs[ki]] / max(total_demand, EPS)

    res = linprog(c, A_ub=Aub, b_ub=bub_arr, A_eq=Aeq, b_eq=beq,
                  bounds=[(0.0, None)] * nvar, method="highs",
                  options={"time_limit": time_limit_s, "presolve": True})
    ms = (time.perf_counter() - t0) * 1000.0
    if not res.success:
        return LPResult(False, float("inf"), ms, str(res.message))

    x = res.x
    sol: Dict[ODPair, Dict[PathNodes, float]] = {}
    for j, (ki, p) in enumerate(flat):
        v = float(x[j])
        if v > 1e-9:
            sol.setdefault(pairs[ki], {})[p] = v
    return LPResult(True, float(x[u_col]), ms, "optimal", sol)


def _path_active(topo: Topology, p: PathNodes) -> bool:
    """Vrai si tous les liens du chemin existent et sont actifs."""
    lm = topo.link_map()
    for e in path_links(p):
        l = lm.get(e)
        if l is None or not l.up:
            return False
    return True


# =====================================================================
#  Conversion solution -> configuration
# =====================================================================


def solution_to_config(sol: Dict[ODPair, Dict[PathNodes, float]],
                       topology_id: str, version: int,
                       origin: ConfigOrigin = ConfigOrigin.LP,
                       predicted_mlu: Optional[float] = None,
                       min_ratio: float = 0.0,
                       max_buckets: Optional[int] = None) -> RoutingConfig:
    """Transforme la solution du PL en configuration installable.

    `min_ratio` elague les proportions negligeables et `max_buckets` borne le
    nombre de chemins par couple (limite des groupes OpenFlow, controle C6) ;
    les proportions restantes sont renormalisees.
    """
    splits: List[ODSplit] = []
    for (s, t), paths in sorted(sol.items()):
        items = [(p, r) for p, r in paths.items() if r > min_ratio]
        if not items:
            items = [max(paths.items(), key=lambda kv: kv[1])]
        if max_buckets is not None and len(items) > max_buckets:
            items.sort(key=lambda kv: kv[1], reverse=True)
            items = items[:max_buckets]
        tot = sum(r for _p, r in items)
        if tot <= 0:
            continue
        splits.append(ODSplit(
            src=s, dst=t,
            paths=tuple(PathSplit(nodes=p, ratio=r / tot)
                        for p, r in sorted(items, key=lambda kv: kv[0])),
        ))
    return RoutingConfig(version=version, topology_id=topology_id,
                         splits=tuple(splits), origin=origin,
                         predicted_mlu=predicted_mlu)


def config_to_reference(config: RoutingConfig) -> Dict[ODPair, Dict[PathNodes, float]]:
    """Vue d'une configuration sous la forme attendue par `solve_projection`."""
    out: Dict[ODPair, Dict[PathNodes, float]] = {}
    for s in config.splits:
        out[s.key] = {p.nodes: p.ratio for p in s.paths}
    return out
