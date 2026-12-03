"""M4 - PL-O : optimum de reference par flot multi-produits.

Responsable : T5.

Formulation par arcs, avec **agregation par source** : un produit par noeud
source au lieu d'un par couple OD. Le nombre de variables passe de |V|^2.|E| a
|V|.|E|, ce qui rend l'optimum calculable sur 50 noeuds.

    min  U
    s.c. sum_{e in delta+(v)} f^s_e - sum_{e in delta-(v)} f^s_e = b^s_v   (conservation)
         sum_s f^s_e <= U . c_e                                            (capacite)
         f^s_e >= 0

avec b^s_s = somme des demandes issues de s, et b^s_v = -d_{sv} pour v != s.

Resolu par HiGHS (scipy.optimize.linprog, matrices creuses). PuLP/CBC sert de
controle croise : les deux solveurs doivent donner le meme optimum a 1e-6 pres
(critere d'acceptation EF-09).

L'optimum sert a trois choses : borne de reference pour l'evaluation,
normalisation de la recompense du RL, et mode \"oracle\" de l'ablation. Il n'est
jamais dans la boucle rapide.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

from ..contracts import EPS, ODPair, Topology


@dataclass
class LPResult:
    """Resultat brut d'une resolution."""

    ok: bool
    objective: float
    solve_ms: float
    status: str = ""
    #: flux par (source, lien) pour PL-O ; proportions par (couple, chemin) pour PL-P
    values: Optional[Dict] = None


def solve_mcf_optimum(topo: Topology, demands: Dict[ODPair, float],
                      time_limit_s: float = 60.0,
                      solver: str = "highs") -> LPResult:
    """Calcule la MLU optimale (PL-O).

    Retourne `objective` = MLU* (sans unite, 1.0 = un lien exactement sature).
    """
    t0 = time.perf_counter()

    links = [l for l in topo.links if l.up]
    if not links:
        return LPResult(False, float("inf"), 0.0, "aucun lien actif")

    # sources utiles : celles qui emettent au moins une demande non nulle
    out_demand: Dict[str, Dict[str, float]] = {}
    for (s, t), d in demands.items():
        if d > EPS and s != t:
            out_demand.setdefault(s, {})[t] = out_demand.setdefault(s, {}).get(t, 0.0) + d
    sources = sorted(out_demand)
    if not sources:
        return LPResult(True, 0.0, (time.perf_counter() - t0) * 1000.0, "aucune demande")

    nodes = list(topo.nodes)
    node_idx = {n: i for i, n in enumerate(nodes)}
    link_idx = {(l.src, l.dst): i for i, l in enumerate(links)}
    nL, nN, nS = len(links), len(nodes), len(sources)

    # variables : f[s, e] pour s dans sources, e dans links ; puis U en dernier
    nvar = nS * nL + 1
    u_col = nvar - 1

    def fvar(si: int, ei: int) -> int:
        return si * nL + ei

    # ---- contraintes d'egalite : conservation du flot -----------------
    rows: List[int] = []
    cols: List[int] = []
    vals: List[float] = []
    beq = np.zeros(nS * nN, dtype=float)

    for si, s in enumerate(sources):
        for ei, l in enumerate(links):
            # arc sortant de src : +1 dans la ligne de src
            rows.append(si * nN + node_idx[l.src]); cols.append(fvar(si, ei)); vals.append(1.0)
            # arc entrant en dst : -1 dans la ligne de dst
            rows.append(si * nN + node_idx[l.dst]); cols.append(fvar(si, ei)); vals.append(-1.0)
        tot = float(sum(out_demand[s].values()))
        beq[si * nN + node_idx[s]] = tot
        for t, d in out_demand[s].items():
            beq[si * nN + node_idx[t]] -= d

    Aeq = coo_matrix((vals, (rows, cols)), shape=(nS * nN, nvar)).tocsr()

    # ---- contraintes d'inegalite : capacite ---------------------------
    rows, cols, vals = [], [], []
    for ei, l in enumerate(links):
        for si in range(nS):
            rows.append(ei); cols.append(fvar(si, ei)); vals.append(1.0)
        rows.append(ei); cols.append(u_col); vals.append(-l.capacity_mbps)
    Aub = coo_matrix((vals, (rows, cols)), shape=(nL, nvar)).tocsr()
    bub = np.zeros(nL, dtype=float)

    # ---- objectif : minimiser U ---------------------------------------
    c = np.zeros(nvar, dtype=float)
    c[u_col] = 1.0
    bounds = [(0.0, None)] * nvar

    options = {"time_limit": time_limit_s, "presolve": True}
    method = "highs" if solver == "highs" else "highs-ds"
    res = linprog(c, A_ub=Aub, b_ub=bub, A_eq=Aeq, b_eq=beq,
                  bounds=bounds, method=method, options=options)
    ms = (time.perf_counter() - t0) * 1000.0

    if not res.success:
        return LPResult(False, float("inf"), ms, str(res.message))

    flows: Dict[Tuple[str, Tuple[str, str]], float] = {}
    x = res.x
    for si, s in enumerate(sources):
        for ei, l in enumerate(links):
            v = float(x[fvar(si, ei)])
            if v > EPS:
                flows[(s, (l.src, l.dst))] = v
    return LPResult(True, float(x[u_col]), ms, "optimal", flows)


def solve_mcf_optimum_pulp(topo: Topology, demands: Dict[ODPair, float],
                           time_limit_s: float = 120.0) -> LPResult:
    """Meme probleme resolu par PuLP/CBC : controle croise d'EF-09.

    Leve ImportError si PuLP n'est pas installe (dependance optionnelle) ou
    si la version installee n'expose pas l'API attendue.
    """
    import pulp  # import tardif : dependance optionnelle

    # PuLP 4 a reecrit son coeur en Rust et change toute son API publique.
    # Un `pip install pulp` nu ramene cette version et produirait une erreur
    # obscure ; on prefere un message qui dit quoi faire.
    if not hasattr(pulp, "PULP_CBC_CMD"):
        raise ImportError(
            "la version de PuLP installee n'expose pas PULP_CBC_CMD "
            f"(version {getattr(pulp, '__version__', 'inconnue')}). "
            "Le controle croise demande PuLP 2.x : pip install 'pulp==2.9.0'")

    t0 = time.perf_counter()
    links = [l for l in topo.links if l.up]
    out_demand: Dict[str, Dict[str, float]] = {}
    for (s, t), d in demands.items():
        if d > EPS and s != t:
            out_demand.setdefault(s, {})[t] = out_demand.setdefault(s, {}).get(t, 0.0) + d
    sources = sorted(out_demand)
    if not sources:
        return LPResult(True, 0.0, 0.0, "aucune demande")

    prob = pulp.LpProblem("mcf_mlu", pulp.LpMinimize)
    U = pulp.LpVariable("U", lowBound=0)
    f = {(s, (l.src, l.dst)): pulp.LpVariable(f"f_{s}_{l.src}_{l.dst}", lowBound=0)
         for s in sources for l in links}
    prob += U

    for s in sources:
        for v in topo.nodes:
            outs = pulp.lpSum(f[(s, (l.src, l.dst))] for l in links if l.src == v)
            ins = pulp.lpSum(f[(s, (l.src, l.dst))] for l in links if l.dst == v)
            if v == s:
                b = float(sum(out_demand[s].values()))
            else:
                b = -float(out_demand[s].get(v, 0.0))
            prob += (outs - ins == b)

    for l in links:
        prob += (pulp.lpSum(f[(s, (l.src, l.dst))] for s in sources)
                 <= U * l.capacity_mbps)

    solver = pulp.PULP_CBC_CMD(msg=False, timeLimit=int(time_limit_s))
    prob.solve(solver)
    ms = (time.perf_counter() - t0) * 1000.0
    if pulp.LpStatus[prob.status] != "Optimal":
        return LPResult(False, float("inf"), ms, pulp.LpStatus[prob.status])
    return LPResult(True, float(pulp.value(U)), ms, "optimal")


# =====================================================================
#  Cache : l'optimum sert a normaliser la recompense a chaque pas de RL
# =====================================================================


class OptimumCache:
    """Memoise les optima : meme topologie + meme matrice = meme resultat.

    Sans ce cache, l'entrainement resoudrait un PL a chaque pas, ce qui le
    rendrait des ordres de grandeur plus lent.
    """

    def __init__(self, max_entries: int = 50_000) -> None:
        self._d: Dict[Tuple[str, int], float] = {}
        self.max_entries = max_entries
        self.hits = 0
        self.misses = 0

    @staticmethod
    def _key(topo: Topology, demands: Dict[ODPair, float]) -> Tuple[str, int]:
        active = ",".join(sorted(f"{l.src}-{l.dst}" for l in topo.links if l.up))
        dem = ";".join(f"{s}>{t}={v:.6g}" for (s, t), v in sorted(demands.items())
                       if v > EPS)
        return (topo.topology_id, hash((active, dem)))

    def get(self, topo: Topology, demands: Dict[ODPair, float],
            time_limit_s: float = 60.0) -> float:
        k = self._key(topo, demands)
        if k in self._d:
            self.hits += 1
            return self._d[k]
        self.misses += 1
        r = solve_mcf_optimum(topo, demands, time_limit_s=time_limit_s)
        val = r.objective if r.ok else float("inf")
        if len(self._d) < self.max_entries:
            self._d[k] = val
        return val

    def stats(self) -> Dict[str, int]:
        return {"hits": self.hits, "misses": self.misses, "size": len(self._d)}
