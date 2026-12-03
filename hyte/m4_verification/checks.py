"""M4 - Controles de graphe C1 a C7.

Responsable : T5.

Ces controles sont le premier filtre : ils sont deterministes, lineaires dans
la taille de la proposition, et ne font aucune hypothese sur la politique qui a
produit la proposition. C'est eux qui garantissent qu'aucune configuration
invalide n'atteint le reseau (ENF-04), y compris si l'agent RL diverge.

    C1  structure, version de schema, NaN / infini     -> structurel, rejet
    C2  chaque couple demande a au moins un chemin     -> structurel si > 10 %
    C3  proportions dans [0,1], somme = 1              -> corrigible
    C4  chemins simples, liens existants et actifs     -> corrigible
    C5  absence de boucle de transmission              -> corrigible
    C6  au plus B_max chemins par couple               -> corrigible
    C7  capacite : MLU <= 1                            -> declenche la projection
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

from ..contracts import (EPS, ODPair, RoutingProposal, Topology, Violation,
                         ViolationCode, is_simple_path, path_links)

#: Nombre maximal de seaux par groupe OpenFlow SELECT (controle C6).
MAX_BUCKETS = 8
#: Part de couples OD sans chemin au-dela de laquelle C2 devient structurel.
C2_STRUCTURAL_RATIO = 0.10


def check_proposal(proposal: RoutingProposal, topo: Topology,
                   demands: Dict[ODPair, float],
                   max_buckets: int = MAX_BUCKETS,
                   expected_schema_major: int = 1) -> List[Violation]:
    """Applique C1 a C6 et retourne la liste (eventuellement vide) des violations.

    C7 (capacite) est evalue separement par `check_capacity`, car il demande de
    calculer les charges et sert a decider entre affinage et projection.
    """
    v: List[Violation] = []
    lm = topo.link_map()

    # ---- C1 : structure et version ------------------------------------
    try:
        major = int(str(proposal.schema_version).split(".")[0])
    except (ValueError, AttributeError):
        major = -1
    if major != expected_schema_major:
        v.append(Violation(ViolationCode.C1_SCHEMA,
                           f"version de schema incompatible : {proposal.schema_version}"))
        return v  # inutile d'aller plus loin
    if proposal.topology_id != topo.topology_id:
        v.append(Violation(ViolationCode.C1_SCHEMA,
                           f"proposition pour {proposal.topology_id!r}, "
                           f"topologie courante {topo.topology_id!r}"))
        return v
    if not proposal.splits:
        v.append(Violation(ViolationCode.C1_SCHEMA, "proposition vide"))
        return v

    for s in proposal.splits:
        for p in s.paths:
            if not isinstance(p.ratio, (int, float)) or \
               math.isnan(p.ratio) or math.isinf(p.ratio):
                v.append(Violation(ViolationCode.C1_SCHEMA,
                                   f"proportion non finie ({p.ratio})",
                                   where=f"{s.src}>{s.dst}"))
                return v
            if len(p.nodes) < 2:
                v.append(Violation(ViolationCode.C1_SCHEMA,
                                   "chemin de moins de deux noeuds",
                                   where=f"{s.src}>{s.dst}"))
                return v
    if proposal.link_weights:
        for e, w in proposal.link_weights.items():
            if math.isnan(w) or math.isinf(w):
                v.append(Violation(ViolationCode.C1_SCHEMA,
                                   f"poids non fini sur {e}"))
                return v

    seen_pairs = set()
    for s in proposal.splits:
        if s.key in seen_pairs:
            v.append(Violation(ViolationCode.C1_SCHEMA,
                               "couple OD en double", where=f"{s.src}>{s.dst}"))
            return v
        seen_pairs.add(s.key)

    # ---- C2 : couverture des demandes ---------------------------------
    wanted = {k for k, d in demands.items() if d > EPS and k[0] != k[1]}
    missing = sorted(wanted - seen_pairs)
    if missing:
        ratio = len(missing) / max(len(wanted), 1)
        detail = (f"{len(missing)} couple(s) demande(s) sans chemin "
                  f"({100 * ratio:.1f} %), p.ex. {missing[0][0]}>{missing[0][1]}")
        v.append(Violation(ViolationCode.C2_MISSING_OD, detail))

    # ---- C3 a C6 -------------------------------------------------------
    for s in proposal.splits:
        where = f"{s.src}>{s.dst}"

        # C3 : proportions
        for p in s.paths:
            if p.ratio < -EPS or p.ratio > 1.0 + EPS:
                v.append(Violation(ViolationCode.C3_RATIO,
                                   f"proportion hors [0,1] : {p.ratio:.4f}", where))
        total = s.ratio_sum()
        if abs(total - 1.0) > 1e-4:
            v.append(Violation(ViolationCode.C3_RATIO,
                               f"somme des proportions = {total:.6f}", where))

        # C6 : nombre de seaux
        if len(s.paths) > max_buckets:
            v.append(Violation(ViolationCode.C6_TOO_MANY_BUCKETS,
                               f"{len(s.paths)} chemins (max {max_buckets})", where))

        for p in s.paths:
            # C5 : chemin simple (une repetition de noeud = boucle)
            if not is_simple_path(p.nodes):
                v.append(Violation(ViolationCode.C5_LOOP,
                                   f"chemin non simple : {'-'.join(p.nodes)}", where))
                continue
            # C4 : extremites coherentes et liens actifs
            if p.nodes[0] != s.src or p.nodes[-1] != s.dst:
                v.append(Violation(ViolationCode.C4_BAD_LINK,
                                   f"chemin {'-'.join(p.nodes)} ne relie pas "
                                   f"{s.src} a {s.dst}", where))
                continue
            for e in path_links(p.nodes):
                l = lm.get(e)
                if l is None:
                    v.append(Violation(ViolationCode.C4_BAD_LINK,
                                       f"lien inexistant {e[0]}-{e[1]}", where))
                elif not l.up:
                    v.append(Violation(ViolationCode.C4_BAD_LINK,
                                       f"lien inactif {e[0]}-{e[1]}", where))
    return v


def is_structural(violations: List[Violation], demands: Dict[ODPair, float],
                  proposal: Optional[RoutingProposal] = None) -> bool:
    """Vrai si la proposition est irrecuperable (rejet sans tentative de projection).

    C1 condamne toujours. C2 ne condamne que si une part importante des couples
    est absente : il manque alors trop d'information pour projeter utilement.
    """
    for v in violations:
        if v.code is ViolationCode.C1_SCHEMA:
            return True
        if v.code is ViolationCode.C2_MISSING_OD:
            wanted = len({k for k, d in demands.items() if d > EPS and k[0] != k[1]})
            if proposal is not None and wanted:
                have = len({s.key for s in proposal.splits})
                if (wanted - have) / wanted > C2_STRUCTURAL_RATIO:
                    return True
    return False


# =====================================================================
#  Charges et MLU (C7)
# =====================================================================


def link_loads(proposal_or_config, topo: Topology,
               demands: Dict[ODPair, float]) -> Dict[Tuple[str, str], float]:
    """Charge de chaque lien (Mbit/s) sous la repartition donnee.

    Implemente l'equation (1.1) de la conception :
        L_e = somme sur k, p contenant e, de d_k * x_{k,p}
    """
    load: Dict[Tuple[str, str], float] = {}
    for s in proposal_or_config.splits:
        d = demands.get(s.key, 0.0)
        if d <= EPS:
            continue
        for p in s.paths:
            if p.ratio <= 0:
                continue
            contrib = d * p.ratio
            for e in path_links(p.nodes):
                load[e] = load.get(e, 0.0) + contrib
    return load


def compute_mlu(proposal_or_config, topo: Topology,
                demands: Dict[ODPair, float]) -> float:
    """Utilisation maximale des liens sous la repartition donnee."""
    load = link_loads(proposal_or_config, topo, demands)
    lm = topo.link_map()
    worst = 0.0
    for e, v in load.items():
        l = lm.get(e)
        if l is None or l.capacity_mbps <= 0:
            continue
        worst = max(worst, v / l.capacity_mbps)
    return worst


def utilizations(proposal_or_config, topo: Topology,
                 demands: Dict[ODPair, float]) -> Dict[Tuple[str, str], float]:
    """Taux d'utilisation de chaque lien actif."""
    load = link_loads(proposal_or_config, topo, demands)
    out: Dict[Tuple[str, str], float] = {}
    for l in topo.links:
        if l.up:
            out[l.key] = load.get(l.key, 0.0) / max(l.capacity_mbps, EPS)
    return out


def check_capacity(proposal_or_config, topo: Topology,
                   demands: Dict[ODPair, float]) -> Tuple[float, Optional[Violation]]:
    """C7 : retourne la MLU et, si elle depasse 1, la violation correspondante."""
    mlu = compute_mlu(proposal_or_config, topo, demands)
    if mlu > 1.0 + 1e-9:
        worst = max(utilizations(proposal_or_config, topo, demands).items(),
                    key=lambda kv: kv[1], default=(("?", "?"), 0.0))
        return mlu, Violation(ViolationCode.C7_CAPACITY,
                              f"MLU = {mlu:.3f} > 1",
                              where=f"{worst[0][0]}-{worst[0][1]}")
    return mlu, None


def churn(new, old, demands: Dict[ODPair, float]) -> float:
    """Part de trafic deplacee entre deux repartitions (equation 1.2).

        churn = 1/2 * somme_k (d_k/D) * somme_p |x_kp^t - x_kp^{t-1}|

    Vaut 0 si rien ne bouge et 1 si tout le trafic change de chemin.
    """
    if old is None:
        return 1.0
    total = float(sum(d for k, d in demands.items() if d > EPS))
    if total <= EPS:
        return 0.0
    new_map = {s.key: {p.nodes: p.ratio for p in s.paths} for s in new.splits}
    old_map = {s.key: {p.nodes: p.ratio for p in s.paths} for s in old.splits}
    acc = 0.0
    for k in set(new_map) | set(old_map):
        d = demands.get(k, 0.0)
        if d <= EPS:
            continue
        a, b = new_map.get(k, {}), old_map.get(k, {})
        diff = sum(abs(a.get(p, 0.0) - b.get(p, 0.0)) for p in set(a) | set(b))
        acc += (d / total) * diff
    return 0.5 * acc


def rerouted_pairs(new, old, demands: Dict[ODPair, float],
                   tol: float = 1e-3) -> int:
    """Nombre de couples OD dont la repartition a change de maniere sensible."""
    if old is None:
        return len([k for k, d in demands.items() if d > EPS])
    new_map = {s.key: {p.nodes: p.ratio for p in s.paths} for s in new.splits}
    old_map = {s.key: {p.nodes: p.ratio for p in s.paths} for s in old.splits}
    n = 0
    for k in set(new_map) | set(old_map):
        if demands.get(k, 0.0) <= EPS:
            continue
        a, b = new_map.get(k, {}), old_map.get(k, {})
        if any(abs(a.get(p, 0.0) - b.get(p, 0.0)) > tol for p in set(a) | set(b)):
            n += 1
    return n
