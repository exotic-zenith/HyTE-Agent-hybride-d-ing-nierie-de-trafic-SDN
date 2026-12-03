"""M1 - Generation et chargement des matrices de trafic.

Responsable : T2.

Trois generateurs, tous a graine fixee (meme graine, meme matrice : exigence
EF-02) :

* `gravity`   : modele gravitaire. Chaque noeud tire un volume entrant et un
  volume sortant selon une loi log-normale ; la demande d'un couple est
  proportionnelle au produit des deux. C'est le modele de reference de la
  litterature pour des matrices realistes sans donnees reelles.
* `temporal`  : serie temporelle a partir d'une matrice de base, avec cycle
  journalier, dephasage par couple et bruit.
* `spikes`    : injection de pics sur une fraction des couples.

La mise a l'echelle `target_load` ajuste la matrice pour que la MLU sous plus
court chemin atteigne une valeur visee : c'est ce qui rend les scenarios
comparables d'une topologie a l'autre.
"""

from __future__ import annotations

import hashlib
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import networkx as nx
import numpy as np

from ..contracts import ODPair, Topology, TrafficMatrix
from .topology import to_networkx


# =====================================================================
#  Mise a l'echelle
# =====================================================================


def shortest_path_mlu(topo: Topology, demands: Dict[ODPair, float]) -> float:
    """MLU obtenue en routant toute la demande sur le plus court chemin.

    Sert de reference pour mettre les matrices a l'echelle : on ne compare que
    des scenarios dont la charge nominale est connue.
    """
    g = to_networkx(topo)
    load: Dict[Tuple[str, str], float] = {}
    for (s, t), d in demands.items():
        if d <= 0 or s == t:
            continue
        try:
            path = nx.shortest_path(g, s, t, weight="weight")
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            continue
        for i in range(len(path) - 1):
            e = (path[i], path[i + 1])
            load[e] = load.get(e, 0.0) + d
    lm = topo.link_map()
    return max((v / lm[e].capacity_mbps for e, v in load.items()), default=0.0)


def rescale_to_load(topo: Topology, demands: Dict[ODPair, float],
                    target_load: float) -> Dict[ODPair, float]:
    """Multiplie la matrice pour que la MLU sous plus court chemin vaille `target_load`."""
    cur = shortest_path_mlu(topo, demands)
    if cur <= 0:
        return dict(demands)
    f = target_load / cur
    return {k: v * f for k, v in demands.items()}


# =====================================================================
#  Generateurs
# =====================================================================


def gravity(topo: Topology, seed: int, target_load: float = 0.5,
            sigma: float = 1.0, t_index: int = 0) -> TrafficMatrix:
    """Matrice gravitaire mise a l'echelle sur `target_load`."""
    rng = np.random.default_rng(seed)
    n = topo.n_nodes
    t_in = rng.lognormal(mean=0.0, sigma=sigma, size=n)
    t_out = rng.lognormal(mean=0.0, sigma=sigma, size=n)
    nodes = list(topo.nodes)

    demands: Dict[ODPair, float] = {}
    for i, s in enumerate(nodes):
        denom = float(t_out.sum() - t_out[i])
        if denom <= 0:
            continue
        for j, d in enumerate(nodes):
            if i == j:
                continue
            demands[(s, d)] = float(t_in[i] * t_out[j] / denom)

    demands = rescale_to_load(topo, demands, target_load)
    return TrafficMatrix(topo.topology_id, t_index, demands,
                         generator=f"gravity(load={target_load})", seed=seed)


def temporal_series(topo: Topology, seed: int, length: int,
                    target_load: float = 0.5, period: int = 24,
                    amplitude: float = 0.3, noise: float = 0.1,
                    ) -> List[TrafficMatrix]:
    """Serie de `length` matrices : cycle journalier + dephasage + bruit.

    d_st(t) = d_st * (1 + amplitude * sin(2*pi*t/period + phi_st)) * (1 + bruit)
    """
    base = gravity(topo, seed, target_load)
    rng = np.random.default_rng(seed + 10_000)
    keys = list(base.demands.keys())
    phi = {k: float(rng.uniform(0, 2 * np.pi)) for k in keys}

    out: List[TrafficMatrix] = []
    for t in range(length):
        dem: Dict[ODPair, float] = {}
        for k in keys:
            v = base.demands[k]
            season = 1.0 + amplitude * np.sin(2 * np.pi * t / period + phi[k])
            eps = 1.0 + rng.normal(0.0, noise)
            dem[k] = float(max(0.0, v * season * eps))
        out.append(TrafficMatrix(topo.topology_id, t, dem,
                                 generator=f"temporal(load={target_load})",
                                 seed=seed))
    return out


def inject_spike(tm: TrafficMatrix, seed: int, fraction: float = 0.1,
                 factor_range: Tuple[float, float] = (2.0, 4.0)) -> TrafficMatrix:
    """Multiplie une fraction des couples par un facteur tire au hasard.

    Sert au test de robustesse sous decalage de distribution (ENF-10) et au
    declenchement de la regle d'urgence R4.
    """
    rng = np.random.default_rng(seed)
    keys = sorted(tm.demands.keys())
    k = max(1, int(round(fraction * len(keys))))
    chosen = rng.choice(len(keys), size=k, replace=False)
    dem = dict(tm.demands)
    for idx in chosen:
        key = keys[int(idx)]
        dem[key] = dem[key] * float(rng.uniform(*factor_range))
    return TrafficMatrix(tm.topology_id, tm.t_index, dem,
                         generator=f"{tm.generator}+spike({fraction})",
                         seed=seed)


def from_sndlib_demands(topo: Topology, demands: Dict[ODPair, float],
                        target_load: Optional[float] = None,
                        t_index: int = 0) -> TrafficMatrix:
    """Matrice issue d'un fichier SNDlib, eventuellement remise a l'echelle."""
    dem = dict(demands)
    if target_load is not None:
        dem = rescale_to_load(topo, dem, target_load)
    return TrafficMatrix(topo.topology_id, t_index, dem,
                         generator="sndlib", seed=None)


# =====================================================================
#  Reproductibilite
# =====================================================================


def fingerprint(tm: TrafficMatrix) -> str:
    """Empreinte SHA-256 d'une matrice : deux executions doivent la retrouver.

    C'est le critere d'acceptation d'EF-02.
    """
    h = hashlib.sha256()
    h.update(tm.topology_id.encode())
    h.update(str(tm.t_index).encode())
    for k in sorted(tm.demands):
        h.update(f"{k[0]}>{k[1]}={tm.demands[k]:.9g};".encode())
    return h.hexdigest()


def split_chronological(series: Sequence[TrafficMatrix],
                        train_ratio: float = 0.7
                        ) -> Tuple[List[TrafficMatrix], List[TrafficMatrix]]:
    """Separation chronologique stricte : aucune fuite du futur vers le passe.

    Les 70 premiers pour cent de la serie servent a l'apprentissage, le reste
    au test (ENF-12).
    """
    cut = int(len(series) * train_ratio)
    return list(series[:cut]), list(series[cut:])
