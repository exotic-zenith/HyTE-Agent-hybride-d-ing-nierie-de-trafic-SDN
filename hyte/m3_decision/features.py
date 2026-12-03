"""M3 - Encodage de l'etat du reseau en graphe.

Responsable : T6.

L'observation est un graphe, pas un vecteur de taille fixe. Toutes les
caracteristiques sont **normalisees** et sans dimension : c'est ce qui permet a
une politique entrainee sur Abilene (11 noeuds) de s'appliquer a une topologie
de 50 noeuds sans reapprentissage (ENF-10).

Caracteristiques de noeud (4) :
    trafic entrant estime / capacite moyenne
    trafic sortant estime / capacite moyenne
    degre / degre maximal
    indicateur de noeud de bord

Caracteristiques de lien (5) :
    capacite / capacite maximale
    utilisation mesuree
    charge prevue sous plus court chemin / capacite
    poids precedent / W_max
    etat du lien (1 actif, 0 inactif)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..contracts import EPS, NetworkState, ODPair, Topology, path_links
from .decoder import W_MAX

N_NODE_FEATURES = 4
N_LINK_FEATURES = 5


@dataclass
class GraphObservation:
    """Observation sous forme de graphe, prete pour le GNN."""

    node_features: np.ndarray            # (n_nodes, 4)
    link_features: np.ndarray            # (n_links, 5)
    edge_index: np.ndarray               # (2, n_links) indices src/dst
    node_order: Tuple[str, ...]
    link_order: Tuple[Tuple[str, str], ...]

    @property
    def n_nodes(self) -> int:
        return len(self.node_order)

    @property
    def n_links(self) -> int:
        return len(self.link_order)

    def flat(self) -> np.ndarray:
        """Vecteur plat : utilise par la variante a perceptron (ablation)."""
        return np.concatenate([self.node_features.reshape(-1),
                               self.link_features.reshape(-1)])


def shortest_path_loads(topo: Topology, demands: Dict[ODPair, float],
                        cache: Optional[Dict] = None) -> Dict[Tuple[str, str], float]:
    """Charge que chaque lien porterait si tout partait sur le plus court chemin.

    C'est une caracteristique bon marche qui dit a l'agent ou se trouverait la
    congestion sans ingenierie de trafic : elle accelere beaucoup l'apprentissage.
    """
    import networkx as nx
    from ..m1_testbed.topology import to_networkx

    g = to_networkx(topo, only_up=True)
    load: Dict[Tuple[str, str], float] = {}
    paths_cache = cache if cache is not None else {}
    for (s, t), d in demands.items():
        if d <= EPS or s == t:
            continue
        key = (s, t)
        p = paths_cache.get(key)
        if p is None:
            try:
                p = tuple(nx.shortest_path(g, s, t, weight="weight"))
            except (nx.NetworkXNoPath, nx.NodeNotFound):
                p = ()
            paths_cache[key] = p
        for e in path_links(p):
            load[e] = load.get(e, 0.0) + d
    return load


def encode(state: NetworkState,
           prev_weights: Optional[Dict[Tuple[str, str], float]] = None,
           sp_cache: Optional[Dict] = None) -> GraphObservation:
    """Construit l'observation graphe a partir de l'etat du reseau."""
    topo = state.topology
    demands = state.demands()
    nodes = list(topo.nodes)
    node_pos = {n: i for i, n in enumerate(nodes)}
    links = list(topo.links)

    mean_cap = max(topo.mean_capacity(), EPS)
    max_cap = max(topo.max_capacity(), EPS)

    # ---- noeuds --------------------------------------------------------
    t_in = np.zeros(len(nodes))
    t_out = np.zeros(len(nodes))
    for (s, t), d in demands.items():
        if s in node_pos:
            t_out[node_pos[s]] += d
        if t in node_pos:
            t_in[node_pos[t]] += d

    deg = np.zeros(len(nodes))
    for l in links:
        if l.up:
            deg[node_pos[l.src]] += 1
    max_deg = max(deg.max(), 1.0)

    nf = np.zeros((len(nodes), N_NODE_FEATURES), dtype=np.float32)
    nf[:, 0] = t_in / mean_cap
    nf[:, 1] = t_out / mean_cap
    nf[:, 2] = deg / max_deg
    nf[:, 3] = (t_in + t_out > EPS).astype(np.float32)

    # ---- liens ---------------------------------------------------------
    util = state.stats.utilization_map() if state.stats.links else {}
    sp_load = shortest_path_loads(topo, demands, sp_cache)

    lf = np.zeros((len(links), N_LINK_FEATURES), dtype=np.float32)
    ei = np.zeros((2, len(links)), dtype=np.int64)
    for i, l in enumerate(links):
        cap = max(l.capacity_mbps, EPS)
        lf[i, 0] = cap / max_cap
        lf[i, 1] = min(util.get(l.key, 0.0), 5.0)
        lf[i, 2] = min(sp_load.get(l.key, 0.0) / cap, 5.0)
        lf[i, 3] = (prev_weights.get(l.key, 1.0) / W_MAX) if prev_weights else 1.0 / W_MAX
        lf[i, 4] = 1.0 if l.up else 0.0
        ei[0, i] = node_pos[l.src]
        ei[1, i] = node_pos[l.dst]

    nf = np.nan_to_num(nf, nan=0.0, posinf=5.0, neginf=0.0)
    lf = np.nan_to_num(lf, nan=0.0, posinf=5.0, neginf=0.0)
    return GraphObservation(nf, lf, ei, tuple(nodes),
                            tuple(l.key for l in links))
