"""M3 - Catalogue de chemins candidats.

Responsable : T6.

Pour chaque couple OD, on pre-calcule les K plus courts chemins simples
(algorithme de Yen, via NetworkX). Tout le systeme ne raisonne ensuite que sur
ces chemins :

* l'agent RL choisit des proportions sur K chemins, pas sur l'ensemble des
  chemins possibles : l'espace d'actions reste borne ;
* le PL de projection est restreint a ces memes chemins : il reste petit ;
* les chemins etant simples par construction, aucune proposition ne peut
  contenir de boucle (verrou \"stabilite\" de la fiche).

Le catalogue est recalcule a chaque changement d'etat d'un lien, sur le graphe
residuel (seuls les liens actifs sont consideres).
"""

from __future__ import annotations

from itertools import islice
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import networkx as nx

from ..contracts import ODPair, PathNodes, Topology
from ..m1_testbed.topology import to_networkx

DEFAULT_K = 4


class PathCatalog:
    """Les K chemins candidats de chaque couple OD, sur les liens actifs."""

    def __init__(self, topo: Topology, k: int = DEFAULT_K,
                 weight: str = "weight",
                 pairs: Optional[Iterable[ODPair]] = None) -> None:
        self.topology_id = topo.topology_id
        self.k = k
        self.weight = weight
        self._paths: Dict[ODPair, Tuple[PathNodes, ...]] = {}
        self._build(topo, pairs)

    # ---- construction ------------------------------------------------
    def _build(self, topo: Topology, pairs: Optional[Iterable[ODPair]]) -> None:
        g = to_networkx(topo, only_up=True)
        if pairs is None:
            nodes = list(topo.nodes)
            pairs = [(s, t) for s in nodes for t in nodes if s != t]
        for s, t in pairs:
            if s not in g or t not in g:
                continue
            try:
                gen = nx.shortest_simple_paths(g, s, t, weight=self.weight)
                found = tuple(tuple(p) for p in islice(gen, self.k))
            except (nx.NetworkXNoPath, nx.NodeNotFound):
                found = ()
            if found:
                self._paths[(s, t)] = found

    # ---- acces -------------------------------------------------------
    def candidates(self, s: str, t: str) -> Tuple[PathNodes, ...]:
        return self._paths.get((s, t), ())

    def has(self, s: str, t: str) -> bool:
        return bool(self._paths.get((s, t)))

    def pairs(self) -> List[ODPair]:
        return sorted(self._paths)

    def all_paths(self) -> Dict[ODPair, Tuple[PathNodes, ...]]:
        return dict(self._paths)

    def __len__(self) -> int:
        return len(self._paths)

    def __repr__(self) -> str:  # pragma: no cover - affichage
        n = sum(len(v) for v in self._paths.values())
        return (f"PathCatalog({self.topology_id}, k={self.k}, "
                f"{len(self._paths)} couples, {n} chemins)")

    def restricted_to(self, pairs: Iterable[ODPair]) -> "PathCatalog":
        """Vue du catalogue limitee a certains couples (matrices creuses)."""
        out = object.__new__(PathCatalog)
        out.topology_id = self.topology_id
        out.k = self.k
        out.weight = self.weight
        keep = set(pairs)
        out._paths = {k: v for k, v in self._paths.items() if k in keep}
        return out


def ecmp_paths(topo: Topology, s: str, t: str,
               weight: str = "weight") -> Tuple[PathNodes, ...]:
    """Tous les plus courts chemins de meme cout entre s et t (base d'ECMP)."""
    g = to_networkx(topo, only_up=True)
    try:
        return tuple(tuple(p) for p in nx.all_shortest_paths(g, s, t, weight=weight))
    except (nx.NetworkXNoPath, nx.NodeNotFound):
        return ()


def shortest_path(topo: Topology, s: str, t: str,
                  weight: str = "weight") -> Optional[PathNodes]:
    """Plus court chemin unique (depart ex aequo : ordre deterministe de NetworkX)."""
    g = to_networkx(topo, only_up=True)
    try:
        return tuple(nx.shortest_path(g, s, t, weight=weight))
    except (nx.NetworkXNoPath, nx.NodeNotFound):
        return None


def path_cost(topo: Topology, nodes: Sequence[str], weight: str = "delay") -> float:
    """Cout d'un chemin selon l'attribut choisi (delai de propagation par defaut)."""
    lm = topo.link_map()
    total = 0.0
    for i in range(len(nodes) - 1):
        l = lm.get((nodes[i], nodes[i + 1]))
        if l is None:
            return float("inf")
        total += l.delay_ms if weight == "delay" else 1.0
    return total
