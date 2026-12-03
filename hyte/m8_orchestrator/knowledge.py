"""M8 - Base de connaissances (le K de MAPE-K).

Responsable : T1.

Tout ce que l'agent sait du reseau et de son propre passe, en un seul endroit :
topologie courante, chemins candidats, configuration installee, configuration
ECMP de repli, historique des matrices et des decisions.

La configuration ECMP de repli est **recalculee a chaque changement de
topologie**, jamais au moment ou le repli est declenche : c'est ce qui permet
de replier en moins d'une seconde (ENF-05).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Sequence, Tuple

from ..contracts import (DecisionRecord, ODPair, RoutingConfig, Topology,
                         TrafficMatrix)
from ..m3_decision.baselines import ecmp_config
from ..m3_decision.paths import PathCatalog


class KnowledgeBase:
    """Memoire de l'agent."""

    def __init__(self, topo: Topology, k_paths: int = 4,
                 history_size: int = 64, max_buckets: int = 8) -> None:
        self.k_paths = k_paths
        self.max_buckets = max_buckets
        self.topology = topo
        self.catalog = PathCatalog(topo, k=k_paths)
        self.current: Optional[RoutingConfig] = None
        self.ecmp: RoutingConfig = ecmp_config(topo, self.catalog.pairs(), 0,
                                               max_buckets)
        self.tm_history: Deque[Dict[ODPair, float]] = deque(maxlen=history_size)
        self.decisions: List[DecisionRecord] = []
        self._version = 1
        self.topology_changes = 0

    # -----------------------------------------------------------------
    def next_version(self) -> int:
        v = self._version
        self._version += 1
        return v

    # -----------------------------------------------------------------
    def update_topology(self, topo: Topology) -> None:
        """Changement d'etat d'un lien : chemins et repli sont recalcules."""
        self.topology = topo
        self.catalog = PathCatalog(topo, k=self.k_paths)
        self.ecmp = ecmp_config(topo, self.catalog.pairs(),
                                self.next_version(), self.max_buckets)
        self.topology_changes += 1

    def set_current(self, config: Optional[RoutingConfig]) -> None:
        self.current = config

    def record_tm(self, demands: Dict[ODPair, float]) -> None:
        self.tm_history.append(dict(demands))

    def record_decision(self, record: DecisionRecord) -> None:
        self.decisions.append(record)

    # -----------------------------------------------------------------
    def pairs(self) -> List[ODPair]:
        return self.catalog.pairs()

    def last_demands(self) -> Optional[Dict[ODPair, float]]:
        return self.tm_history[-1] if self.tm_history else None

    def stats(self) -> Dict[str, object]:
        return {
            "topology": self.topology.topology_id,
            "nodes": self.topology.n_nodes,
            "links_up": len(self.topology.active_links()),
            "pairs": len(self.catalog),
            "config_version": self.current.version if self.current else None,
            "decisions": len(self.decisions),
            "topology_changes": self.topology_changes,
        }
