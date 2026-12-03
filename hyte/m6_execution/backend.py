"""M6 - Interface du plan de donnees et simulateur fluide.

Responsable : T7, avec T2 pour le simulateur.

`NetworkBackend` est l'adaptateur qui permet au **meme code de decision** de
tourner en simulation et dans Mininet. C'est ce qui rend le projet faisable en
huit semaines : les modules M2 a M5 se developpent et se testent contre
`SimBackend`, sans attendre que le banc SDN soit pret, et l'integration finale
ne change qu'une ligne de configuration.

    SimBackend  : modele fluide, instantane, deterministe -> entrainement,
                  tests unitaires, grandes campagnes.
    RyuBackend  : client REST/WebSocket du controleur -> emulation Mininet.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from ..contracts import (EPS, ApplyResult, EventType, LinkStats,
                         LinkStatsSnapshot, NetworkEvent, ODPair,
                         RoutingConfig, Topology)
from ..m4_verification.checks import link_loads, utilizations


class NetworkBackend(ABC):
    """Tout ce que l'agent peut faire au reseau."""

    @abstractmethod
    def get_topology(self) -> Topology:
        """Topologie courante, etat des liens compris."""

    @abstractmethod
    def get_link_stats(self, window_s: float) -> LinkStatsSnapshot:
        """Compteurs agreges sur la fenetre (I1)."""

    @abstractmethod
    def apply(self, config: RoutingConfig) -> ApplyResult:
        """Installe une configuration (I6)."""

    @abstractmethod
    def subscribe(self, callback: Callable[[NetworkEvent], None]) -> None:
        """Abonne l'agent aux evenements du reseau (I7)."""

    def close(self) -> None:          # pragma: no cover - surcharge optionnelle
        """Libere les ressources."""

    @property
    def name(self) -> str:
        return type(self).__name__


# =====================================================================
#  Simulateur fluide
# =====================================================================


class FluidSimulator:
    """Modele fluide : la charge d'un lien est la somme des flux qui l'empruntent.

    Pas de paquets, pas de files d'attente : on resout directement
    l'equation (1.1). Le delai est estime par une approximation M/M/1 sur la
    partie file d'attente, ce qui suffit pour comparer des routages entre eux.
    """

    def __init__(self, topo: Topology) -> None:
        self.topo = topo

    def set_topology(self, topo: Topology) -> None:
        self.topo = topo

    def loads(self, config: Optional[RoutingConfig],
              demands: Dict[ODPair, float]) -> Dict[Tuple[str, str], float]:
        if config is None:
            return {}
        return link_loads(config, self.topo, demands)

    def utilization(self, config: Optional[RoutingConfig],
                    demands: Dict[ODPair, float]) -> Dict[Tuple[str, str], float]:
        if config is None:
            return {l.key: 0.0 for l in self.topo.links if l.up}
        return utilizations(config, self.topo, demands)

    def mean_delay_ms(self, config: Optional[RoutingConfig],
                      demands: Dict[ODPair, float]) -> float:
        """Delai moyen vu par le trafic : propagation + attente M/M/1."""
        if config is None:
            return 0.0
        util = self.utilization(config, demands)
        lm = self.topo.link_map()
        total_d = sum(d for d in demands.values() if d > EPS)
        if total_d <= EPS:
            return 0.0
        acc = 0.0
        for s in config.splits:
            d = demands.get(s.key, 0.0)
            if d <= EPS:
                continue
            for p in s.paths:
                path_delay = 0.0
                for i in range(len(p.nodes) - 1):
                    e = (p.nodes[i], p.nodes[i + 1])
                    l = lm.get(e)
                    if l is None:
                        continue
                    rho = min(util.get(e, 0.0), 0.99)
                    # attente M/M/1 ramenee au temps de service du lien
                    queue = (rho / (1.0 - rho)) * (1500 * 8 / max(l.capacity_mbps, EPS) / 1000.0)
                    path_delay += l.delay_ms + queue
                acc += (d / total_d) * p.ratio * path_delay
        return acc

    def loss_rate(self, config: Optional[RoutingConfig],
                  demands: Dict[ODPair, float]) -> float:
        """Taux de perte : part du trafic au-dela de la capacite des liens."""
        if config is None:
            return 0.0
        loads = self.loads(config, demands)
        lm = self.topo.link_map()
        over = total = 0.0
        for e, v in loads.items():
            l = lm.get(e)
            if l is None:
                continue
            total += v
            over += max(0.0, v - l.capacity_mbps)
        return over / total if total > EPS else 0.0


class SimBackend(NetworkBackend):
    """Backend de simulation : le reseau est un modele fluide.

    Le trafic est pilote de l'exterieur par `set_demands` : c'est le banc
    d'essai (M1) ou la campagne (M9) qui decide quelle matrice est active a
    chaque instant.
    """

    def __init__(self, topo: Topology,
                 demands: Optional[Dict[ODPair, float]] = None,
                 apply_latency_ms: float = 5.0) -> None:
        self._topo = topo
        self._sim = FluidSimulator(topo)
        self._demands: Dict[ODPair, float] = dict(demands or {})
        self._config: Optional[RoutingConfig] = None
        self._subs: List[Callable[[NetworkEvent], None]] = []
        self.apply_latency_ms = apply_latency_ms
        self.applied_versions: List[int] = []
        self._clock = 0.0

    # ---- pilotage externe --------------------------------------------
    def set_demands(self, demands: Dict[ODPair, float]) -> None:
        self._demands = dict(demands)

    def advance(self, seconds: float) -> None:
        self._clock += seconds

    @property
    def now(self) -> float:
        return self._clock

    @property
    def config(self) -> Optional[RoutingConfig]:
        return self._config

    @property
    def simulator(self) -> FluidSimulator:
        return self._sim

    # ---- interface NetworkBackend -------------------------------------
    def get_topology(self) -> Topology:
        return self._topo

    def get_link_stats(self, window_s: float) -> LinkStatsSnapshot:
        util = self._sim.utilization(self._config, self._demands)
        links = tuple(
            LinkStats(src=l.src, dst=l.dst,
                      rate_mbps=util.get(l.key, 0.0) * l.capacity_mbps,
                      utilization=util.get(l.key, 0.0),
                      drops=max(0.0, util.get(l.key, 0.0) - 1.0))
            for l in self._topo.links if l.up)

        # compteurs des ports d'hote : ce que lit un controleur reel en
        # relevant tous les ports du commutateur, le port d'acces compris.
        egress: Dict[str, float] = {n: 0.0 for n in self._topo.nodes}
        ingress: Dict[str, float] = {n: 0.0 for n in self._topo.nodes}
        for (s, t), d in self._demands.items():
            if d <= EPS:
                continue
            egress[s] = egress.get(s, 0.0) + d
            ingress[t] = ingress.get(t, 0.0) + d

        return LinkStatsSnapshot(timestamp=self._clock, window_s=window_s,
                                 links=links, node_egress=egress,
                                 node_ingress=ingress)

    def apply(self, config: RoutingConfig) -> ApplyResult:
        self._config = config
        self.applied_versions.append(config.version)
        n_groups = len(config.splits)
        n_flows = sum(len(s.paths) for s in config.splits) * 2
        return ApplyResult(ok=True, version=config.version,
                           phase1_ms=self.apply_latency_ms * 0.6,
                           phase2_ms=self.apply_latency_ms * 0.4,
                           groups_modified=n_groups, flows_installed=n_flows)

    def subscribe(self, callback: Callable[[NetworkEvent], None]) -> None:
        self._subs.append(callback)

    # ---- injection de pannes -------------------------------------------
    def fail_link(self, src: str, dst: str) -> None:
        """Coupe un lien et previent l'agent, comme le ferait un PORT_STATUS."""
        self._topo = self._topo.with_link_state(src, dst, up=False)
        self._sim.set_topology(self._topo)
        self._emit(NetworkEvent(EventType.LINK_DOWN, self._clock, (src, dst)))

    def restore_link(self, src: str, dst: str) -> None:
        self._topo = self._topo.with_link_state(src, dst, up=True)
        self._sim.set_topology(self._topo)
        self._emit(NetworkEvent(EventType.LINK_UP, self._clock, (src, dst)))

    def _emit(self, event: NetworkEvent) -> None:
        for cb in list(self._subs):
            cb(event)

    # ---- mesures pour l'evaluation --------------------------------------
    def measured_mlu(self) -> float:
        util = self._sim.utilization(self._config, self._demands)
        return max(util.values(), default=0.0)

    def measured_delay_ms(self) -> float:
        return self._sim.mean_delay_ms(self._config, self._demands)

    def measured_loss(self) -> float:
        return self._sim.loss_rate(self._config, self._demands)
