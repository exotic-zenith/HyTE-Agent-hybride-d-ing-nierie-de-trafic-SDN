"""M3 - TEEnv : environnement d'entrainement.

Responsable : T6, avec T2 pour les generateurs.

L'entrainement n'utilise ni Mininet ni Ryu : le reseau est simule par un modele
**fluide** (la charge d'un lien est la somme des contributions des chemins qui
l'empruntent, equation 1.1). Un pas de simulation coute quelques millisecondes
au lieu de quelques secondes, ce qui rend l'apprentissage possible dans le
temps du projet.

Recompense (equation 1.3) :

    r = - MLU / MLU*  - alpha_c * churn  - alpha_v * [proposition invalide]

La normalisation par l'optimum MLU* rend la recompense comparable d'une
topologie a l'autre : sans elle, l'agent apprendrait surtout a reconnaitre
quelle topologie est \"facile\".

**Pool d'episodes.** Les series de matrices sont tirees une fois pour toutes a
la construction, pas regenerees a chaque episode. Deux raisons :

1. *vitesse* : l'optimum MLU* de chaque etat n'est resolu qu'une fois, puis lu
   dans le cache. Sans cela, un PL par pas rend l'entrainement 10 fois plus
   lent ;
2. *methode* : le jeu d'entrainement est fige et disjoint du jeu de test, ce
   qu'exige ENF-12. Un pool tire au hasard a chaque episode melangerait les
   deux.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..contracts import (EPS, LinkStats, LinkStatsSnapshot, NetworkState,
                         ODPair, RoutingConfig, TMEstimate, Topology,
                         TrafficMatrix)
from ..m1_testbed.traffic import temporal_series
from ..m4_verification.checks import churn as churn_metric
from ..m4_verification.checks import compute_mlu, utilizations
from ..m4_verification.lp_optimum import solve_mcf_optimum
from .decoder import ActionDecoder
from .features import GraphObservation, encode
from .paths import PathCatalog


@dataclass
class EnvConfig:
    """Parametres d'un environnement d'entrainement."""

    episode_length: int = 32
    k_paths: int = 4
    target_loads: Tuple[float, ...] = (0.3, 0.5, 0.7, 0.9)
    #: series de matrices pre-generees par topologie (taille du pool)
    series_per_topology: int = 8
    fail_prob: float = 0.1
    alpha_churn: float = 0.5
    alpha_invalid: float = 1.0
    optimum_time_limit_s: float = 5.0


class _Episode:
    """Une topologie, une serie de matrices, et les optima correspondants."""

    __slots__ = ("topo", "series", "load", "seed", "optima")

    def __init__(self, topo: Topology, series: List[TrafficMatrix],
                 load: float, seed: int) -> None:
        self.topo = topo
        self.series = series
        self.load = load
        self.seed = seed
        #: optima memorises, par (signature de topologie, indice temporel)
        self.optima: Dict[Tuple[str, int], float] = {}


class TEEnv:
    """Environnement d'ingenierie de trafic, interface a la Gymnasium.

    L'interface suit `reset()/step()` sans dependre de Gymnasium : l'espace
    `Box` de Gymnasium ne sait pas representer un graphe de taille variable
    sans remplissage artificiel.
    """

    def __init__(self, topologies: Sequence[Topology], cfg: EnvConfig,
                 seed: int = 0) -> None:
        if not topologies:
            raise ValueError("au moins une topologie est requise")
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)
        self._catalogs: Dict[str, PathCatalog] = {}
        self.lp_calls = 0

        # ---- pool d'episodes, tire une fois ---------------------------
        self.pool: List[_Episode] = []
        for ti, topo in enumerate(topologies):
            for si in range(cfg.series_per_topology):
                s = int(seed * 1_000_003 + ti * 9973 + si)
                load = float(cfg.target_loads[si % len(cfg.target_loads)])
                series = temporal_series(topo, seed=s,
                                         length=cfg.episode_length,
                                         target_load=load)
                self.pool.append(_Episode(topo, series, load, s))

        self.episode: _Episode = self.pool[0]
        self.topo: Topology = self.episode.topo
        self.catalog: PathCatalog = self._catalog_for(self.topo)
        self.decoder = ActionDecoder(self.catalog)
        self.t = 0
        self.prev_config: Optional[RoutingConfig] = None
        self.prev_weights: Optional[Dict[Tuple[str, str], float]] = None
        self._sp_cache: Dict = {}
        self._fail_at: Optional[int] = None
        self._failed_link: Optional[Tuple[str, str]] = None

    # -----------------------------------------------------------------
    @staticmethod
    def _topo_key(topo: Topology) -> str:
        """Signature d'une topologie, liens actifs compris (change apres panne)."""
        return topo.topology_id + "|" + ",".join(
            sorted(l.name for l in topo.links if l.up))

    def _catalog_for(self, topo: Topology) -> PathCatalog:
        key = self._topo_key(topo)
        cat = self._catalogs.get(key)
        if cat is None:
            cat = PathCatalog(topo, k=self.cfg.k_paths)
            self._catalogs[key] = cat
        return cat

    @property
    def n_links(self) -> int:
        return self.topo.n_links

    # -----------------------------------------------------------------
    def reset(self, seed: Optional[int] = None,
              episode_index: Optional[int] = None) -> GraphObservation:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        i = (episode_index if episode_index is not None
             else int(self.rng.integers(len(self.pool))))
        self.episode = self.pool[i % len(self.pool)]
        self.topo = self.episode.topo
        self.catalog = self._catalog_for(self.topo)
        self.decoder.set_catalog(self.catalog)
        self.t = 0
        self.prev_config = None
        self.prev_weights = None
        self._sp_cache = {}
        self._failed_link = None
        self._fail_at = None
        if self.cfg.fail_prob > 0 and self.rng.random() < self.cfg.fail_prob:
            self._fail_at = int(self.rng.integers(
                max(1, self.cfg.episode_length // 4), self.cfg.episode_length))
        return self._observe()

    # -----------------------------------------------------------------
    def _current_demands(self) -> Dict[ODPair, float]:
        return dict(self.episode.series[min(self.t, len(self.episode.series) - 1)].demands)

    def _optimum(self, demands: Dict[ODPair, float]) -> float:
        """MLU optimale de l'etat courant, memorisee dans l'episode."""
        key = (self._topo_key(self.topo), self.t)
        val = self.episode.optima.get(key)
        if val is None:
            self.lp_calls += 1
            r = solve_mcf_optimum(self.topo, demands,
                                  time_limit_s=self.cfg.optimum_time_limit_s)
            val = r.objective if r.ok else float("inf")
            self.episode.optima[key] = val
        return val

    def _state(self) -> NetworkState:
        dem = self._current_demands()
        util = {}
        if self.prev_config is not None:
            util = utilizations(self.prev_config, self.topo, dem)
        stats = LinkStatsSnapshot(
            timestamp=float(self.t), window_s=1.0,
            links=tuple(LinkStats(l.src, l.dst,
                                  util.get(l.key, 0.0) * l.capacity_mbps,
                                  util.get(l.key, 0.0))
                        for l in self.topo.links))
        return NetworkState(cycle=self.t, timestamp=float(self.t),
                            topology=self.topo,
                            tm=TMEstimate(dem, 1.0, "exact"),
                            stats=stats, current_config=self.prev_config)

    def _observe(self) -> GraphObservation:
        return encode(self._state(), self.prev_weights, self._sp_cache)

    # -----------------------------------------------------------------
    def step(self, action: np.ndarray) -> Tuple[GraphObservation, float, bool, Dict]:
        """Applique une action : decodage, simulation fluide, recompense."""
        state = self._state()
        dem = state.demands()
        pairs = [k for k in dem if self.catalog.has(*k)]

        proposal = self.decoder.decode(
            action, list(self.topo.link_map().keys()), pairs,
            proposal_id=f"train-{self.t}", cycle=self.t,
            topology_id=self.topo.topology_id, policy_name="train")

        mlu = compute_mlu(proposal, self.topo, dem)
        invalid = 1.0 if (not proposal.splits or not np.isfinite(mlu)) else 0.0

        cfg = RoutingConfig(version=self.t, topology_id=self.topo.topology_id,
                            splits=proposal.splits, predicted_mlu=mlu)
        ch = churn_metric(cfg, self.prev_config, dem) if self.prev_config else 0.0

        opt = self._optimum(dem)
        ratio = mlu / opt if (opt > EPS and np.isfinite(opt)) else mlu
        reward = -ratio - self.cfg.alpha_churn * ch - self.cfg.alpha_invalid * invalid

        self.prev_config = cfg
        self.prev_weights = dict(proposal.link_weights or {})

        self.t += 1
        if self._fail_at is not None and self.t == self._fail_at:
            self._inject_failure()

        done = self.t >= self.cfg.episode_length
        info = {"mlu": mlu, "optimum": opt, "gap": (ratio - 1.0) * 100.0,
                "churn": ch, "invalid": invalid,
                "failed_link": self._failed_link}
        return self._observe(), float(reward), done, info

    # -----------------------------------------------------------------
    def _inject_failure(self) -> None:
        """Coupe un lien au hasard, en gardant le graphe fortement connexe."""
        from ..m1_testbed.topology import is_connected

        candidates = [l for l in self.topo.links if l.up and l.src < l.dst]
        order = self.rng.permutation(len(candidates))
        for i in order:
            l = candidates[int(i)]
            trial = self.topo.with_link_state(l.src, l.dst, up=False)
            if is_connected(trial):
                self.topo = trial
                self._failed_link = (l.src, l.dst)
                self.catalog = self._catalog_for(self.topo)
                self.decoder.set_catalog(self.catalog)
                self._sp_cache = {}
                return

    # -----------------------------------------------------------------
    def precompute_optima(self, verbose: bool = False) -> int:
        """Resout d'avance les optima de tout le pool (sans pannes).

        Appele avant l'entrainement : les PL sont alors tous resolus une fois,
        et la boucle d'apprentissage ne fait plus que de l'inference.
        """
        n = 0
        for ep in self.pool:
            key_topo = self._topo_key(ep.topo)
            for t, tm in enumerate(ep.series):
                key = (key_topo, t)
                if key in ep.optima:
                    continue
                r = solve_mcf_optimum(ep.topo, dict(tm.demands),
                                      time_limit_s=self.cfg.optimum_time_limit_s)
                ep.optima[key] = r.objective if r.ok else float("inf")
                n += 1
            if verbose:
                print(f"  optima {ep.topo.topology_id} "
                      f"(charge {ep.load}) : {len(ep.series)} pas")
        self.lp_calls += n
        return n
