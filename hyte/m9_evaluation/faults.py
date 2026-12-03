"""M9 - Injection de fautes : verifier que le garde-fou se declenche.

Responsable : T3, avec T8.

Un garde-fou dont on n'a jamais vu le declenchement n'est pas un garde-fou.
La fiche exige d'ailleurs que le repli soit **teste**. Ce module fabrique des
propositions corrompues et des conditions degradees, puis la campagne verifie
que chaque faute produit bien la decision attendue (EF-23).

    corrupt_ratios   proportions qui ne somment plus a 1      -> C3
    inject_nan       valeur non finie                         -> C1 -> FALLBACK
    broken_path      chemin passant par un lien inexistant    -> C4
    loop_path        chemin repassant par un noeud            -> C5
    drop_pairs       couples OD absents de la proposition     -> C2
    overload         proposition qui sature volontairement    -> C7
    too_many_buckets plus de seaux que la limite materielle   -> C6
    latency          retard artificiel                        -> R2 (echeance)
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..contracts import (Action, ODSplit, PathSplit, RoutingProposal,
                         Topology, VerifStatus)


@dataclass
class FaultSpec:
    """Une faute a injecter et le comportement attendu."""

    name: str
    description: str
    expected_status: Optional[VerifStatus] = None
    expected_actions: Tuple[Action, ...] = ()


#: Catalogue des fautes et de leurs effets attendus.
CATALOG: Dict[str, FaultSpec] = {
    "corrupt_ratios": FaultSpec(
        "corrupt_ratios", "proportions qui ne somment pas a 1",
        VerifStatus.PROJECTED, (Action.APPLY, Action.HOLD)),
    "inject_nan": FaultSpec(
        "inject_nan", "proportion non finie (NaN)",
        VerifStatus.REJECTED, (Action.FALLBACK,)),
    "broken_path": FaultSpec(
        "broken_path", "chemin empruntant un lien inexistant",
        VerifStatus.PROJECTED, (Action.APPLY, Action.HOLD)),
    "loop_path": FaultSpec(
        "loop_path", "chemin repassant par un noeud",
        VerifStatus.PROJECTED, (Action.APPLY, Action.HOLD)),
    "drop_pairs": FaultSpec(
        "drop_pairs", "la moitie des couples OD est absente",
        VerifStatus.REJECTED, (Action.FALLBACK,)),
    "overload": FaultSpec(
        "overload", "tout le trafic sur un seul chemin",
        VerifStatus.PROJECTED, (Action.APPLY, Action.HOLD)),
    "too_many_buckets": FaultSpec(
        "too_many_buckets", "plus de seaux que la limite materielle",
        VerifStatus.PROJECTED, (Action.APPLY, Action.HOLD)),
    "latency": FaultSpec(
        "latency", "retard artificiel au-dela de l'echeance",
        None, (Action.HOLD, Action.FALLBACK)),
}


class FaultInjector:
    """Corrompt une proposition de maniere reproductible."""

    def __init__(self, seed: int = 0, added_latency_s: float = 5.0) -> None:
        self.rng = np.random.default_rng(seed)
        #: retard injecte par la faute `latency`. Doit depasser l'echeance du
        #: cycle (0,8 x periode, soit 4 s par defaut) pour declencher R2.
        self.added_latency_s = added_latency_s

    # -----------------------------------------------------------------
    def apply(self, kind: str, proposal: RoutingProposal,
              topo: Optional[Topology] = None) -> RoutingProposal:
        """Retourne une copie corrompue de la proposition."""
        fn = getattr(self, f"_{kind}", None)
        if fn is None:
            raise KeyError(f"faute inconnue : {kind!r} "
                           f"(disponibles : {sorted(CATALOG)})")
        return fn(proposal, topo)

    # ---- fautes -------------------------------------------------------
    def _corrupt_ratios(self, p: RoutingProposal, topo) -> RoutingProposal:
        splits = []
        for i, s in enumerate(p.splits):
            if i % 3 == 0 and s.paths:
                factor = float(self.rng.uniform(1.5, 2.5))
                splits.append(ODSplit(s.src, s.dst, tuple(
                    PathSplit(x.nodes, x.ratio * factor) for x in s.paths)))
            else:
                splits.append(s)
        return _replace_splits(p, splits)

    def _inject_nan(self, p: RoutingProposal, topo) -> RoutingProposal:
        if not p.splits:
            return p
        splits = list(p.splits)
        s = splits[0]
        splits[0] = ODSplit(s.src, s.dst,
                            (PathSplit(s.paths[0].nodes, float("nan")),)
                            + s.paths[1:])
        return _replace_splits(p, splits)

    def _broken_path(self, p: RoutingProposal, topo) -> RoutingProposal:
        if not p.splits:
            return p
        splits = list(p.splits)
        s = splits[0]
        fake = (s.src, "__noeud_fantome__", s.dst)
        splits[0] = ODSplit(s.src, s.dst, (PathSplit(fake, 1.0),))
        return _replace_splits(p, splits)

    def _loop_path(self, p: RoutingProposal, topo) -> RoutingProposal:
        for i, s in enumerate(p.splits):
            nodes = s.paths[0].nodes
            if len(nodes) >= 3:
                looped = nodes[:-1] + (nodes[0],) + (nodes[-1],)
                splits = list(p.splits)
                splits[i] = ODSplit(s.src, s.dst, (PathSplit(looped, 1.0),))
                return _replace_splits(p, splits)
        return p

    def _drop_pairs(self, p: RoutingProposal, topo) -> RoutingProposal:
        keep = [s for i, s in enumerate(p.splits) if i % 2 == 0]
        return _replace_splits(p, keep)

    def _overload(self, p: RoutingProposal, topo) -> RoutingProposal:
        """Tout le trafic sur le premier chemin : sature les liens partages."""
        splits = [ODSplit(s.src, s.dst, (PathSplit(s.paths[0].nodes, 1.0),))
                  for s in p.splits if s.paths]
        return _replace_splits(p, splits)

    def _too_many_buckets(self, p: RoutingProposal, topo) -> RoutingProposal:
        splits = []
        for s in p.splits:
            if s.paths:
                base = s.paths[0].nodes
                n = 12
                splits.append(ODSplit(s.src, s.dst, tuple(
                    PathSplit(base, 1.0 / n) for _ in range(n))))
            else:
                splits.append(s)
        return _replace_splits(p, splits)

    def _latency(self, p: RoutingProposal, topo) -> RoutingProposal:
        """Ne corrompt pas la proposition : retarde le cycle (declenche R2)."""
        time.sleep(min(self.added_latency_s, 6.0))
        return p


def _replace_splits(p: RoutingProposal, splits) -> RoutingProposal:
    from dataclasses import replace
    return replace(p, splits=tuple(splits),
                   proposal_id=p.proposal_id + "-faute")


class FaultyPolicy:
    """Enveloppe une politique et corrompt sa sortie (pour les campagnes)."""

    def __init__(self, inner, kind: str, injector: Optional[FaultInjector] = None,
                 every: int = 1, start_cycle: int = 1) -> None:
        self.inner = inner
        self.kind = kind
        self.injector = injector or FaultInjector()
        self.every = every
        self.start_cycle = start_cycle
        self.name = f"{getattr(inner, 'name', 'policy')}+{kind}"
        self.n_injected = 0
        #: vrai si la derniere proposition a ete corrompue. La campagne ne
        #: juge la reaction du garde-fou que sur ces cycles-la : les cycles
        #: intermediaires portent une proposition saine.
        self.injected_now = False

    def set_catalog(self, catalog) -> None:
        if hasattr(self.inner, "set_catalog"):
            self.inner.set_catalog(catalog)

    def propose(self, state) -> RoutingProposal:
        p = self.inner.propose(state)
        self.injected_now = False
        if state.cycle >= self.start_cycle and \
                (state.cycle - self.start_cycle) % self.every == 0:
            self.n_injected += 1
            self.injected_now = True
            return self.injector.apply(self.kind, p, state.topology)
        return p
