"""M3 - Decodage d'une action en proportions par chemin.

Responsable : T6.

L'agent produit **un poids par lien**, pas une proportion par chemin. C'est le
choix central de la conception : le nombre de sorties croit comme |E| et non
comme |V|^2 . K, ce qui borne l'espace d'actions et permet a une meme politique
de servir des topologies de tailles differentes.

Le decodage suit le routage \"softmin\" de Valadarsky et al. (2017) :

    w_e      = 1 + (W_max - 1) * sigmoid(a_e)
    x_{k,p}  = softmax_p( -beta * somme_{e dans p} w_e )

Un chemin court en poids recoit donc une grande part. Les proportions
inferieures a `x_min` sont annulees puis le reste renormalise, ce qui borne le
nombre de seaux par groupe OpenFlow (controle C6).
"""

from __future__ import annotations

from typing import Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

from ..contracts import (EPS, ODPair, ODSplit, PathNodes, PathSplit,
                         Representation, RoutingProposal, Topology, path_links)
from .paths import PathCatalog

W_MAX = 20.0
BETA = 1.0
X_MIN = 0.05


def sigmoid(x: np.ndarray) -> np.ndarray:
    """Sigmoide numeriquement stable."""
    out = np.empty_like(x, dtype=float)
    pos = x >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    ex = np.exp(x[~pos])
    out[~pos] = ex / (1.0 + ex)
    return out


def action_to_weights(action: np.ndarray, link_order: Sequence[Tuple[str, str]],
                      w_max: float = W_MAX) -> Dict[Tuple[str, str], float]:
    """Transforme l'action brute (reels non bornes) en poids dans [1, w_max]."""
    a = np.asarray(action, dtype=float).reshape(-1)
    a = np.nan_to_num(a, nan=0.0, posinf=10.0, neginf=-10.0)
    w = 1.0 + (w_max - 1.0) * sigmoid(a)
    return {e: float(w[i]) for i, e in enumerate(link_order)}


def weights_to_splits(weights: Mapping[Tuple[str, str], float],
                      catalog: PathCatalog,
                      pairs: Sequence[ODPair],
                      beta: float = BETA,
                      x_min: float = X_MIN,
                      max_buckets: Optional[int] = None) -> Tuple[ODSplit, ...]:
    """Routage softmin : des poids de liens aux proportions par chemin."""
    splits = []
    for (s, t) in pairs:
        cands = catalog.candidates(s, t)
        if not cands:
            continue
        costs = np.array(
            [sum(weights.get(e, 1.0) for e in path_links(p)) for p in cands],
            dtype=float)
        z = -beta * (costs - costs.min())      # stabilite numerique
        ex = np.exp(z)
        ratios = ex / ex.sum()

        # elagage des parts negligeables, puis renormalisation
        keep = ratios >= x_min
        if not keep.any():
            keep = np.zeros_like(ratios, dtype=bool)
            keep[int(np.argmax(ratios))] = True
        if max_buckets is not None and int(keep.sum()) > max_buckets:
            order = np.argsort(-ratios)
            keep = np.zeros_like(ratios, dtype=bool)
            keep[order[:max_buckets]] = True
        r = np.where(keep, ratios, 0.0)
        r = r / r.sum()

        splits.append(ODSplit(
            src=s, dst=t,
            paths=tuple(PathSplit(nodes=cands[i], ratio=float(r[i]))
                        for i in range(len(cands)) if r[i] > 0.0),
        ))
    return tuple(splits)


class ActionDecoder:
    """Decodeur reutilise par les politiques apprises (GNN et perceptron)."""

    def __init__(self, catalog: PathCatalog, w_max: float = W_MAX,
                 beta: float = BETA, x_min: float = X_MIN,
                 max_buckets: Optional[int] = 8) -> None:
        self.catalog = catalog
        self.w_max = w_max
        self.beta = beta
        self.x_min = x_min
        self.max_buckets = max_buckets

    def set_catalog(self, catalog: PathCatalog) -> None:
        self.catalog = catalog

    def decode(self, action: np.ndarray,
               link_order: Sequence[Tuple[str, str]],
               pairs: Sequence[ODPair],
               proposal_id: str, cycle: int, topology_id: str,
               policy_name: str, model_id: Optional[str] = None,
               inference_ms: float = 0.0) -> RoutingProposal:
        weights = action_to_weights(action, link_order, self.w_max)
        splits = weights_to_splits(weights, self.catalog, pairs,
                                   beta=self.beta, x_min=self.x_min,
                                   max_buckets=self.max_buckets)
        return RoutingProposal(
            proposal_id=proposal_id, cycle=cycle, topology_id=topology_id,
            splits=splits, representation=Representation.LINK_WEIGHTS,
            policy_name=policy_name, model_id=model_id,
            link_weights=weights, inference_ms=inference_ms)
