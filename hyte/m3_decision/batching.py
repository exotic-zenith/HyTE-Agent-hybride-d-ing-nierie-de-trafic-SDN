"""M3 - Mise en lot de graphes de tailles differentes.

Responsable : T6.

PyTorch Geometric resout ce probleme avec `Batch` : on assemble les graphes
d'un lot en un seul graphe **bloc-diagonal**, en decalant les indices d'arcs,
et on garde deux vecteurs d'appartenance (`node_batch`, `link_batch`) qui
disent a quel exemple appartient chaque noeud et chaque lien.

Sans cette mise en lot, PPO traite les graphes un par un : mesure faite sur
Abilene, 46 ms par pas d'entrainement contre 7 ms avec. Sur 10^6 pas, c'est la
difference entre 13 heures et 2 heures.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence

import numpy as np
import torch

from .features import GraphObservation


@dataclass
class BatchedGraphs:
    """Plusieurs graphes assembles en un seul, bloc-diagonal."""

    node_features: torch.Tensor   # (total_nodes, 4)
    link_features: torch.Tensor   # (total_links, 5)
    edge_index: torch.Tensor      # (2, total_links), indices deja decales
    node_batch: torch.Tensor      # (total_nodes,) -> indice de l'exemple
    link_batch: torch.Tensor      # (total_links,) -> indice de l'exemple
    n_graphs: int

    def to(self, device: torch.device) -> "BatchedGraphs":
        return BatchedGraphs(
            self.node_features.to(device), self.link_features.to(device),
            self.edge_index.to(device), self.node_batch.to(device),
            self.link_batch.to(device), self.n_graphs)


def collate(observations: Sequence[GraphObservation]) -> BatchedGraphs:
    """Assemble des observations en un lot."""
    nfs, lfs, eis, nb, lb = [], [], [], [], []
    offset = 0
    for i, obs in enumerate(observations):
        nfs.append(torch.from_numpy(obs.node_features))
        lfs.append(torch.from_numpy(obs.link_features))
        eis.append(torch.from_numpy(obs.edge_index) + offset)
        nb.append(torch.full((obs.n_nodes,), i, dtype=torch.long))
        lb.append(torch.full((obs.n_links,), i, dtype=torch.long))
        offset += obs.n_nodes
    return BatchedGraphs(
        node_features=torch.cat(nfs, dim=0),
        link_features=torch.cat(lfs, dim=0),
        edge_index=torch.cat(eis, dim=1),
        node_batch=torch.cat(nb), link_batch=torch.cat(lb),
        n_graphs=len(observations))


def single(obs: GraphObservation) -> BatchedGraphs:
    """Un graphe seul, au meme format (utilise a l'inference)."""
    return BatchedGraphs(
        node_features=torch.from_numpy(obs.node_features),
        link_features=torch.from_numpy(obs.link_features),
        edge_index=torch.from_numpy(obs.edge_index),
        node_batch=torch.zeros(obs.n_nodes, dtype=torch.long),
        link_batch=torch.zeros(obs.n_links, dtype=torch.long),
        n_graphs=1)


def concat_actions(actions: Sequence[np.ndarray]) -> torch.Tensor:
    """Concatene les actions d'un lot dans l'ordre des liens du graphe assemble."""
    return torch.from_numpy(np.concatenate([np.asarray(a, dtype=np.float32)
                                            for a in actions]))


def segment_sum(values: torch.Tensor, index: torch.Tensor,
                n_segments: int) -> torch.Tensor:
    """Somme par exemple. Accepte (n,) comme (n, dim)."""
    shape = (n_segments,) + tuple(values.shape[1:])
    out = torch.zeros(shape, dtype=values.dtype, device=values.device)
    return out.index_add(0, index, values)


def segment_mean(values: torch.Tensor, index: torch.Tensor,
                 n_segments: int) -> torch.Tensor:
    """Moyenne par exemple."""
    total = segment_sum(values, index, n_segments)
    ones = torch.ones(values.shape[0], dtype=values.dtype, device=values.device)
    count = torch.zeros(n_segments, dtype=values.dtype, device=values.device)
    count = count.index_add(0, index, ones).clamp(min=1.0)
    if values.dim() > 1:
        count = count.unsqueeze(-1)
    return total / count


def segment_max(values: torch.Tensor, index: torch.Tensor,
                n_segments: int) -> torch.Tensor:
    """Maximum par exemple (lecture globale \"max\" du critique)."""
    shape = (n_segments,) + tuple(values.shape[1:])
    out = torch.full(shape, float("-inf"), dtype=values.dtype,
                     device=values.device)
    out = out.index_reduce(0, index, values, "amax", include_self=True)
    return torch.nan_to_num(out, neginf=0.0)
