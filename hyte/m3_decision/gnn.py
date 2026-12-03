"""M3 - TEGNN : reseau de neurones sur graphe pour l'ingenierie de trafic.

Responsable : T6.

Architecture (conception, section III.1.2) :

    encodeur      : perceptrons noeud et lien -> dimension h
    propagation   : L couches de passage de messages a la GINE
                    (les caracteristiques de lien entrent dans le message)
    tete acteur   : par lien, a partir de [h_u || h_v || h_e] -> mu
    tete critique : lecture globale (moyenne et maximum) -> V(s)

Le passage de messages est ecrit directement en PyTorch avec `index_add`
plutot qu'avec PyTorch Geometric : une seule dependance, une installation
simple sur les postes etudiants, et un calcul identique a `GINEConv`.

Point cle pour la generalisation : **aucun parametre ne depend de la taille du
graphe**. Les memes poids traitent 11 ou 50 noeuds ; seul le nombre de sorties
change, puisqu'il y a une sortie par lien.

Tout passe par `BatchedGraphs`, y compris un graphe seul : le code
d'entrainement et le code d'inference suivent alors le meme chemin.
"""

from __future__ import annotations

import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .batching import BatchedGraphs, segment_max, segment_mean, segment_sum
from .features import N_LINK_FEATURES, N_NODE_FEATURES

LOG_2PI = math.log(2.0 * math.pi)


def mlp(sizes, act=nn.ReLU, out_act=None) -> nn.Sequential:
    layers = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2:
            layers.append(act())
    if out_act is not None:
        layers.append(out_act())
    return nn.Sequential(*layers)


def gauss_logp(x: torch.Tensor, mu: torch.Tensor,
               log_std: torch.Tensor) -> torch.Tensor:
    """Log-densite gaussienne, terme a terme."""
    var = torch.exp(2.0 * log_std)
    return -0.5 * (((x - mu) ** 2) / var + 2.0 * log_std + LOG_2PI)


class GINELayer(nn.Module):
    """Passage de messages tenant compte des attributs de lien.

        m_{u->v} = ReLU(h_u + h_{uv})
        h_v'     = LayerNorm( MLP((1 + eps) h_v + somme_u m_{u->v}) + h_v )

    C'est la formulation de GINEConv (Hu et al., 2020), ecrite a la main.
    """

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.eps = nn.Parameter(torch.zeros(1))
        self.mlp = mlp([dim, 2 * dim, dim])
        self.norm = nn.LayerNorm(dim)

    def forward(self, h: torch.Tensor, he: torch.Tensor,
                edge_index: torch.Tensor) -> torch.Tensor:
        src, dst = edge_index[0], edge_index[1]
        msg = F.relu(h.index_select(0, src) + he)
        agg = torch.zeros_like(h).index_add(0, dst, msg)
        return self.norm(self.mlp((1.0 + self.eps) * h + agg) + h)


class TEGNN(nn.Module):
    """Politique (une sortie par lien) et fonction de valeur sur graphe."""

    is_graph_model = True

    def __init__(self, hidden: int = 64, layers: int = 6,
                 log_std_init: float = -0.5) -> None:
        # layers = 6 : mesure de `scripts/tune_depth.py`. Moins propage trop
        # peu loin sur les grands diametres, plus degrade (sur-lissage).
        super().__init__()
        self.hidden = hidden
        self.n_layers = layers
        self.node_enc = mlp([N_NODE_FEATURES, hidden, hidden])
        self.link_enc = mlp([N_LINK_FEATURES, hidden, hidden])
        self.convs = nn.ModuleList([GINELayer(hidden) for _ in range(layers)])
        self.actor = mlp([3 * hidden, hidden, 1])
        self.critic = mlp([2 * hidden, hidden, 1])
        self.log_std = nn.Parameter(torch.full((1,), float(log_std_init)))

    # -----------------------------------------------------------------
    def forward(self, g: BatchedGraphs) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Retourne (mu par lien, log_std par lien, valeur par graphe)."""
        h = self.node_enc(g.node_features)
        he = self.link_enc(g.link_features)
        for conv in self.convs:
            h = conv(h, he, g.edge_index)

        src, dst = g.edge_index[0], g.edge_index[1]
        pair = torch.cat([h.index_select(0, src), h.index_select(0, dst), he],
                         dim=-1)
        mu = self.actor(pair).squeeze(-1)                     # (total_links,)

        pooled = torch.cat([segment_mean(h, g.node_batch, g.n_graphs),
                            segment_max(h, g.node_batch, g.n_graphs)], dim=-1)
        value = self.critic(pooled).squeeze(-1)               # (n_graphs,)
        return mu, self.log_std.expand_as(mu), value

    # -----------------------------------------------------------------
    @torch.no_grad()
    def act(self, g: BatchedGraphs, deterministic: bool = False
            ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Echantillonne une action. Retourne (action, log-probabilite, valeur)."""
        mu, log_std, value = self.forward(g)
        if deterministic:
            return mu, torch.zeros(g.n_graphs), value
        action = mu + log_std.exp() * torch.randn_like(mu)
        logp = segment_sum(gauss_logp(action, mu, log_std),
                           g.link_batch, g.n_graphs)
        return action, logp, value

    def evaluate(self, g: BatchedGraphs, action: torch.Tensor
                 ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Pour PPO : log-probabilite jointe, entropie et valeur, par graphe."""
        mu, log_std, value = self.forward(g)
        logp = segment_sum(gauss_logp(action, mu, log_std),
                           g.link_batch, g.n_graphs)
        per_link_entropy = log_std + 0.5 * (LOG_2PI + 1.0)
        entropy = segment_sum(per_link_entropy, g.link_batch, g.n_graphs)
        return logp, entropy, value

    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


class TEMLP(nn.Module):
    """Variante a perceptron multicouche, pour l'ablation graphe / perceptron.

    Elle recoit la concatenation de toutes les caracteristiques et produit
    `n_links` sorties. Ses dimensions d'entree et de sortie dependant de la
    topologie, **elle doit etre reentrainee pour chaque topologie** : c'est
    exactement la limite que l'ablation doit mettre en evidence (resultat
    attendu de la fiche : \"ablation graphe contre perceptron\").
    """

    is_graph_model = False

    def __init__(self, n_nodes: int, n_links: int, hidden: int = 256,
                 log_std_init: float = -0.5) -> None:
        super().__init__()
        self.n_nodes, self.n_links = n_nodes, n_links
        in_dim = n_nodes * N_NODE_FEATURES + n_links * N_LINK_FEATURES
        self.body = mlp([in_dim, hidden, hidden], out_act=nn.ReLU)
        self.actor = nn.Linear(hidden, n_links)
        self.critic = nn.Linear(hidden, 1)
        self.log_std = nn.Parameter(torch.full((1,), float(log_std_init)))

    def _flatten(self, g: BatchedGraphs) -> torch.Tensor:
        """Remet le lot a plat : (n_graphs, n_nodes*4 + n_links*5).

        Le perceptron exige une taille fixe : tous les graphes d'un lot doivent
        avoir la meme topologie. C'est le cas par construction, puisqu'une
        politique a perceptron est entrainee sur une seule topologie.
        """
        n = g.n_graphs
        nf = g.node_features.reshape(n, -1)
        lf = g.link_features.reshape(n, -1)
        return torch.cat([nf, lf], dim=-1)

    def forward(self, g: BatchedGraphs) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z = self.body(self._flatten(g))
        mu = self.actor(z).reshape(-1)                        # (n_graphs*n_links,)
        value = self.critic(z).squeeze(-1)
        return mu, self.log_std.expand_as(mu), value

    @torch.no_grad()
    def act(self, g: BatchedGraphs, deterministic: bool = False):
        mu, log_std, value = self.forward(g)
        if deterministic:
            return mu, torch.zeros(g.n_graphs), value
        action = mu + log_std.exp() * torch.randn_like(mu)
        logp = segment_sum(gauss_logp(action, mu, log_std),
                           g.link_batch, g.n_graphs)
        return action, logp, value

    def evaluate(self, g: BatchedGraphs, action: torch.Tensor):
        mu, log_std, value = self.forward(g)
        logp = segment_sum(gauss_logp(action, mu, log_std),
                           g.link_batch, g.n_graphs)
        per_link_entropy = log_std + 0.5 * (LOG_2PI + 1.0)
        entropy = segment_sum(per_link_entropy, g.link_batch, g.n_graphs)
        return logp, entropy, value

    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())
