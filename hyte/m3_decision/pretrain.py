"""M3 - Pre-entrainement differentiable de la politique sur graphe.

Responsable : T6.

La table des risques de la conception prevoyait, si le RL converge mal, un
\"pre-entrainement supervise du GNN par imitation des solutions de PL-P\". Ce
module fait mieux que de l'imitation : il entraine le GNN **directement sur
l'objectif**, par descente de gradient.

C'est possible parce que toute la chaine decision -> MLU est differentiable :

    mu           = GNN(graphe)                        (une sortie par lien)
    w_e          = 1 + (W_max - 1) * sigmoid(mu_e)    poids de lien
    cout_p       = somme_{e dans p} w_e               cout d'un chemin
    x_{k,p}      = softmax_p(-beta * cout_p)          routage softmin
    L_e          = somme_{k,p} d_k x_{k,p} [e dans p] charge du lien
    MLU          = max_e L_e / c_e

Le seul point non differentiable est le `max` final, remplace par un maximum
lisse (log-somme-exponentielle a temperature T) :

    MLU_lisse = T * log( somme_e exp(u_e / T) )

qui tend vers le vrai maximum quand T tend vers 0. On decroit T au cours de
l'entrainement : large au debut (le gradient remonte vers *tous* les liens
charges), serre a la fin (on optimise bien le pire lien).

Avantages par rapport au RL seul :
  * aucun PL dans la boucle : un pas coute une passe avant et arriere ;
  * le gradient est exact, pas estime par echantillonnage ;
  * la politique obtenue sert de point de depart a PPO, qui l'affine ensuite
    sur l'objectif complet (churn compris, et sans lissage).

PPO reste necessaire : le churn et la penalite d'invalidite ne sont pas
differentiables, et c'est l'agent *sequentiel* qui doit les arbitrer.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from ..contracts import EPS, ODPair, Topology, TrafficMatrix, path_links
from .batching import collate, single
from .decoder import BETA, W_MAX
from .features import GraphObservation
from .paths import PathCatalog


@dataclass
class PathTensors:
    """Structure des chemins d'une topologie, sous forme de tenseurs.

    Construite une fois par topologie, puis reutilisee a chaque pas : c'est ce
    qui rend le pre-entrainement rapide.
    """

    #: (n_paths, max_len) indices de liens de chaque chemin, -1 en remplissage
    path_links_idx: torch.Tensor
    #: (n_paths,) masque des positions valides, somme = longueur du chemin
    path_mask: torch.Tensor
    #: (n_paths,) indice du couple OD de chaque chemin
    path_pair: torch.Tensor
    #: (n_pairs,) demande de chaque couple
    pair_demand: torch.Tensor
    #: (n_links,) capacites
    capacity: torch.Tensor
    n_pairs: int
    n_paths: int
    n_links: int


def build_path_tensors(topo: Topology, catalog: PathCatalog,
                       demands: Dict[ODPair, float]) -> Optional[PathTensors]:
    """Assemble la structure des chemins candidats en tenseurs."""
    link_pos = {l.key: i for i, l in enumerate(topo.links)}
    caps = torch.tensor([l.capacity_mbps for l in topo.links],
                        dtype=torch.float32)

    pairs = [k for k, d in demands.items() if d > EPS and catalog.has(*k)]
    if not pairs:
        return None
    pair_pos = {k: i for i, k in enumerate(pairs)}

    rows: List[List[int]] = []
    p_pair: List[int] = []
    for k in pairs:
        for p in catalog.candidates(*k):
            idx = [link_pos[e] for e in path_links(p) if e in link_pos]
            if not idx:
                continue
            rows.append(idx)
            p_pair.append(pair_pos[k])
    if not rows:
        return None

    max_len = max(len(r) for r in rows)
    mat = torch.full((len(rows), max_len), -1, dtype=torch.long)
    mask = torch.zeros((len(rows), max_len), dtype=torch.float32)
    for i, r in enumerate(rows):
        mat[i, :len(r)] = torch.tensor(r, dtype=torch.long)
        mask[i, :len(r)] = 1.0

    return PathTensors(
        path_links_idx=mat.clamp(min=0),
        path_mask=mask,
        path_pair=torch.tensor(p_pair, dtype=torch.long),
        pair_demand=torch.tensor([demands[k] for k in pairs], dtype=torch.float32),
        capacity=caps,
        n_pairs=len(pairs), n_paths=len(rows), n_links=len(topo.links))


# =====================================================================
#  Chaine differentiable
# =====================================================================


def soft_max_util(util: torch.Tensor, temperature: float) -> torch.Tensor:
    """Maximum lisse : T * logsumexp(u / T). Tend vers max(u) quand T -> 0."""
    return temperature * torch.logsumexp(util / temperature, dim=0)


def differentiable_mlu(mu: torch.Tensor, pt: PathTensors,
                       beta: float = BETA, w_max: float = W_MAX,
                       temperature: float = 0.05
                       ) -> Tuple[torch.Tensor, torch.Tensor]:
    """MLU lissee et utilisations, a partir des sorties brutes du GNN.

    Retourne (MLU lisse, utilisations par lien). Tout est differentiable par
    rapport a `mu`.
    """
    w = 1.0 + (w_max - 1.0) * torch.sigmoid(mu)             # (n_links,)

    # cout de chaque chemin = somme des poids de ses liens
    gathered = w[pt.path_links_idx] * pt.path_mask           # (n_paths, max_len)
    cost = gathered.sum(dim=1)                               # (n_paths,)

    # softmax par couple OD : on soustrait le minimum du couple (stabilite)
    neg = -beta * cost
    max_per_pair = torch.full((pt.n_pairs,), -1e30, dtype=neg.dtype)
    max_per_pair = max_per_pair.index_reduce(0, pt.path_pair, neg, "amax",
                                             include_self=True)
    ex = torch.exp(neg - max_per_pair[pt.path_pair])
    denom = torch.zeros(pt.n_pairs, dtype=ex.dtype).index_add(0, pt.path_pair, ex)
    ratio = ex / denom[pt.path_pair].clamp(min=1e-30)        # (n_paths,)

    # charge de chaque lien
    flow = ratio * pt.pair_demand[pt.path_pair]              # (n_paths,)
    contrib = (flow.unsqueeze(1) * pt.path_mask).reshape(-1)
    idx = pt.path_links_idx.reshape(-1)
    load = torch.zeros(pt.n_links, dtype=flow.dtype).index_add(0, idx, contrib)

    util = load / pt.capacity.clamp(min=EPS)
    return soft_max_util(util, temperature), util


# =====================================================================
#  Boucle de pre-entrainement
# =====================================================================


@dataclass
class PretrainConfig:
    epochs: int = 30
    lr: float = 1e-3
    temperature_start: float = 0.20
    temperature_end: float = 0.02
    batch_size: int = 16
    grad_clip: float = 1.0
    #: poids d'une penalite qui decourage les utilisations elevees en general
    mean_util_coef: float = 0.05


@dataclass
class Sample:
    """Un etat d'entrainement : observation graphe + structure des chemins."""

    obs: GraphObservation
    tensors: PathTensors
    optimum: float


def build_samples(env, limit: Optional[int] = None,
                  verbose: bool = False) -> List[Sample]:
    """Parcourt le pool de l'environnement et construit les echantillons.

    On rejoue chaque episode sans agir (poids neutres) : seules comptent la
    topologie et la matrice a chaque pas.
    """
    samples: List[Sample] = []
    for ei in range(len(env.pool)):
        obs = env.reset(episode_index=ei)
        done = False
        while not done:
            dem = env._current_demands()
            pt = build_path_tensors(env.topo, env.catalog, dem)
            if pt is not None:
                opt = env._optimum(dem)
                samples.append(Sample(obs, pt, opt))
            action = np.zeros(env.topo.n_links, dtype=np.float32)
            obs, _r, done, _info = env.step(action)
            if limit and len(samples) >= limit:
                return samples
        if verbose:
            print(f"  episode {ei}: {len(samples)} echantillons cumules")
    return samples


def pretrain(model: nn.Module, samples: Sequence[Sample],
             cfg: PretrainConfig, seed: int = 0,
             on_log=None) -> List[Dict]:
    """Entraine le GNN a minimiser la MLU lissee sur les echantillons."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    history: List[Dict] = []
    n = len(samples)
    idx = np.arange(n)
    t0 = time.perf_counter()

    for epoch in range(cfg.epochs):
        frac = epoch / max(cfg.epochs - 1, 1)
        temp = (cfg.temperature_start
                + frac * (cfg.temperature_end - cfg.temperature_start))
        rng.shuffle(idx)
        tot_loss, tot_gap, nb = 0.0, 0.0, 0

        for start in range(0, n, cfg.batch_size):
            chunk = idx[start:start + cfg.batch_size]
            losses, gaps = [], []
            g = collate([samples[i].obs for i in chunk])
            mu, _log_std, _value = model.forward(g)

            # le lot est bloc-diagonal : on redecoupe mu par graphe
            offset = 0
            for i in chunk:
                s = samples[i]
                nl = s.tensors.n_links
                mlu_soft, util = differentiable_mlu(
                    mu[offset:offset + nl], s.tensors, temperature=temp)
                offset += nl
                # Normalisation par l'optimum, exactement comme la recompense
                # du RL (equation 1.3) : sans elle, une topologie chargee a 0,9
                # pese trois fois plus dans le gradient qu'une topologie a 0,3.
                # Mesure faite sur le banc a 8 topologies : l'effet est neutre
                # (ecart sur topologies non vues 40,2 % contre 41,4 %), mais la
                # grandeur optimisee devient la meme que celle que PPO affine
                # ensuite, ce qui evite que les deux etapes se contredisent.
                scale = (s.optimum if (s.optimum > EPS and np.isfinite(s.optimum))
                         else 1.0)
                loss = (mlu_soft + cfg.mean_util_coef * util.mean()) / scale
                losses.append(loss)
                if s.optimum > EPS and np.isfinite(s.optimum):
                    gaps.append(float(util.max().detach()) / s.optimum - 1.0)

            batch_loss = torch.stack(losses).mean()
            opt.zero_grad()
            batch_loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()

            tot_loss += float(batch_loss.detach())
            tot_gap += float(np.mean(gaps)) if gaps else 0.0
            nb += 1

        rec = {"epoch": epoch + 1, "loss": tot_loss / max(nb, 1),
               "gap": 100.0 * tot_gap / max(nb, 1), "temperature": temp,
               "elapsed_s": time.perf_counter() - t0}
        history.append(rec)
        if on_log:
            on_log(rec)
    return history
