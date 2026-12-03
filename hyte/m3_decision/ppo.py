"""M3 - PPO : apprentissage par renforcement de la politique.

Responsable : T6.

Implementation directe de PPO (Schulman et al., 2017) avec avantages GAE,
travaillant sur des **lots de graphes** (`batching.collate`).

Pourquoi ne pas utiliser Stable-Baselines3, comme l'annoncait la conception ?
Parce que SB3 exige des observations de taille fixe : il aurait fallu remplir
chaque graphe jusqu'a 128 noeuds et 512 liens et masquer le reste. Le
remplissage aurait coute en calcul, complique le code, et masque l'interet de
la representation par graphe. PPO tient ici en 150 lignes et traite
directement des graphes de taille variable. L'ecart est documente dans le
README (section \"Ecarts par rapport a la conception\").
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn

from .batching import collate, concat_actions, single
from .env import TEEnv
from .features import GraphObservation


@dataclass
class PPOConfig:
    """Hyperparametres (valeurs initiales de la conception, tableau 3.3)."""

    steps_per_update: int = 2048
    batch_size: int = 256
    epochs: int = 10
    lr: float = 3e-4
    gamma: float = 0.9
    gae_lambda: float = 0.95
    clip: float = 0.2
    value_coef: float = 0.5
    entropy_coef: float = 0.0
    max_grad_norm: float = 0.5
    total_steps: int = 100_000
    lr_decay: bool = True
    target_kl: Optional[float] = 0.05


@dataclass
class Transition:
    obs: GraphObservation
    action: np.ndarray
    logp: float
    value: float
    reward: float
    done: bool


class PPOTrainer:
    """Boucle d'entrainement PPO sur `TEEnv`."""

    def __init__(self, model: nn.Module, env: TEEnv, cfg: PPOConfig,
                 seed: int = 0,
                 on_log: Optional[Callable[[Dict], None]] = None) -> None:
        self.model = model
        self.env = env
        self.cfg = cfg
        self.on_log = on_log
        torch.manual_seed(seed)
        np.random.seed(seed)
        self.rng = np.random.default_rng(seed)
        self.opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
        self.history: List[Dict] = []
        self._steps_done = 0

    # -----------------------------------------------------------------
    def collect(self, obs: GraphObservation, n_steps: int):
        """Collecte `n_steps` transitions et les statistiques d'episode."""
        buf: List[Transition] = []
        ep = {"reward": [], "gap": [], "churn": [], "mlu": [], "invalid": []}
        ep_reward = 0.0

        for _ in range(n_steps):
            g = single(obs)
            action, logp, value = self.model.act(g)
            a = action.detach().numpy()
            next_obs, reward, done, info = self.env.step(a)

            buf.append(Transition(obs, a, float(logp[0]), float(value[0]),
                                  float(reward), done))
            ep_reward += reward
            ep["gap"].append(info["gap"])
            ep["churn"].append(info["churn"])
            ep["mlu"].append(info["mlu"])
            ep["invalid"].append(info["invalid"])

            if done:
                ep["reward"].append(ep_reward)
                ep_reward = 0.0
                obs = self.env.reset()
            else:
                obs = next_obs
        return buf, obs, ep

    # -----------------------------------------------------------------
    def compute_gae(self, buf: List[Transition], last_value: float):
        """Avantages generalises (GAE-lambda) et retours."""
        n = len(buf)
        adv = np.zeros(n, dtype=np.float32)
        gae = 0.0
        for i in reversed(range(n)):
            next_v = last_value if i == n - 1 else buf[i + 1].value
            nonterminal = 0.0 if buf[i].done else 1.0
            delta = buf[i].reward + self.cfg.gamma * next_v * nonterminal - buf[i].value
            gae = delta + self.cfg.gamma * self.cfg.gae_lambda * nonterminal * gae
            adv[i] = gae
        returns = adv + np.array([t.value for t in buf], dtype=np.float32)
        return adv, returns

    # -----------------------------------------------------------------
    def update(self, buf: List[Transition], adv: np.ndarray,
               returns: np.ndarray) -> Dict[str, float]:
        """Mise a jour PPO : plusieurs epoques sur le lot collecte."""
        adv_t = torch.from_numpy(adv)
        adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)
        ret_t = torch.from_numpy(returns)
        old_logp = torch.tensor([t.logp for t in buf], dtype=torch.float32)

        n = len(buf)
        idx = np.arange(n)
        acc = {"policy": 0.0, "value": 0.0, "entropy": 0.0, "kl": 0.0}
        n_batches = 0
        stop = False

        for _ in range(self.cfg.epochs):
            if stop:
                break
            self.rng.shuffle(idx)
            for start in range(0, n, self.cfg.batch_size):
                chunk = idx[start:start + self.cfg.batch_size]
                if len(chunk) < 2:
                    continue
                g = collate([buf[i].obs for i in chunk])
                actions = concat_actions([buf[i].action for i in chunk])
                logp, entropy, value = self.model.evaluate(g, actions)
                # nombre de liens par graphe : sert a ramener la divergence KL
                # et l'entropie a une valeur *par dimension d'action*. Sans
                # cela, la KL jointe croit avec la taille du reseau et l'arret
                # anticipe se declenche des la premiere mise a jour.
                n_links = torch.bincount(g.link_batch,
                                         minlength=g.n_graphs).clamp(min=1)

                b_old = old_logp[chunk]
                b_adv = adv_t[chunk]
                b_ret = ret_t[chunk]

                ratio = torch.exp(logp - b_old)
                s1 = ratio * b_adv
                s2 = torch.clamp(ratio, 1 - self.cfg.clip, 1 + self.cfg.clip) * b_adv
                policy_loss = -torch.min(s1, s2).mean()
                value_loss = ((value - b_ret) ** 2).mean()
                entropy_loss = (entropy / n_links).mean()
                loss = (policy_loss + self.cfg.value_coef * value_loss
                        - self.cfg.entropy_coef * entropy_loss)

                self.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(),
                                         self.cfg.max_grad_norm)
                self.opt.step()

                with torch.no_grad():
                    kl = ((b_old - logp) / n_links).mean().item()
                acc["policy"] += policy_loss.detach().item()
                acc["value"] += value_loss.detach().item()
                acc["entropy"] += entropy_loss.detach().item()
                acc["kl"] += kl
                n_batches += 1

                # arret anticipe si la politique s'eloigne trop
                if self.cfg.target_kl is not None and abs(kl) > 1.5 * self.cfg.target_kl:
                    stop = True
                    break

        if n_batches:
            for k in acc:
                acc[k] /= n_batches
        acc["n_batches"] = n_batches
        return acc

    # -----------------------------------------------------------------
    def train(self, total_steps: Optional[int] = None) -> List[Dict]:
        """Boucle complete. Retourne l'historique des mises a jour."""
        total = total_steps if total_steps is not None else self.cfg.total_steps
        obs = self.env.reset()
        t_start = time.perf_counter()

        while self._steps_done < total:
            n = min(self.cfg.steps_per_update, total - self._steps_done)
            buf, obs, ep = self.collect(obs, n)
            self._steps_done += n

            with torch.no_grad():
                _, _, last_v = self.model.forward(single(obs))
            adv, returns = self.compute_gae(buf, float(last_v[0]))

            if self.cfg.lr_decay:
                frac = 1.0 - self._steps_done / max(total, 1)
                for pg in self.opt.param_groups:
                    pg["lr"] = self.cfg.lr * max(frac, 0.05)

            losses = self.update(buf, adv, returns)
            rec = {
                "steps": self._steps_done,
                "mean_gap": _nanmean(ep["gap"]),
                "mean_churn": _nanmean(ep["churn"]),
                "mean_mlu": _nanmean(ep["mlu"]),
                "mean_ep_reward": _nanmean(ep["reward"]),
                "invalid_rate": _nanmean(ep["invalid"]),
                "elapsed_s": time.perf_counter() - t_start,
                **losses,
            }
            self.history.append(rec)
            if self.on_log:
                self.on_log(rec)
        return self.history


def _nanmean(xs) -> float:
    return float(np.mean(xs)) if len(xs) else float("nan")


@torch.no_grad()
def evaluate_policy(model: nn.Module, env: TEEnv, episodes: int = 5,
                    deterministic: bool = True,
                    episode_indices: Optional[List[int]] = None) -> Dict[str, float]:
    """Evalue une politique : ecart moyen a l'optimum, churn, MLU.

    `episode_indices` fixe les episodes parcourus : c'est ce qui rend
    l'evaluation comparable d'un point de controle a l'autre.
    """
    gaps, churns, mlus = [], [], []
    for i in range(episodes):
        ei = episode_indices[i % len(episode_indices)] if episode_indices else None
        obs = env.reset(episode_index=ei)
        done = False
        while not done:
            action, _, _ = model.act(single(obs), deterministic=deterministic)
            obs, _r, done, info = env.step(action.numpy())
            gaps.append(info["gap"])
            churns.append(info["churn"])
            mlus.append(info["mlu"])
    return {"gap": float(np.mean(gaps)), "churn": float(np.mean(churns)),
            "mlu": float(np.mean(mlus)), "n": len(gaps)}
