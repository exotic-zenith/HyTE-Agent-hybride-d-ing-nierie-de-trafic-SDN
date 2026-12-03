"""Experience de reglage : capacite du modele et taille du jeu d'entrainement.

Lance hors de la boucle de developpement pour choisir les valeurs par defaut
de `configs/train_gnn.yaml`. Ce n'est pas un test : c'est une mesure.
"""
from __future__ import annotations

import sys
import time

sys.path.insert(0, ".")

from hyte.m1_testbed.topology import builtin          # noqa: E402
from hyte.m3_decision.env import EnvConfig, TEEnv     # noqa: E402
from hyte.m3_decision.gnn import TEGNN                # noqa: E402
from hyte.m3_decision.ppo import evaluate_policy      # noqa: E402
from hyte.m3_decision.pretrain import (PretrainConfig, build_samples,  # noqa: E402
                                       pretrain)

TRAIN = ["abilene", "synth-ring12", "synth-grid4x4", "synth-wax14-s11",
         "synth-wax18-s12", "synth-wax24-s13", "synth-ring16-c5",
         "synth-grid3x6"]
TEST = ["synth-wax20", "synth-wax30", "synth-grid5x5"]


def run(hidden: int, layers: int, series: int, epochs: int) -> None:
    cfg = EnvConfig(episode_length=10, series_per_topology=series, fail_prob=0.0)
    env_tr = TEEnv([builtin(n) for n in TRAIN], cfg, seed=0)
    env_tr.precompute_optima()
    samples = build_samples(env_tr)

    model = TEGNN(hidden=hidden, layers=layers)
    t0 = time.perf_counter()
    hist = pretrain(model, samples, PretrainConfig(epochs=epochs, batch_size=16),
                    seed=0)
    dt = time.perf_counter() - t0

    seen, unseen = [], []
    for name in TRAIN:
        e = TEEnv([builtin(name)], cfg, seed=7)
        e.precompute_optima()
        seen.append(evaluate_policy(model, e, len(e.pool),
                                    episode_indices=list(range(len(e.pool))))["gap"])
    for name in TEST:
        e = TEEnv([builtin(name)], cfg, seed=7)
        e.precompute_optima()
        unseen.append(evaluate_policy(model, e, len(e.pool),
                                      episode_indices=list(range(len(e.pool))))["gap"])

    print(f"h={hidden:3d} L={layers} series={series:2d} epochs={epochs:3d} "
          f"| n={len(samples):4d} | perte finale {hist[-1]['loss']:.4f} "
          f"| vues {sum(seen)/len(seen):5.1f}% | non vues {sum(unseen)/len(unseen):5.1f}% "
          f"| {dt:.0f}s", flush=True)


if __name__ == "__main__":
    print("topologies d'entrainement :", len(TRAIN), "| de test :", len(TEST), flush=True)
    for hidden, layers, series, epochs in [
        (64, 4, 3, 40),
        (64, 4, 8, 80),
        (96, 5, 8, 80),
        (96, 5, 16, 120),
        (128, 6, 16, 120),
    ]:
        run(hidden, layers, series, epochs)
