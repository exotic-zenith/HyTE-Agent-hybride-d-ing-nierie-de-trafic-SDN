"""Experience : profondeur du GNN et diametre du graphe.

Hypothese : une couche de passage de messages propage l'information d'un saut.
Avec L couches, un lien ne \"voit\" que son voisinage a L sauts. Si le diametre
du reseau depasse L, la politique ne peut pas arbitrer entre deux chemins qui
ne se separent qu'au-dela de cet horizon.

On mesure donc l'ecart a l'optimum en fonction de L, sur des topologies de
diametres differents.
"""
from __future__ import annotations

import sys
import time

sys.path.insert(0, ".")

import networkx as nx                                        # noqa: E402

from hyte.m1_testbed.topology import builtin, to_networkx     # noqa: E402
from hyte.m3_decision.env import EnvConfig, TEEnv             # noqa: E402
from hyte.m3_decision.gnn import TEGNN                        # noqa: E402
from hyte.m3_decision.ppo import evaluate_policy              # noqa: E402
from hyte.m3_decision.pretrain import (PretrainConfig,        # noqa: E402
                                       build_samples, pretrain)

TRAIN = ["abilene", "synth-ring12", "synth-grid4x4", "synth-wax14-s11",
         "synth-wax18-s12", "synth-wax24-s13", "synth-ring16-c5",
         "synth-grid3x6"]
TEST = ["synth-wax20", "synth-wax30", "synth-grid5x5"]


def diameter(name: str) -> int:
    g = to_networkx(builtin(name)).to_undirected()
    return nx.diameter(g)


def main() -> None:
    print("diametres :", {n: diameter(n) for n in TRAIN + TEST}, flush=True)
    cfg = EnvConfig(episode_length=10, series_per_topology=8, fail_prob=0.0)
    env = TEEnv([builtin(n) for n in TRAIN], cfg, seed=0)
    env.precompute_optima()
    samples = build_samples(env)
    print(f"{len(samples)} echantillons", flush=True)

    for layers in (4, 6, 8, 10):
        model = TEGNN(hidden=64, layers=layers)
        t0 = time.perf_counter()
        pretrain(model, samples, PretrainConfig(epochs=60, batch_size=16), seed=0)
        dt = time.perf_counter() - t0

        def mean_gap(names):
            gaps = []
            for n in names:
                e = TEEnv([builtin(n)], cfg, seed=7)
                e.precompute_optima()
                gaps.append(evaluate_policy(
                    model, e, len(e.pool),
                    episode_indices=list(range(len(e.pool))))["gap"])
            return sum(gaps) / len(gaps), gaps

        seen, _ = mean_gap(TRAIN)
        unseen, per = mean_gap(TEST)
        detail = " ".join(f"{n.replace('synth-', '')}={g:.0f}%"
                          for n, g in zip(TEST, per))
        print(f"L={layers:2d} | vues {seen:5.1f}% | non vues {unseen:5.1f}% "
              f"| {detail} | {dt:.0f}s", flush=True)


if __name__ == "__main__":
    main()
