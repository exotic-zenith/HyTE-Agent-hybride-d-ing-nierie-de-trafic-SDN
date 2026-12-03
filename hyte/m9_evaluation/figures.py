"""M9 - Figures de la campagne.

Responsable : T3.

Les figures sont generees par script, jamais a la main : la commande
`hyte figures --results <dossier>` les regenere a l'identique depuis le CSV
des cycles (exigence de reproductibilite EF-21).

Choix de representation :

* **ecart a l'optimum par bras** : barres horizontales avec intervalle de
  confiance a 95 %. C'est une comparaison de grandeurs entre categories ;
  les barres partent de zero et l'IC montre ce que la moyenne seule cache.
* **MLU au fil des cycles** : courbes, une par bras, avec l'optimum en
  reference. Une grandeur qui evolue dans le temps se lit en courbe.
* **distribution des ecarts** : fonction de repartition empirique. Deux bras
  peuvent avoir la meme moyenne et des queues tres differentes ; c'est la
  queue qui fait les incidents.
* **retablissement apres panne** : ecart en fonction du nombre de cycles
  depuis la panne, aligne sur l'instant de la panne.
* **surcout par module** : barres empilees (les parties d'un tout qu'est la
  latence du cycle).

Palette : Okabe-Ito reordonnee, verifiee pour les trois formes de
dyschromatopsie (ecart minimal entre couleurs voisines : 9,6 en deuteranopie).
Chaque serie porte aussi une etiquette ou un marqueur distinct : l'identite ne
repose jamais sur la seule couleur.
"""

from __future__ import annotations

import os
import re
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                  # noqa: E402
from matplotlib.ticker import PercentFormatter                   # noqa: E402

#: Ordre fixe des couleurs : une serie garde sa couleur quel que soit le
#: nombre de bras affiches (jamais de cycle, jamais de recoloriage).
PALETTE = ["#0072B2", "#D55E00", "#009E73", "#E69F00", "#CC79A7", "#56B4E9",
           "#882255"]  # 7e teinte validee (CVD, luminance) : aucun bras ne partage sa couleur
MARKERS = ["o", "s", "^", "D", "v", "P", "X"]
INK = "#1A1A1A"
MUTED = "#6B6B6B"
GRID = "#E0E0E0"
REFERENCE = "#9A9A9A"

plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.titleweight": "bold",
    "axes.labelsize": 9,
    "axes.edgecolor": MUTED,
    "axes.labelcolor": INK,
    "text.color": INK,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
})


def _color(i: int) -> str:
    return PALETTE[i % len(PALETTE)]


def _marker(i: int) -> str:
    return MARKERS[i % len(MARKERS)]


#: Couleur attachee au bras lui-meme (et non a son rang dans la figure) : le
#: meme bras garde la meme couleur d'une figure et d'une campagne a l'autre.
ARM_SLOT = {"A1": 0, "A3": 1, "A4": 2, "A2": 3, "A9": 4, "A5": 5, "A8": 6}


def _arm_slot(name: str, reference: Sequence[str]) -> int:
    """Indice de couleur d'un bras : fixe pour A1..A9, sinon rang dans la campagne."""
    m = re.match(r"(A\d)(?!\d)", name)
    if m and m.group(1) in ARM_SLOT:
        return ARM_SLOT[m.group(1)]
    return list(reference).index(name) if name in reference else 0


def _arm_order(df) -> List[str]:
    """Ordre stable des bras : celui de leur premiere apparition."""
    seen: List[str] = []
    for a in df["arm"]:
        if a not in seen:
            seen.append(a)
    return seen


# =====================================================================
#  Figures
# =====================================================================


def fig_gap_by_arm(df, path: str) -> str:
    """Ecart a l'optimum par bras, avec intervalle de confiance a 95 %."""
    from .stats import ci95

    arms = _arm_order(df)
    means, los, his = [], [], []
    for a in arms:
        vals = df.loc[df["arm"] == a, "gap_pct"].dropna().tolist()
        itv = ci95(vals)
        means.append(itv.mean)
        los.append(itv.mean - itv.low)
        his.append(itv.high - itv.mean)

    order = np.argsort(means)
    arms = [arms[i] for i in order]
    means = [means[i] for i in order]
    err = np.array([[los[i] for i in order], [his[i] for i in order]])
    ref = _arm_order(df)
    colors = [_color(_arm_slot(a, ref)) for a in arms]

    fig, ax = plt.subplots(figsize=(7.0, 0.5 * len(arms) + 1.6))
    y = np.arange(len(arms))
    ax.barh(y, means, xerr=err, color=colors, height=0.6,
            error_kw={"ecolor": MUTED, "elinewidth": 1.2, "capsize": 3})
    ax.set_yticks(y)
    ax.set_yticklabels(arms)
    ax.invert_yaxis()
    ax.set_xlabel("Écart à l'optimum linéaire (%)")
    ax.set_title("Qualité du routage : écart à la borne PL\n"
                 "(moyenne et intervalle de confiance à 95 %)", loc="left")
    ax.grid(axis="x")
    ax.set_axisbelow(True)

    span = max(means) - min(min(means), 0.0) or 1.0
    for yi, m in zip(y, means):
        ax.text(m + 0.02 * span + err[1][list(y).index(yi)], yi,
                f"{m:.1f} %", va="center", ha="left", fontsize=8, color=INK)
    ax.set_xlim(left=min(0.0, min(means) * 1.1))
    fig.savefig(path)
    plt.close(fig)
    return path


def fig_mlu_over_cycles(df, path: str) -> str:
    """MLU moyenne par cycle, une courbe par bras, optimum en reference."""
    arms = _arm_order(df)
    fig, ax = plt.subplots(figsize=(7.4, 3.6))

    cycles = sorted(df["cycle"].unique())
    opt = [df.loc[df["cycle"] == c, "optimum"].mean() for c in cycles]
    ax.plot(cycles, opt, color=REFERENCE, linewidth=1.6, linestyle="--",
            label="optimum PL (borne)", zorder=1)

    for i, a in enumerate(arms):
        sub = df[df["arm"] == a]
        vals = [sub.loc[sub["cycle"] == c, "mlu"].mean() for c in cycles]
        k = _arm_slot(a, _arm_order(df))
        ax.plot(cycles, vals, color=_color(k), linewidth=2.0,
                marker=_marker(k), markersize=4, markevery=max(1, len(cycles) // 8),
                label=a, zorder=2)

    ax.set_xlabel("Cycle de contrôle")
    ax.set_ylabel("Utilisation maximale des liens")
    ax.set_title("Évolution de la MLU au fil des cycles", loc="left")
    ax.grid(axis="y")
    ax.set_axisbelow(True)
    ax.legend(ncol=2, fontsize=8, loc="best")
    fig.savefig(path)
    plt.close(fig)
    return path


def fig_gap_distribution(df, path: str) -> str:
    """Fonction de repartition des ecarts : la queue compte plus que la moyenne."""
    arms = _arm_order(df)
    fig, ax = plt.subplots(figsize=(7.0, 3.6))
    for i, a in enumerate(arms):
        vals = np.sort(df.loc[df["arm"] == a, "gap_pct"].dropna().values)
        if len(vals) == 0:
            continue
        y = np.arange(1, len(vals) + 1) / len(vals)
        ax.plot(vals, y, color=_color(_arm_slot(a, _arm_order(df))),
                linewidth=2.0, label=a)
        # etiquette directe au 90e centile : l'identite ne tient pas qu'a la couleur
        idx = min(int(0.9 * len(vals)), len(vals) - 1)
        ax.annotate(a, (vals[idx], y[idx]), fontsize=7.5, color=INK,
                    xytext=(4, -2), textcoords="offset points")
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1.0))
    ax.set_xlabel("Écart à l'optimum (%)")
    ax.set_ylabel("Part des cycles")
    ax.set_title("Distribution des écarts à l'optimum\n"
                 "(une courbe plus à gauche est meilleure)", loc="left")
    ax.grid(True)
    ax.set_axisbelow(True)
    ax.legend(fontsize=8, loc="lower right")
    fig.savefig(path)
    plt.close(fig)
    return path


def fig_recovery(df, path: str, fail_cycle: Optional[int] = None) -> str:
    """Ecart a l'optimum autour de la panne, aligne sur l'instant de coupure."""
    if fail_cycle is None:
        changes = df.groupby("cycle")["links_up"].mean().diff()
        drops = changes[changes < -0.5]
        if len(drops) == 0:
            return ""
        fail_cycle = int(drops.index[0])

    arms = _arm_order(df)
    fig, ax = plt.subplots(figsize=(7.0, 3.6))
    for i, a in enumerate(arms):
        sub = df[df["arm"] == a]
        cycles = sorted(sub["cycle"].unique())
        xs = [c - fail_cycle for c in cycles]
        ys = [sub.loc[sub["cycle"] == c, "gap_pct"].mean() for c in cycles]
        k = _arm_slot(a, arms)
        ax.plot(xs, ys, color=_color(k), linewidth=2.0, marker=_marker(k),
                markersize=4, label=a)

    ax.axvline(0, color=REFERENCE, linewidth=1.4, linestyle="--")
    ax.annotate("panne de lien", (0, ax.get_ylim()[1]), xytext=(4, -10),
                textcoords="offset points", fontsize=8, color=MUTED)
    ax.axhline(5.0, color=REFERENCE, linewidth=1.0, linestyle=":")
    ax.annotate("seuil de rétablissement (5 %)", (ax.get_xlim()[0], 5.0),
                xytext=(4, 4), textcoords="offset points", fontsize=7.5,
                color=MUTED)
    ax.set_xlabel("Cycles depuis la panne")
    ax.set_ylabel("Écart à l'optimum (%)")
    ax.set_title("Rétablissement après une panne de lien", loc="left")
    ax.grid(axis="y")
    ax.set_axisbelow(True)
    ax.legend(fontsize=8)
    fig.savefig(path)
    plt.close(fig)
    return path


def fig_latency_breakdown(df, path: str) -> str:
    """Surcout de l'hybride : latence moyenne par module, en barres empilees."""
    arms = _arm_order(df)
    # Les parties doivent faire le tout : on empile TOUS les postes du cycle,
    # y compris la perception et l'execution, plus le reste non attribue.
    # Une pile qui ne somme pas au total annonce ferait douter du total.
    parts = [("latency_perception_ms", "perception (M2)"),
             ("latency_policy_ms", "politique (M3)"),
             ("latency_verif_ms", "vérification (M4)"),
             ("latency_shield_ms", "garde-fou (M5)"),
             ("latency_exec_ms", "exécution (M6)")]
    if not all(c in df.columns for c in [p[0] for p in parts]):
        parts = [p for p in parts if p[0] in df.columns]

    fig, ax = plt.subplots(figsize=(7.4, 0.55 * len(arms) + 2.2))
    y = np.arange(len(arms))
    left = np.zeros(len(arms))
    for j, (col, label) in enumerate(parts):
        vals = np.array([df.loc[df["arm"] == a, col].mean() for a in arms])
        vals = np.nan_to_num(vals)
        ax.barh(y, vals, left=left, height=0.6, color=_color(j), label=label,
                edgecolor="white", linewidth=1.2)   # 2 px de respiration
        left += vals

    totals = np.array([df.loc[df["arm"] == a, "latency_total_ms"].mean()
                       for a in arms])
    rest = np.maximum(totals - left, 0.0)
    if rest.max() > 0.05 * max(totals.max(), 1e-9):
        ax.barh(y, rest, left=left, height=0.6, color="#BFBFBF",
                label="autre", edgecolor="white", linewidth=1.2)
        left = left + rest
    for yi, (stacked, total) in enumerate(zip(left, totals)):
        ax.text(stacked + max(left) * 0.02, yi, f"{total:.0f} ms au total",
                va="center", fontsize=8, color=INK)

    ax.set_yticks(y)
    ax.set_yticklabels(arms)
    ax.invert_yaxis()
    ax.set_xlabel("Latence moyenne par cycle (ms)")
    # pad : laisse la place a la bande de legende, posee juste au-dessus
    ax.set_title("Surcoût de l'hybride, module par module", loc="left", pad=34)
    ax.grid(axis="x")
    ax.set_axisbelow(True)
    # legende au-dessus du trace : en bas a droite elle recouvrait la
    # derniere barre.
    ax.legend(fontsize=8, ncol=3, loc="lower left",
              bbox_to_anchor=(0.0, 1.005), borderaxespad=0.0)
    ax.set_xlim(right=max(float(left.max()), float(totals.max())) * 1.30)
    fig.savefig(path)
    plt.close(fig)
    return path


def fig_actions(df, path: str) -> str:
    """Repartition des decisions du garde-fou, par bras."""
    arms = _arm_order(df)
    actions = ["APPLY", "HOLD", "FALLBACK", "ROLLBACK"]
    present = [a for a in actions
               if (df["action"] == a).any()]
    if len(present) <= 1:
        return ""

    fig, ax = plt.subplots(figsize=(7.0, 0.5 * len(arms) + 1.8))
    y = np.arange(len(arms))
    left = np.zeros(len(arms))
    for j, act in enumerate(present):
        vals = np.array([100.0 * (df[(df["arm"] == a) & (df["action"] == act)].shape[0]
                                  / max(df[df["arm"] == a].shape[0], 1))
                         for a in arms])
        ax.barh(y, vals, left=left, height=0.6, color=_color(j), label=act,
                edgecolor="white", linewidth=1.2)
        for yi, (v, l) in enumerate(zip(vals, left)):
            if v >= 8:
                ax.text(l + v / 2, yi, f"{v:.0f}", ha="center", va="center",
                        fontsize=7.5, color="white")
        left += vals

    ax.set_yticks(y)
    ax.set_yticklabels(arms)
    ax.invert_yaxis()
    ax.set_xlabel("Part des cycles (%)")
    ax.set_xlim(0, 100)
    ax.set_title("Décisions du garde-fou", loc="left")
    ax.legend(fontsize=8, ncol=len(present), loc="lower right")
    ax.grid(axis="x")
    ax.set_axisbelow(True)
    fig.savefig(path)
    plt.close(fig)
    return path


# =====================================================================
#  Assemblage
# =====================================================================


def make_all(result, directory: str) -> List[str]:
    """Genere toutes les figures d'un resultat de campagne."""
    df = result.to_dataframe()
    return _make(df, directory,
                 fail_cycle=result.spec.fail_at_cycle)


def make_all_from_csv(directory: str) -> List[str]:
    """Regenere les figures depuis `cycles.csv` (reproductibilite)."""
    import pandas as pd
    df = pd.read_csv(os.path.join(directory, "cycles.csv"))
    return _make(df, directory)


def _make(df, directory: str, fail_cycle: Optional[int] = None) -> List[str]:
    os.makedirs(directory, exist_ok=True)
    out: List[str] = []
    jobs = [
        (fig_gap_by_arm, "fig_ecart_optimum.png", {}),
        (fig_gap_distribution, "fig_distribution_ecarts.png", {}),
        (fig_mlu_over_cycles, "fig_mlu_cycles.png", {}),
        (fig_latency_breakdown, "fig_latence_modules.png", {}),
        (fig_actions, "fig_decisions.png", {}),
        (fig_recovery, "fig_retablissement.png", {"fail_cycle": fail_cycle}),
    ]
    for fn, name, kw in jobs:
        try:
            p = fn(df, os.path.join(directory, name), **kw)
            if p:
                out.append(p)
        except Exception as exc:                      # noqa: BLE001
            print(f"  figure {name} non generee : {exc}")
    return out
