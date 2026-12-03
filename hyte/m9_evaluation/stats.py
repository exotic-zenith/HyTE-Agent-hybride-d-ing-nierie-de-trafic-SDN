"""M9 - Statistiques : intervalles de confiance et tests apparies.

Responsable : T3.

La fiche impose la rigueur statistique : au moins 5 graines, des intervalles
de confiance, et une separation stricte entre reglage et test. Ce module
fournit les trois outils necessaires et rien de plus.

* `ci95`      : intervalle de confiance a 95 % par la loi de Student. Quand la
                distribution est visiblement asymetrique, `ci95_bootstrap`
                donne un intervalle par reechantillonnage.
* `wilcoxon`  : test des rangs signes sur echantillons apparies. On compare
                deux methodes **sur les memes matrices de trafic** : c'est
                beaucoup plus puissant qu'un test non apparie, et c'est le
                bon test ici puisque rien ne garantit la normalite des ecarts.
* `cliffs_delta` : taille d'effet. Un ecart significatif mais minuscule n'a
                aucun interet pratique ; la p-valeur seule ne le dit pas.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

try:                                            # scipy est une dependance ferme
    from scipy import stats as _scipy_stats
except ImportError:                             # pragma: no cover
    _scipy_stats = None


@dataclass
class Interval:
    """Une moyenne et son intervalle de confiance."""

    mean: float
    low: float
    high: float
    n: int
    std: float = 0.0

    def __str__(self) -> str:
        return f"{self.mean:.4g} [{self.low:.4g}, {self.high:.4g}] (n={self.n})"

    def halfwidth(self) -> float:
        return (self.high - self.low) / 2.0

    def as_dict(self) -> Dict[str, float]:
        return {"mean": self.mean, "ci_low": self.low, "ci_high": self.high,
                "n": self.n, "std": self.std}


def ci95(values: Sequence[float], confidence: float = 0.95) -> Interval:
    """Intervalle de confiance de la moyenne (loi de Student)."""
    x = np.asarray([v for v in values if v is not None and np.isfinite(v)],
                   dtype=float)
    n = len(x)
    if n == 0:
        return Interval(float("nan"), float("nan"), float("nan"), 0)
    mean = float(x.mean())
    if n == 1:
        return Interval(mean, mean, mean, 1, 0.0)
    std = float(x.std(ddof=1))
    se = std / math.sqrt(n)
    if _scipy_stats is not None:
        t = float(_scipy_stats.t.ppf(0.5 + confidence / 2.0, df=n - 1))
    else:                                        # pragma: no cover
        t = 1.96
    return Interval(mean, mean - t * se, mean + t * se, n, std)


def ci95_bootstrap(values: Sequence[float], n_resamples: int = 10_000,
                   seed: int = 0, confidence: float = 0.95) -> Interval:
    """Intervalle par reechantillonnage : pour les distributions asymetriques."""
    x = np.asarray([v for v in values if v is not None and np.isfinite(v)],
                   dtype=float)
    if len(x) == 0:
        return Interval(float("nan"), float("nan"), float("nan"), 0)
    if len(x) == 1:
        return Interval(float(x[0]), float(x[0]), float(x[0]), 1, 0.0)
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(n_resamples, len(x)), replace=True).mean(axis=1)
    lo, hi = np.percentile(means, [(1 - confidence) / 2 * 100,
                                   (1 + confidence) / 2 * 100])
    return Interval(float(x.mean()), float(lo), float(hi), len(x),
                    float(x.std(ddof=1)))


@dataclass
class ComparisonResult:
    """Comparaison appariee de deux methodes."""

    name_a: str
    name_b: str
    mean_a: float
    mean_b: float
    diff: Interval
    p_value: float
    effect_size: float
    n_pairs: int

    @property
    def significant(self) -> bool:
        return self.p_value < 0.05

    def verdict(self) -> str:
        p = ("p < 0.0001" if self.p_value < 1e-4
             else f"p = {self.p_value:.4f}")
        if not self.significant:
            return (f"{self.name_a} ({self.mean_a:.2f}) et {self.name_b} "
                    f"({self.mean_b:.2f}) : pas de difference significative "
                    f"({p})")
        if self.mean_a < self.mean_b:
            better, worse = (self.name_a, self.mean_a), (self.name_b, self.mean_b)
        else:
            better, worse = (self.name_b, self.mean_b), (self.name_a, self.mean_a)
        mag = abs(self.effect_size)
        size = ("negligeable" if mag < 0.147 else "faible" if mag < 0.33
                else "moyenne" if mag < 0.474 else "grande")
        return (f"{better[0]} ({better[1]:.2f}) meilleur que {worse[0]} "
                f"({worse[1]:.2f}) : {p}, taille d'effet {size}")


def wilcoxon(a: Sequence[float], b: Sequence[float],
             name_a: str = "A", name_b: str = "B") -> ComparisonResult:
    """Test des rangs signes sur echantillons apparies (a[i] et b[i] : meme scenario)."""
    xa = np.asarray(a, dtype=float)
    xb = np.asarray(b, dtype=float)
    if len(xa) != len(xb):
        raise ValueError("les echantillons apparies doivent avoir la meme taille")
    mask = np.isfinite(xa) & np.isfinite(xb)
    xa, xb = xa[mask], xb[mask]
    diff = xa - xb

    if len(xa) < 3 or np.allclose(diff, 0):
        p = 1.0
    elif _scipy_stats is not None:
        try:
            p = float(_scipy_stats.wilcoxon(xa, xb, zero_method="zsplit").pvalue)
        except ValueError:                        # pragma: no cover
            p = 1.0
    else:                                         # pragma: no cover
        p = 1.0

    return ComparisonResult(
        name_a=name_a, name_b=name_b,
        mean_a=float(xa.mean()) if len(xa) else float("nan"),
        mean_b=float(xb.mean()) if len(xb) else float("nan"),
        diff=ci95(diff.tolist()), p_value=p,
        effect_size=cliffs_delta(xa, xb), n_pairs=len(xa))


def cliffs_delta(a: Sequence[float], b: Sequence[float]) -> float:
    """Delta de Cliff : taille d'effet non parametrique, dans [-1, 1]."""
    xa = np.asarray(a, dtype=float)
    xb = np.asarray(b, dtype=float)
    if len(xa) == 0 or len(xb) == 0:
        return 0.0
    gt = int((xa[:, None] > xb[None, :]).sum())
    lt = int((xa[:, None] < xb[None, :]).sum())
    return (gt - lt) / (len(xa) * len(xb))


def win_rate(a: Sequence[float], b: Sequence[float],
             tol: float = 1e-9) -> float:
    """Part des scenarios ou a <= b (plus petit est meilleur pour la MLU).

    C'est le critere d'acceptation d'ENF-03 : l'hybride doit etre au moins
    aussi bon qu'ECMP sur 95 % des matrices.
    """
    xa = np.asarray(a, dtype=float)
    xb = np.asarray(b, dtype=float)
    mask = np.isfinite(xa) & np.isfinite(xb)
    if not mask.any():
        return float("nan")
    return float((xa[mask] <= xb[mask] + tol).mean())


def summarize(groups: Dict[str, Sequence[float]],
              bootstrap: bool = False) -> Dict[str, Interval]:
    """Moyenne et IC a 95 % pour chaque groupe."""
    f = ci95_bootstrap if bootstrap else ci95
    return {k: f(v) for k, v in groups.items()}
