"""M2 - Perception : estimation de la matrice de trafic.

Responsable : T8.

Le contrôleur ne mesure que des **charges de liens** : |E| nombres pour
|V|.(|V|-1) inconnues. Le probleme est donc tres sous-determine et demande un
a priori. On suit l'algorithme 1 de la conception :

    1. a priori gravitaire a partir des totaux entrants et sortants ;
    2. moindres carres sous contrainte de positivite, regularises vers cet
       a priori (tomogravite, Zhang et al. 2003) ;
    3. correction apprise : une regression ridge *partagee par tous les
       couples*, donc independante de la topologie ;
    4. lissage temporel exponentiel ;
    5. indice de confiance kappa = 1 - ||y - A x|| / ||y||.

C'est l'\"apprentissage leger\" demande par la fiche : quelques dizaines de
coefficients, pas un reseau profond. Si le residu reste eleve (kappa faible),
le garde-fou refuse d'agir sur une estimation peu fiable (regle R3).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import lsq_linear

from ..contracts import (EPS, LinkStatsSnapshot, ODPair, RoutingConfig,
                         TMEstimate, Topology, path_links)

DEFAULT_LAMBDA_G = 0.1
DEFAULT_ALPHA = 0.5
KAPPA_MIN = 0.8


# =====================================================================
#  Matrice de routage
# =====================================================================


def routing_matrix(topo: Topology, config: Optional[RoutingConfig],
                   pairs: Sequence[ODPair]) -> np.ndarray:
    """Matrice A : A[e, k] = part du couple k qui passe par le lien e.

    Elle est connue exactement, puisque c'est HyTE lui-meme qui a installe les
    proportions. A defaut de configuration (premier cycle), on suppose le plus
    court chemin.
    """
    links = [l.key for l in topo.links]
    link_pos = {e: i for i, e in enumerate(links)}
    A = np.zeros((len(links), len(pairs)), dtype=float)

    if config is not None:
        smap = {s.key: s for s in config.splits}
        for k, key in enumerate(pairs):
            s = smap.get(key)
            if s is None:
                continue
            for p in s.paths:
                for e in path_links(p.nodes):
                    i = link_pos.get(e)
                    if i is not None:
                        A[i, k] += p.ratio
    else:
        import networkx as nx
        from ..m1_testbed.topology import to_networkx
        g = to_networkx(topo)
        for k, (s, t) in enumerate(pairs):
            try:
                path = nx.shortest_path(g, s, t, weight="weight")
            except (nx.NetworkXNoPath, nx.NodeNotFound):
                continue
            for e in path_links(path):
                i = link_pos.get(e)
                if i is not None:
                    A[i, k] += 1.0
    return A


def gravity_prior(topo: Topology, pairs: Sequence[ODPair],
                  sent: Dict[str, float],
                  received: Dict[str, float]) -> np.ndarray:
    """A priori gravitaire.

        x_st = sent(s) * received(t) / somme_{u != s} received(u)

    Le trafic de s vers t est proportionnel a ce que s **emet** et a ce que t
    **recoit**, normalise pour que la somme des demandes issues de s vaille
    exactement sent(s). Inverser les deux termes donne une matrice
    transposee : c'est une erreur facile et couteuse (elle double l'erreur
    d'estimation), d'ou les noms explicites.
    """
    x = np.zeros(len(pairs), dtype=float)
    for i, (s, t) in enumerate(pairs):
        denom = sum(v for n, v in received.items() if n != s)
        if denom > EPS:
            x[i] = sent.get(s, 0.0) * received.get(t, 0.0) / denom
    return x


def node_totals(topo: Topology, rates: Dict[Tuple[str, str], float],
                stats: Optional[LinkStatsSnapshot] = None
                ) -> Tuple[Dict[str, float], Dict[str, float]]:
    """Volume emis et recu par chaque noeud.

    Deux sources, par ordre de preference :

    1. **compteurs des ports d'hote** (`node_egress` / `node_ingress`). C'est
       ce dont dispose un controleur reel : il releve tous les ports du
       commutateur, y compris celui qui fait face a l'hote. Cout : O(|V|)
       compteurs. C'est l'entree normale de la tomogravite.
    2. **repli par conservation du flot**, si ces compteurs manquent. Pour un
       noeud v, (debits sortants) - (debits entrants) = emis - recu. On ne
       peut en deduire que la difference, pas les deux termes : on repartit
       alors le total du reseau proportionnellement a la partie positive, ce
       qui reste grossier.

    Additionner naivement les debits des liens de dorsale serait faux : cela
    compterait le trafic de **transit**, qui ne nait ni ne meurt sur le noeud.

    Retourne `(sent, received)` : ce que chaque noeud emet, ce qu'il recoit.
    """
    if stats is not None and stats.node_egress and stats.node_ingress:
        sent = {n: float(stats.node_egress.get(n, 0.0)) for n in topo.nodes}
        received = {n: float(stats.node_ingress.get(n, 0.0)) for n in topo.nodes}
        return sent, received

    net: Dict[str, float] = {n: 0.0 for n in topo.nodes}
    for l in topo.links:
        if not l.up:
            continue
        r = rates.get(l.key, 0.0)
        net[l.src] = net.get(l.src, 0.0) + r
        net[l.dst] = net.get(l.dst, 0.0) - r

    pos = {n: max(v, 0.0) for n, v in net.items()}    # excedent -> emet
    neg = {n: max(-v, 0.0) for n, v in net.items()}   # deficit  -> recoit
    sp, sn = sum(pos.values()), sum(neg.values())
    total = max(sp, sn, EPS)
    sent = {n: (v / sp * total if sp > EPS else 0.0) for n, v in pos.items()}
    received = {n: (v / sn * total if sn > EPS else 0.0) for n, v in neg.items()}
    # un noeud sans excedent net emet et recoit quand meme : plancher commun
    floor = total / max(len(topo.nodes), 1) * 0.1
    sent = {n: max(v, floor) for n, v in sent.items()}
    received = {n: max(v, floor) for n, v in received.items()}
    return sent, received


# =====================================================================
#  Correcteur appris
# =====================================================================


class LearnedCorrector:
    """Regression ridge partagee par tous les couples OD.

    Caracteristiques (toutes sans dimension, donc transferables) :
        [ x_hat/m, x_prec/m, x_prec2/m, x_gravite/m, 1 ]   avec m = moyenne(x_hat)

    Cible : (x_reel - x_hat) / m. Quelques coefficients suffisent, et ils ne
    dependent ni de la taille du reseau ni du nombre de couples.
    """

    N_FEATURES = 5

    def __init__(self, ridge_alpha: float = 1.0) -> None:
        self.ridge_alpha = ridge_alpha
        self.coef: Optional[np.ndarray] = None

    # -----------------------------------------------------------------
    @staticmethod
    def features(x_hat: np.ndarray, prev: Optional[np.ndarray],
                 prev2: Optional[np.ndarray], prior: np.ndarray) -> np.ndarray:
        m = max(float(np.mean(x_hat)), EPS)
        p1 = prev if prev is not None else x_hat
        p2 = prev2 if prev2 is not None else p1
        return np.stack([x_hat / m, p1 / m, p2 / m, prior / m,
                         np.ones_like(x_hat)], axis=1)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LearnedCorrector":
        """Resolution fermee de la ridge : (X'X + aI)^-1 X'y."""
        if X.size == 0:
            self.coef = np.zeros(self.N_FEATURES)
            return self
        d = X.shape[1]
        self.coef = np.linalg.solve(X.T @ X + self.ridge_alpha * np.eye(d),
                                    X.T @ y)
        return self

    def predict(self, X: np.ndarray, scale: float) -> np.ndarray:
        if self.coef is None:
            return np.zeros(X.shape[0])
        return (X @ self.coef) * scale

    def to_dict(self) -> Dict:
        return {"ridge_alpha": self.ridge_alpha,
                "coef": None if self.coef is None else self.coef.tolist()}

    @staticmethod
    def from_dict(d: Dict) -> "LearnedCorrector":
        c = LearnedCorrector(d.get("ridge_alpha", 1.0))
        if d.get("coef") is not None:
            c.coef = np.asarray(d["coef"], dtype=float)
        return c


# =====================================================================
#  Estimateur
# =====================================================================


class TomogravityEstimator:
    """Estimateur de matrice de trafic (M2)."""

    def __init__(self, lambda_g: float = DEFAULT_LAMBDA_G,
                 alpha: float = DEFAULT_ALPHA,
                 corrector: Optional[LearnedCorrector] = None,
                 max_iter: int = 60) -> None:
        self.lambda_g = lambda_g
        self.alpha = alpha
        self.corrector = corrector
        self.max_iter = max_iter
        self._prev: Optional[np.ndarray] = None
        self._prev2: Optional[np.ndarray] = None
        self._pairs: Optional[List[ODPair]] = None

    def reset(self) -> None:
        self._prev = self._prev2 = None
        self._pairs = None

    # -----------------------------------------------------------------
    def estimate(self, stats: LinkStatsSnapshot, topo: Topology,
                 routing: Optional[RoutingConfig] = None,
                 pairs: Optional[Sequence[ODPair]] = None) -> TMEstimate:
        """Algorithme 1 de la conception."""
        if pairs is None:
            pairs = [(s, t) for s in topo.nodes for t in topo.nodes if s != t]
        pairs = list(pairs)

        # les compteurs de groupes donnent la verite terrain quand ils existent
        if stats.demand_counters:
            dem = {k: float(stats.demand_counters.get(k, 0.0)) for k in pairs}
            return TMEstimate(dem, 1.0, "compteurs-de-groupes")

        rates = stats.rate_map()
        y = np.array([rates.get(l.key, 0.0) for l in topo.links], dtype=float)
        A = routing_matrix(topo, routing, pairs)

        # 1. a priori gravitaire
        sent, received = node_totals(topo, rates, stats)
        prior = gravity_prior(topo, pairs, sent, received)
        if prior.sum() <= EPS:
            prior = np.full(len(pairs), max(y.sum(), 1.0) / max(len(pairs), 1))

        # 2. tomogravite : min ||y - A x||^2 + lambda ||W (x - prior)||^2, x >= 0
        w = 1.0 / np.maximum(prior, max(prior.mean(), EPS) * 1e-3)
        lam = np.sqrt(self.lambda_g)
        A_aug = np.vstack([A, lam * np.diag(w)])
        y_aug = np.concatenate([y, lam * (w * prior)])
        try:
            sol = lsq_linear(A_aug, y_aug, bounds=(0.0, np.inf),
                             max_iter=self.max_iter, tol=1e-6)
            x_hat = np.maximum(sol.x, 0.0)
        except Exception:                       # pragma: no cover - robustesse
            x_hat = prior.copy()

        # 3. correction apprise
        if self.corrector is not None and self.corrector.coef is not None \
                and self._pairs == pairs:
            X = LearnedCorrector.features(x_hat, self._prev, self._prev2, prior)
            x_hat = np.maximum(0.0, x_hat + self.corrector.predict(
                X, max(float(np.mean(x_hat)), EPS)))

        # 4. lissage temporel
        if self._prev is not None and self._pairs == pairs:
            x_hat = self.alpha * x_hat + (1.0 - self.alpha) * self._prev

        # 5. confiance
        resid = float(np.abs(y - A @ x_hat).sum())
        denom = float(np.abs(y).sum())
        kappa = 1.0 - resid / denom if denom > EPS else 0.0
        kappa = float(np.clip(kappa, 0.0, 1.0))

        self._prev2 = self._prev
        self._prev = x_hat
        self._pairs = pairs
        return TMEstimate({k: float(v) for k, v in zip(pairs, x_hat)},
                          kappa, "tomogravite")


# =====================================================================
#  Entrainement du correcteur
# =====================================================================


def train_corrector(samples: Sequence[Tuple[np.ndarray, np.ndarray,
                                            Optional[np.ndarray],
                                            Optional[np.ndarray], np.ndarray]],
                    ridge_alpha: float = 1.0) -> LearnedCorrector:
    """Ajuste le correcteur sur des couples (estimation brute, verite).

    Chaque echantillon : (x_hat, x_reel, x_prec, x_prec2, prior).
    """
    Xs, ys = [], []
    for x_hat, x_true, prev, prev2, prior in samples:
        m = max(float(np.mean(x_hat)), EPS)
        Xs.append(LearnedCorrector.features(x_hat, prev, prev2, prior))
        ys.append((x_true - x_hat) / m)
    if not Xs:
        return LearnedCorrector(ridge_alpha)
    return LearnedCorrector(ridge_alpha).fit(np.vstack(Xs), np.concatenate(ys))


def relative_error(estimate: Dict[ODPair, float],
                   truth: Dict[ODPair, float]) -> float:
    """Erreur relative L1 : critere d'acceptation d'EF-05 (cible <= 10 %)."""
    keys = set(estimate) | set(truth)
    num = sum(abs(estimate.get(k, 0.0) - truth.get(k, 0.0)) for k in keys)
    den = sum(abs(truth.get(k, 0.0)) for k in keys)
    return num / den if den > EPS else 0.0
