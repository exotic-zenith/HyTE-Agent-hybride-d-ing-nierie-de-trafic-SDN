"""M5 - Garde-fou : regles de surete, stabilite et repli.

Responsable : T8.

Le garde-fou est une **chaine de responsabilite** : les regles R0 a R9 sont
evaluees dans l'ordre et la premiere qui tranche l'emporte. Si aucune ne
tranche, la decision est APPLY (code A0).

C'est le module qui empeche l'hybride de cumuler les defauts de ses
composants. Le verificateur garantit la *validite* ; le garde-fou garantit la
*stabilite* : pas d'oscillation, pas de reroutage massif sans gain, et un repli
ECMP teste des que quelque chose cloche.

    R0  commande operateur (gel, repli force)
    R1  validite : proposition rejetee par M4
    R2  echeance : cycle trop long
    R3  confiance de perception trop faible
    R4  urgence : panne ou MLU courante au-dessus du seuil
    R5  gain minimal (hysteresis)
    R6  temps de sejour minimal entre deux reconfigurations
    R7  nombre de reconfigurations par fenetre glissante
    R8  part de trafic deplacee
    R9  controle apres application (retour arriere)
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Deque, Dict, List, Optional, Protocol, Tuple

from ..contracts import (Action, ODPair, RoutingConfig, ShieldContext,
                         ShieldDecision, VerificationReport, VerifStatus)
from ..m4_verification.checks import churn as churn_metric


@dataclass
class ShieldParams:
    """Seuils du garde-fou (valeurs initiales, conception tableau 3.5)."""

    min_gain: float = 0.05            # R5 : 5 % de MLU gagnes au minimum
    dwell_s: float = 10.0             # R6 : delai minimal entre reconfigurations
    window_s: float = 60.0            # R7 : fenetre glissante
    max_reconfigs: int = 3            # R7 : reconfigurations par fenetre
    churn_max: float = 0.20           # R8 : part de trafic deplacee
    emergency_mlu: float = 0.90       # R4 : seuil d'urgence
    kappa_min: float = 0.80           # R3 : confiance minimale
    low_confidence_strikes: int = 3   # R3 : avant repli
    deadline_strikes: int = 3         # R2 : avant repli
    post_apply_tolerance: float = 0.10  # R9 : degradation toleree
    post_apply_strikes: int = 2       # R9 : cycles avant retour arriere
    rollback_limit: int = 2           # R9 : retours arriere avant repli
    rollback_window_s: float = 300.0
    cooldown_s: float = 60.0          # sortie de repli
    shadow_ok_needed: int = 3         # propositions valides avant retour


@dataclass
class ShieldState:
    """Memoire du garde-fou entre deux cycles."""

    last_apply_ts: float = -1e9
    reconfig_ts: Deque[float] = field(default_factory=deque)
    rollback_ts: Deque[float] = field(default_factory=deque)
    low_confidence_count: int = 0
    deadline_count: int = 0
    post_apply_strikes: int = 0
    in_fallback: bool = False
    fallback_since: float = -1e9
    shadow_ok: int = 0
    mlu_before_apply: Optional[float] = None


class Rule(Protocol):
    """Une regle du garde-fou."""

    id: str

    def check(self, report: VerificationReport,
              candidate: Optional[RoutingConfig],
              current: Optional[RoutingConfig],
              ctx: ShieldContext, params: ShieldParams,
              state: ShieldState, metrics: Dict) -> Optional[ShieldDecision]:
        ...


def _decision(action: Action, code: str, config: Optional[RoutingConfig],
              metrics: Dict) -> ShieldDecision:
    return ShieldDecision(action=action, reasons=(code,), config=config,
                          churn=metrics.get("churn", 0.0),
                          mlu_current=metrics.get("mlu_current"),
                          mlu_candidate=metrics.get("mlu_candidate"))


# =====================================================================
#  Les regles
# =====================================================================


class OperatorRule:
    """R0 : l'operateur garde la main a tout moment."""

    id = "R0"

    def check(self, report, candidate, current, ctx, params, state, metrics):
        if ctx.force_fallback:
            return _decision(Action.FALLBACK, "O2", None, metrics)
        if ctx.frozen:
            return _decision(Action.HOLD, "O1", None, metrics)
        return None


class ValidityRule:
    """R1 : une proposition rejetee par M4 declenche le repli."""

    id = "R1"

    def check(self, report, candidate, current, ctx, params, state, metrics):
        if report.status is VerifStatus.REJECTED or candidate is None:
            return _decision(Action.FALLBACK, "V1", None, metrics)
        return None


class DeadlineRule:
    """R2 : un cycle qui depasse son echeance est abandonne."""

    id = "R2"

    def check(self, report, candidate, current, ctx, params, state, metrics):
        if ctx.elapsed_s > ctx.deadline_s:
            state.deadline_count += 1
            if state.deadline_count >= params.deadline_strikes:
                state.deadline_count = 0
                return _decision(Action.FALLBACK, "D2", None, metrics)
            return _decision(Action.HOLD, "D1", None, metrics)
        state.deadline_count = 0
        return None


class ConfidenceRule:
    """R3 : on n'agit pas sur une estimation de trafic peu fiable."""

    id = "R3"

    def check(self, report, candidate, current, ctx, params, state, metrics):
        if ctx.confidence < params.kappa_min:
            state.low_confidence_count += 1
            if state.low_confidence_count >= params.low_confidence_strikes:
                state.low_confidence_count = 0
                return _decision(Action.FALLBACK, "P2", None, metrics)
            return _decision(Action.HOLD, "P1", None, metrics)
        state.low_confidence_count = 0
        return None


class EmergencyRule:
    """R4 : en urgence, on applique sans attendre les regles de stabilite.

    Une panne ou une MLU proche de 1 justifie de bouger tout de suite : les
    regles R5 a R8 sont sautees, mais **aucun controle de validite ne l'est**.
    """

    id = "R4"

    def check(self, report, candidate, current, ctx, params, state, metrics):
        if ctx.emergency or ctx.mlu_current >= params.emergency_mlu:
            return _decision(Action.APPLY, "E1", candidate, metrics)
        return None


class GainRule:
    """R5 : hysteresis. On ne bouge que pour un gain de MLU significatif."""

    id = "R5"

    def check(self, report, candidate, current, ctx, params, state, metrics):
        if current is None:
            return None                      # rien d'installe : il faut agir
        mlu_c = metrics.get("mlu_candidate")
        if mlu_c is None:
            return None
        if mlu_c >= (1.0 - params.min_gain) * ctx.mlu_current:
            return _decision(Action.HOLD, "G1", None, metrics)
        return None


class DwellRule:
    """R6 : un temps minimal s'ecoule entre deux reconfigurations."""

    id = "R6"

    def check(self, report, candidate, current, ctx, params, state, metrics):
        if current is not None and (ctx.now - state.last_apply_ts) < params.dwell_s:
            return _decision(Action.HOLD, "S1", None, metrics)
        return None


class RateLimitRule:
    """R7 : au plus N reconfigurations par fenetre glissante."""

    id = "R7"

    def check(self, report, candidate, current, ctx, params, state, metrics):
        while state.reconfig_ts and ctx.now - state.reconfig_ts[0] > params.window_s:
            state.reconfig_ts.popleft()
        if len(state.reconfig_ts) >= params.max_reconfigs:
            return _decision(Action.HOLD, "S2", None, metrics)
        return None


class ChurnRule:
    """R8 : borne la part de trafic deplacee hors urgence.

    Si le churn depasse le seuil, on demande a M4 une re-projection sous
    contrainte de stabilite (rappel borne par `reproject`). Si la nouvelle
    solution garde un gain suffisant, on l'applique ; sinon on conserve.
    """

    id = "R8"

    def __init__(self, reproject: Optional[Callable[[float], Optional[Tuple[RoutingConfig, float]]]] = None):
        self.reproject = reproject

    def check(self, report, candidate, current, ctx, params, state, metrics):
        ch = metrics.get("churn", 0.0)
        if current is None or ch <= params.churn_max:
            return None

        if self.reproject is not None:
            out = self.reproject(params.churn_max)
            if out is not None:
                new_cfg, new_mlu = out
                if new_mlu < (1.0 - params.min_gain) * ctx.mlu_current:
                    metrics["mlu_candidate"] = new_mlu
                    metrics["churn"] = metrics.get("churn_reprojected", params.churn_max)
                    return ShieldDecision(
                        action=Action.APPLY, reasons=("S3", "A0"),
                        config=new_cfg, churn=metrics["churn"],
                        mlu_current=ctx.mlu_current, mlu_candidate=new_mlu)
        return _decision(Action.HOLD, "S3", None, metrics)


# =====================================================================
#  Le garde-fou
# =====================================================================


class SafetyShieldImpl:
    """Chaine de responsabilite R0 -> R8, plus le controle R9."""

    def __init__(self, params: Optional[ShieldParams] = None,
                 reproject: Optional[Callable] = None,
                 fallback_config: Optional[RoutingConfig] = None) -> None:
        self.params = params or ShieldParams()
        self.state = ShieldState()
        self.fallback_config = fallback_config
        self.rules: List[Rule] = [
            OperatorRule(), ValidityRule(), DeadlineRule(), ConfidenceRule(),
            EmergencyRule(), GainRule(), DwellRule(), RateLimitRule(),
            ChurnRule(reproject),
        ]

    # -----------------------------------------------------------------
    def set_fallback(self, config: RoutingConfig) -> None:
        """Met a jour la configuration ECMP de repli (apres changement de topologie)."""
        self.fallback_config = config

    # -----------------------------------------------------------------
    def evaluate(self, report: VerificationReport,
                 candidate: Optional[RoutingConfig],
                 current: Optional[RoutingConfig],
                 ctx: ShieldContext,
                 demands: Optional[Dict[ODPair, float]] = None
                 ) -> ShieldDecision:
        """Evalue les regles dans l'ordre et retourne la decision."""
        metrics: Dict = {
            "mlu_current": ctx.mlu_current,
            "mlu_candidate": (report.mlu_final if report.mlu_final is not None
                              else report.mlu_proposed),
            "churn": 0.0,
        }
        if candidate is not None and current is not None and demands:
            metrics["churn"] = churn_metric(candidate, current, demands)

        decision: Optional[ShieldDecision] = None
        for rule in self.rules:
            decision = rule.check(report, candidate, current, ctx,
                                  self.params, self.state, metrics)
            if decision is not None:
                break

        if decision is None:
            decision = ShieldDecision(
                action=Action.APPLY, reasons=("A0",), config=candidate,
                churn=metrics["churn"], mlu_current=ctx.mlu_current,
                mlu_candidate=metrics["mlu_candidate"])

        # une decision APPLY sans configuration n'a pas de sens : securite
        if decision.action is Action.APPLY and decision.config is None:
            if candidate is None:
                decision = _decision(Action.FALLBACK, "V1", None, metrics)
            else:
                decision = ShieldDecision(
                    action=Action.APPLY, reasons=decision.reasons,
                    config=candidate, churn=metrics["churn"],
                    mlu_current=ctx.mlu_current,
                    mlu_candidate=metrics["mlu_candidate"])

        self._commit(decision, ctx)
        return decision

    # -----------------------------------------------------------------
    def _commit(self, decision: ShieldDecision, ctx: ShieldContext) -> None:
        """Met a jour la memoire du garde-fou apres une decision."""
        if decision.action is Action.APPLY:
            self.state.last_apply_ts = ctx.now
            self.state.reconfig_ts.append(ctx.now)
            self.state.mlu_before_apply = ctx.mlu_current
            self.state.post_apply_strikes = 0
            if self.state.in_fallback:
                self.state.in_fallback = False
                self.state.shadow_ok = 0
        elif decision.action is Action.FALLBACK:
            if not self.state.in_fallback:
                self.state.in_fallback = True
                self.state.fallback_since = ctx.now
                self.state.shadow_ok = 0

    # -----------------------------------------------------------------
    def observe_after_apply(self, mlu_measured: float, now: float
                            ) -> Optional[ShieldDecision]:
        """R9 : controle apres application.

        Si la MLU mesuree est nettement pire que celle d'avant la
        reconfiguration, on revient en arriere ; apres plusieurs retours
        arriere rapproches, on bascule en repli.
        """
        before = self.state.mlu_before_apply
        if before is None:
            return None
        if mlu_measured > (1.0 + self.params.post_apply_tolerance) * before:
            self.state.post_apply_strikes += 1
            if self.state.post_apply_strikes >= self.params.post_apply_strikes:
                self.state.post_apply_strikes = 0
                self.state.rollback_ts.append(now)
                while (self.state.rollback_ts and
                       now - self.state.rollback_ts[0] > self.params.rollback_window_s):
                    self.state.rollback_ts.popleft()
                if len(self.state.rollback_ts) >= self.params.rollback_limit:
                    self.state.in_fallback = True
                    self.state.fallback_since = now
                    return ShieldDecision(action=Action.FALLBACK,
                                          reasons=("M2",),
                                          config=self.fallback_config)
                return ShieldDecision(action=Action.ROLLBACK, reasons=("M1",))
        else:
            self.state.post_apply_strikes = 0
        return None

    # -----------------------------------------------------------------
    def note_shadow_proposal(self, ok: bool) -> None:
        """En repli, l'agent continue a proposer \"en mode ombre\" sans appliquer."""
        self.state.shadow_ok = self.state.shadow_ok + 1 if ok else 0

    def can_exit_fallback(self, now: float) -> bool:
        """Sortie de repli : delai ecoule et plusieurs propositions valides."""
        if not self.state.in_fallback:
            return False
        return ((now - self.state.fallback_since) >= self.params.cooldown_s
                and self.state.shadow_ok >= self.params.shadow_ok_needed)

    @property
    def in_fallback(self) -> bool:
        return self.state.in_fallback
