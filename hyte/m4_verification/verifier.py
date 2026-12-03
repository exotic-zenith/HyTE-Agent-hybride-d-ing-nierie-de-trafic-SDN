"""M4 - Le verificateur : enchaine controles, affinage et projection.

Responsable : T5.

Implemente l'algorithme 2 de la conception. Le contrat est simple et c'est lui
qui fait tenir l'hybride :

    verify(proposition) -> (rapport, configuration admissible ou None)

Si la configuration retournee n'est pas None, elle est **admissible** :
chemins simples sur liens actifs, proportions valides, toutes les demandes
routees. Le garde-fou n'a donc jamais a verifier la validite, seulement la
stabilite.
"""

from __future__ import annotations

import time
from typing import Dict, List, Optional, Tuple

from ..contracts import (EPS, ConfigOrigin, ODPair, NetworkState, PathNodes,
                         RoutingConfig, RoutingProposal, VerificationReport,
                         VerifStatus, Violation, ViolationCode)
from ..m3_decision.paths import PathCatalog
from .checks import (MAX_BUCKETS, check_capacity, check_proposal, churn,
                     compute_mlu, is_structural)
from .lp_projection import (config_to_reference, solution_to_config,
                            solve_projection)


class LPVerifier:
    """Verificateur par programmation lineaire (M4)."""

    def __init__(self, catalog: PathCatalog,
                 lam: float = 0.1,
                 refine_min_gain: float = 0.01,
                 time_limit_s: float = 0.5,
                 max_buckets: int = MAX_BUCKETS,
                 min_ratio: float = 0.01) -> None:
        self.catalog = catalog
        self.lam = lam
        self.refine_min_gain = refine_min_gain
        self.time_limit_s = time_limit_s
        self.max_buckets = max_buckets
        self.min_ratio = min_ratio
        self._next_version = 1

    # -----------------------------------------------------------------
    def set_catalog(self, catalog: PathCatalog) -> None:
        """Appele apres un changement de topologie (les chemins ont change)."""
        self.catalog = catalog

    def _version(self) -> int:
        v = self._next_version
        self._next_version += 1
        return v

    # -----------------------------------------------------------------
    def verify(self, proposal: RoutingProposal, state: NetworkState,
               current: Optional[RoutingConfig] = None,
               churn_max: Optional[float] = None
               ) -> Tuple[VerificationReport, Optional[RoutingConfig]]:
        """Algorithme 2 : controles, puis affinage ou projection."""
        t0 = time.perf_counter()
        topo = state.topology
        demands = state.demands()

        # ---- 1. controles de graphe (C1 a C6) -------------------------
        violations: List[Violation] = check_proposal(
            proposal, topo, demands, max_buckets=self.max_buckets)

        if is_structural(violations, demands, proposal):
            return (VerificationReport(
                proposal_id=proposal.proposal_id,
                status=VerifStatus.REJECTED,
                violations=tuple(violations),
                lp_solve_ms=(time.perf_counter() - t0) * 1000.0,
            ), None)

        # ---- 2. capacite (C7) -----------------------------------------
        mlu_prop, cap_violation = check_capacity(proposal, topo, demands)
        if cap_violation is not None:
            violations.append(cap_violation)

        admissible = not violations
        reference = {s.key: {p.nodes: p.ratio for p in s.paths}
                     for s in proposal.splits}
        cur_ref = config_to_reference(current) if current is not None else None

        # ---- 3a. affinage : proposition admissible ---------------------
        if admissible:
            support = {k: tuple(v.keys()) for k, v in reference.items() if v}
            res = solve_projection(
                topo, demands, support, reference=reference, lam=self.lam,
                churn_max=churn_max, current=cur_ref,
                time_limit_s=self.time_limit_s)
            ms = (time.perf_counter() - t0) * 1000.0

            if not res.ok or res.values is None:
                # l'affinage a echoue, mais la proposition etait valide : on la garde
                cfg = self._config_from_proposal(proposal, mlu_prop)
                return (VerificationReport(
                    proposal_id=proposal.proposal_id,
                    status=VerifStatus.ACCEPTED, violations=(),
                    mlu_proposed=mlu_prop, mlu_final=mlu_prop,
                    lp_solve_ms=ms), cfg)

            gain = (mlu_prop - res.objective) / max(mlu_prop, EPS)
            if gain < self.refine_min_gain:
                # gain negligeable : on garde la proposition telle quelle
                cfg = self._config_from_proposal(proposal, mlu_prop)
                return (VerificationReport(
                    proposal_id=proposal.proposal_id,
                    status=VerifStatus.ACCEPTED, violations=(),
                    mlu_proposed=mlu_prop, mlu_final=mlu_prop,
                    lp_solve_ms=ms), cfg)

            cfg = solution_to_config(
                res.values, topo.topology_id, self._version(),
                origin=ConfigOrigin.LP, predicted_mlu=res.objective,
                min_ratio=self.min_ratio, max_buckets=self.max_buckets)
            mlu_final = compute_mlu(cfg, topo, demands)
            return (VerificationReport(
                proposal_id=proposal.proposal_id,
                status=VerifStatus.REFINED, violations=(),
                mlu_proposed=mlu_prop, mlu_final=mlu_final,
                l1_distance=self._l1(reference, res.values),
                lp_solve_ms=ms), cfg)

        # ---- 3b. projection : proposition inadmissible -----------------
        cands = {k: self.catalog.candidates(*k)
                 for k in demands if self.catalog.has(*k)}
        res = solve_projection(
            topo, demands, cands, reference=reference, lam=self.lam,
            churn_max=churn_max, current=cur_ref,
            time_limit_s=self.time_limit_s)
        ms = (time.perf_counter() - t0) * 1000.0

        if not res.ok or res.values is None:
            return (VerificationReport(
                proposal_id=proposal.proposal_id,
                status=VerifStatus.REJECTED,
                violations=tuple(violations),
                mlu_proposed=mlu_prop, lp_solve_ms=ms), None)

        cfg = solution_to_config(
            res.values, topo.topology_id, self._version(),
            origin=ConfigOrigin.LP, predicted_mlu=res.objective,
            min_ratio=self.min_ratio, max_buckets=self.max_buckets)
        mlu_final = compute_mlu(cfg, topo, demands)
        return (VerificationReport(
            proposal_id=proposal.proposal_id,
            status=VerifStatus.PROJECTED,
            violations=tuple(violations),
            mlu_proposed=mlu_prop, mlu_final=mlu_final,
            l1_distance=self._l1(reference, res.values),
            lp_solve_ms=ms,
            overload=mlu_final > 1.0 + 1e-9), cfg)

    # -----------------------------------------------------------------
    def _config_from_proposal(self, proposal: RoutingProposal,
                              mlu: float) -> RoutingConfig:
        """Transforme une proposition deja admissible en configuration."""
        return RoutingConfig(
            version=self._version(), topology_id=proposal.topology_id,
            splits=proposal.splits,
            origin=ConfigOrigin.RL, predicted_mlu=mlu)

    @staticmethod
    def _l1(ref: Dict[ODPair, Dict[PathNodes, float]],
            sol: Dict[ODPair, Dict[PathNodes, float]]) -> float:
        """Distance L1 moyenne entre proposition et solution (mesure de fidelite)."""
        keys = set(ref) | set(sol)
        if not keys:
            return 0.0
        acc = 0.0
        for k in keys:
            a, b = ref.get(k, {}), sol.get(k, {})
            acc += sum(abs(a.get(p, 0.0) - b.get(p, 0.0)) for p in set(a) | set(b))
        return acc / len(keys)
