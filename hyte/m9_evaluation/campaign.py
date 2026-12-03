"""M9 - Campagnes d'evaluation.

Responsable : T3.

Une campagne est declaree en YAML et rejouee a l'identique : topologies,
matrices, modes, graines, pannes, fautes. Chaque combinaison donne une
*execution* (`Run`), chaque cycle une ligne de mesure. Les resultats sont
agreges avec intervalles de confiance et tests apparies (`stats.py`).

L'appariement est la cle du protocole : toutes les configurations voient
**exactement les memes matrices de trafic et les memes pannes**. On peut donc
comparer deux bras par un test apparie, bien plus puissant qu'une comparaison
de moyennes independantes.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from ..contracts import (EPS, Action, DecisionRecord, ODPair, Topology,
                         TrafficMatrix, VerifStatus)
from ..m1_testbed.topology import builtin, is_connected, load_any
from ..m1_testbed.traffic import temporal_series
from ..m3_decision.baselines import (ECMPPolicy, OraclePolicy,
                                     ShortestPathPolicy, optimum_mlu)
from ..m3_decision.paths import PathCatalog
from ..m4_verification.checks import compute_mlu
from ..m6_execution.backend import SimBackend
from ..m8_orchestrator.agent import AgentConfig, HybridAgent, Mode
from ..m5_shield.shield import ShieldParams
from .faults import CATALOG as FAULT_CATALOG
from .faults import FaultyPolicy
from .stats import Interval, ci95, summarize, win_rate, wilcoxon


# =====================================================================
#  Declaration d'une campagne
# =====================================================================


@dataclass
class ArmSpec:
    """Un bras de l'ablation."""

    name: str
    mode: str = "hybride"
    policy: str = "gnn"          # gnn, mlp, ecmp, spf, oracle
    verifier: bool = True
    shield: bool = True
    true_matrix: bool = False
    fault: Optional[str] = None
    #: modele propre au bras ; sinon celui declare au niveau de la campagne
    model_id: Optional[str] = None

    @property
    def is_learned(self) -> bool:
        return self.policy in ("gnn", "mlp")


@dataclass
class CampaignSpec:
    """Declaration complete d'une campagne."""

    name: str
    topologies: List[str]
    arms: List[ArmSpec]
    seeds: List[int] = field(default_factory=lambda: [0, 1, 2, 3, 4])
    cycles: int = 20
    target_loads: List[float] = field(default_factory=lambda: [0.5, 0.7, 0.9])
    period_s: float = 5.0
    k_paths: int = 4
    model_dir: str = "data/models"
    model_id: Optional[str] = None
    fail_at_cycle: Optional[int] = None
    output_dir: str = "results"

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "CampaignSpec":
        arms = [ArmSpec(**a) for a in d.get("arms", [])]
        kw = {k: v for k, v in d.items() if k != "arms"}
        return CampaignSpec(arms=arms, **kw)

    @staticmethod
    def from_yaml(path: str) -> "CampaignSpec":
        import yaml
        with open(path, encoding="utf-8") as f:
            return CampaignSpec.from_dict(yaml.safe_load(f))


# =====================================================================
#  Resultats
# =====================================================================


@dataclass
class CycleRow:
    """Une ligne de mesure : un cycle d'une execution."""

    campaign: str
    arm: str
    topology: str
    seed: int
    load: float
    cycle: int
    mlu: float
    optimum: float
    gap_pct: float
    action: str
    reasons: str
    verif_status: str
    churn: float
    confidence: float
    delay_ms: float
    loss: float
    latency_total_ms: float
    latency_policy_ms: float
    latency_verif_ms: float
    latency_shield_ms: float
    latency_perception_ms: float
    latency_exec_ms: float
    rerouted: int
    links_up: int

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class CampaignResult:
    """Toutes les lignes d'une campagne, plus les metadonnees."""

    spec: CampaignSpec
    rows: List[CycleRow]
    started_at: str
    duration_s: float
    recovery: List[Dict[str, Any]] = field(default_factory=list)
    fault_checks: List[Dict[str, Any]] = field(default_factory=list)

    # ---- acces ------------------------------------------------------
    def by_arm(self, field_name: str = "gap_pct") -> Dict[str, List[float]]:
        out: Dict[str, List[float]] = {}
        for r in self.rows:
            out.setdefault(r.arm, []).append(getattr(r, field_name))
        return out

    def paired(self, arm_a: str, arm_b: str, field_name: str = "gap_pct"
               ) -> Tuple[List[float], List[float]]:
        """Valeurs appariees : meme topologie, meme graine, meme charge, meme cycle."""
        def key(r: CycleRow):
            return (r.topology, r.seed, r.load, r.cycle)
        ma = {key(r): getattr(r, field_name) for r in self.rows if r.arm == arm_a}
        mb = {key(r): getattr(r, field_name) for r in self.rows if r.arm == arm_b}
        common = sorted(set(ma) & set(mb))
        return [ma[k] for k in common], [mb[k] for k in common]

    # ---- sorties ----------------------------------------------------
    def to_dataframe(self):
        import pandas as pd
        return pd.DataFrame([r.to_dict() for r in self.rows])

    def save(self, directory: Optional[str] = None) -> str:
        directory = directory or os.path.join(self.spec.output_dir, self.spec.name)
        os.makedirs(directory, exist_ok=True)
        df = self.to_dataframe()
        df.to_csv(os.path.join(directory, "cycles.csv"), index=False)
        with open(os.path.join(directory, "campaign.json"), "w",
                  encoding="utf-8") as f:
            json.dump({"spec": {**asdict(self.spec),
                                "arms": [asdict(a) for a in self.spec.arms]},
                       "started_at": self.started_at,
                       "duration_s": self.duration_s,
                       "n_rows": len(self.rows),
                       "recovery": self.recovery,
                       "fault_checks": self.fault_checks},
                      f, indent=2, ensure_ascii=False)
        return directory


# =====================================================================
#  Execution
# =====================================================================


class CampaignRunner:
    """Execute une campagne sur le backend de simulation."""

    def __init__(self, spec: CampaignSpec, verbose: bool = True) -> None:
        self.spec = spec
        self.verbose = verbose
        self._model_cache: Dict[str, Any] = {}

    # -----------------------------------------------------------------
    def _load_topology(self, name: str) -> Topology:
        try:
            return builtin(name)
        except KeyError:
            return load_any(name)

    def _make_policy(self, arm: ArmSpec, catalog: PathCatalog, topo: Topology):
        if arm.policy == "ecmp":
            return ECMPPolicy()
        if arm.policy == "spf":
            return ShortestPathPolicy()
        if arm.policy == "oracle":
            return OraclePolicy(catalog, time_limit_s=10.0)
        # politique apprise : le modele du bras, a defaut celui de la campagne.
        # Un modele par bras permet de comparer deux politiques apprises dans
        # la meme campagne (ablation graphe contre perceptron).
        from ..m3_decision.policy import load_model, make_policy
        key = arm.model_id or self.spec.model_id
        if key is None:
            raise ValueError(
                f"le bras {arm.name!r} utilise la politique {arm.policy!r} "
                "mais aucun model_id n'est declare (ni dans le bras, ni dans "
                "la campagne)")
        if key not in self._model_cache:
            self._model_cache[key] = load_model(self.spec.model_dir, key)
        model, card = self._model_cache[key]
        return make_policy(model, catalog, card)

    # -----------------------------------------------------------------
    def run(self) -> CampaignResult:
        t_start = time.perf_counter()
        started = time.strftime("%Y-%m-%dT%H:%M:%S")
        rows: List[CycleRow] = []
        recovery: List[Dict[str, Any]] = []
        fault_checks: List[Dict[str, Any]] = []

        combos = [(t, s, l) for t in self.spec.topologies
                  for s in self.spec.seeds for l in self.spec.target_loads]
        total = len(combos) * len(self.spec.arms)
        done = 0

        for topo_name, seed, load in combos:
            topo = self._load_topology(topo_name)
            series = temporal_series(topo, seed=seed, length=self.spec.cycles,
                                     target_load=load)
            # l'optimum ne depend que de (topologie, matrice) : calcule une fois
            # et partage par tous les bras, ce qui garantit l'appariement.
            optima = self._compute_optima(topo, series)

            for arm in self.spec.arms:
                done += 1
                if self.verbose:
                    print(f"  [{done}/{total}] {arm.name:22} {topo_name:16} "
                          f"graine {seed} charge {load}", flush=True)
                r, rec, fc = self._run_one(arm, topo, series, seed, load, optima)
                rows.extend(r)
                recovery.extend(rec)
                fault_checks.extend(fc)

        return CampaignResult(spec=self.spec, rows=rows, started_at=started,
                              duration_s=time.perf_counter() - t_start,
                              recovery=recovery, fault_checks=fault_checks)

    # -----------------------------------------------------------------
    def _compute_optima(self, topo: Topology,
                        series: Sequence[TrafficMatrix]
                        ) -> Dict[Tuple[int, bool], float]:
        """Optimum par cycle, avant et apres la panne eventuelle."""
        out: Dict[Tuple[int, bool], float] = {}
        failed_topo = None
        if self.spec.fail_at_cycle is not None:
            failed_topo = _first_removable_link(topo)
        for i, tm in enumerate(series):
            dem = dict(tm.demands)
            out[(i, False)] = optimum_mlu(topo, dem)
            if failed_topo is not None:
                out[(i, True)] = optimum_mlu(failed_topo[0], dem)
        return out

    # -----------------------------------------------------------------
    def _run_one(self, arm: ArmSpec, topo: Topology,
                 series: Sequence[TrafficMatrix], seed: int, load: float,
                 optima: Dict[Tuple[int, bool], float]):
        rows: List[CycleRow] = []
        recovery: List[Dict[str, Any]] = []
        fault_checks: List[Dict[str, Any]] = []

        backend = SimBackend(topo, dict(series[0].demands))
        catalog = PathCatalog(topo, k=self.spec.k_paths)
        policy = self._make_policy(arm, catalog, topo)
        if arm.fault:
            policy = FaultyPolicy(policy, arm.fault, every=3, start_cycle=2)

        cfg = AgentConfig(mode=Mode(arm.mode), period_s=self.spec.period_s,
                          k_paths=self.spec.k_paths,
                          use_true_matrix=arm.true_matrix,
                          run_id=f"{arm.name}-{topo.topology_id}-s{seed}-l{load}")
        shield = ShieldParams()
        if not arm.shield:
            # ablation A5 : on desarme les regles de stabilite, pas la validite
            shield.min_gain = 0.0
            shield.dwell_s = 0.0
            shield.max_reconfigs = 10_000
            shield.churn_max = 1.0

        agent = HybridAgent(backend, cfg, policy=policy, shield_params=shield,
                            clock=lambda: backend.now)
        if arm.true_matrix:
            agent.true_demands = dict(series[0].demands)
        agent.start()

        failed = False
        fail_cycle = self.spec.fail_at_cycle
        recovered_at: Optional[int] = None

        for i, tm in enumerate(series):
            dem = dict(tm.demands)
            backend.set_demands(dem)
            backend.advance(self.spec.period_s)
            if arm.true_matrix:
                agent.true_demands = dem

            if fail_cycle is not None and i == fail_cycle and not failed:
                link = _first_removable_link(topo)
                if link is not None:
                    backend.fail_link(*link[1])
                    failed = True

            record = agent.run_cycle()
            opt = optima.get((i, failed), float("nan"))
            mlu = backend.measured_mlu()
            gap = 100.0 * (mlu - opt) / opt if opt and np.isfinite(opt) and opt > EPS else float("nan")

            if failed and recovered_at is None and np.isfinite(gap) and gap <= 5.0:
                recovered_at = i - (fail_cycle or 0)

            if arm.fault:
                spec = FAULT_CATALOG.get(arm.fault)
                if spec and isinstance(policy, FaultyPolicy) and policy.injected_now:
                    fault_checks.append({
                        "arm": arm.name, "fault": arm.fault,
                        "topology": topo.topology_id, "seed": seed,
                        "cycle": record.cycle,
                        "action": record.action.value,
                        "status": record.verif_status.value if record.verif_status else None,
                        "expected_actions": [a.value for a in spec.expected_actions],
                        "ok": (not spec.expected_actions
                               or record.action in spec.expected_actions),
                    })

            rows.append(CycleRow(
                campaign=self.spec.name, arm=arm.name,
                topology=topo.topology_id, seed=seed, load=load, cycle=i,
                mlu=mlu, optimum=opt, gap_pct=gap,
                action=record.action.value, reasons=",".join(record.reasons),
                verif_status=record.verif_status.value if record.verif_status else "",
                churn=record.churn, confidence=record.confidence or 0.0,
                delay_ms=backend.measured_delay_ms(),
                loss=backend.measured_loss(),
                latency_total_ms=record.latencies_ms.get("total", 0.0),
                latency_policy_ms=record.latencies_ms.get("politique", 0.0),
                latency_verif_ms=record.latencies_ms.get("verification", 0.0),
                latency_shield_ms=record.latencies_ms.get("garde_fou", 0.0),
                latency_perception_ms=record.latencies_ms.get("perception", 0.0),
                latency_exec_ms=record.latencies_ms.get("execution", 0.0),
                rerouted=record.rerouted_pairs,
                links_up=len(backend.get_topology().active_links())))

        if fail_cycle is not None:
            recovery.append({
                "arm": arm.name, "topology": topo.topology_id, "seed": seed,
                "load": load, "fail_cycle": fail_cycle,
                "cycles_to_recover": recovered_at,
                "recovered": recovered_at is not None,
                "seconds_to_recover": (None if recovered_at is None
                                       else recovered_at * self.spec.period_s)})
        return rows, recovery, fault_checks


def _first_removable_link(topo: Topology):
    """Premier lien dont la coupure laisse le graphe fortement connexe."""
    for l in topo.links:
        if l.src < l.dst and l.up:
            trial = topo.with_link_state(l.src, l.dst, up=False)
            if is_connected(trial):
                return trial, (l.src, l.dst)
    return None


# =====================================================================
#  Agregation
# =====================================================================


def aggregate(result: CampaignResult) -> Dict[str, Any]:
    """Tableaux de synthese : moyennes, IC a 95 %, comparaisons appariees."""
    out: Dict[str, Any] = {"campaign": result.spec.name,
                           "duration_s": round(result.duration_s, 1)}

    metrics = ["gap_pct", "mlu", "delay_ms", "loss", "churn",
               "latency_total_ms", "latency_policy_ms", "latency_verif_ms",
               "latency_shield_ms", "latency_perception_ms",
               "latency_exec_ms"]
    per_arm: Dict[str, Dict[str, Any]] = {}
    for metric in metrics:
        groups = result.by_arm(metric)
        for arm, interval in summarize(groups).items():
            per_arm.setdefault(arm, {})[metric] = interval.as_dict()

    for arm, vals in result.by_arm("action").items():
        n = len(vals)
        per_arm.setdefault(arm, {})["actions"] = {
            a: round(100.0 * vals.count(a) / n, 1)
            for a in sorted(set(vals))} if n else {}
    out["arms"] = per_arm

    # comparaisons appariees contre le bras classique, puis entre bras
    arm_names = [a.name for a in result.spec.arms]
    comparisons = []
    for i, a in enumerate(arm_names):
        for b in arm_names[i + 1:]:
            xa, xb = result.paired(a, b, "gap_pct")
            if len(xa) >= 3:
                cmp_ = wilcoxon(xa, xb, a, b)
                comparisons.append({
                    "a": a, "b": b, "mean_a": round(cmp_.mean_a, 3),
                    "mean_b": round(cmp_.mean_b, 3),
                    "p_value": round(cmp_.p_value, 6),
                    "effect_size": round(cmp_.effect_size, 3),
                    "n_pairs": cmp_.n_pairs,
                    "significant": cmp_.significant,
                    "verdict": cmp_.verdict()})
    out["comparisons"] = comparisons

    # taux de victoire contre ECMP (critere ENF-03)
    ecmp_arm = next((a for a in arm_names if "classique" in a or "ecmp" in a.lower()),
                    None)
    if ecmp_arm:
        wins = {}
        for a in arm_names:
            if a == ecmp_arm:
                continue
            xa, xb = result.paired(a, ecmp_arm, "mlu")
            if xa:
                wins[a] = round(100.0 * win_rate(xa, xb), 1)
        out["win_rate_vs_ecmp_pct"] = wins

    if result.recovery:
        vals = [r["seconds_to_recover"] for r in result.recovery
                if r["seconds_to_recover"] is not None]
        out["recovery"] = {
            "n_failures": len(result.recovery),
            "recovered_pct": round(100.0 * sum(
                1 for r in result.recovery if r["recovered"]) / len(result.recovery), 1),
            "seconds": ci95(vals).as_dict() if vals else None}

    if result.fault_checks:
        ok = sum(1 for c in result.fault_checks if c["ok"])
        out["fault_injection"] = {
            "n_checks": len(result.fault_checks),
            "detected_pct": round(100.0 * ok / len(result.fault_checks), 1),
            "by_fault": _fault_breakdown(result.fault_checks)}
    return out


def _fault_breakdown(checks: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for c in checks:
        d = out.setdefault(c["fault"], {"n": 0, "ok": 0, "actions": {}})
        d["n"] += 1
        d["ok"] += int(c["ok"])
        d["actions"][c["action"]] = d["actions"].get(c["action"], 0) + 1
    for d in out.values():
        d["detected_pct"] = round(100.0 * d["ok"] / d["n"], 1)
    return out


def format_report(summary: Dict[str, Any]) -> str:
    """Rapport texte lisible en console."""
    lines = [f"Campagne : {summary['campaign']}  "
             f"({summary['duration_s']} s)", ""]
    lines.append(f"{'bras':24} {'ecart opt. (%)':>22} {'MLU':>18} "
                 f"{'latence (ms)':>16}")
    for arm, m in summary.get("arms", {}).items():
        g, mlu, lat = m.get("gap_pct", {}), m.get("mlu", {}), m.get("latency_total_ms", {})
        lines.append(
            f"{arm:24} {g.get('mean', float('nan')):8.2f} "
            f"[{g.get('ci_low', 0):6.2f},{g.get('ci_high', 0):6.2f}] "
            f"{mlu.get('mean', 0):8.3f} +- {mlu.get('ci_high', 0) - mlu.get('mean', 0):5.3f} "
            f"{lat.get('mean', 0):10.1f}")
    if summary.get("win_rate_vs_ecmp_pct"):
        lines += ["", "Taux de victoire contre ECMP (MLU, cible >= 95 %) :"]
        for a, w in summary["win_rate_vs_ecmp_pct"].items():
            lines.append(f"  {a:24} {w:5.1f} %")
    if summary.get("comparisons"):
        lines += ["", "Comparaisons appariees (Wilcoxon sur l'ecart a l'optimum) :"]
        for c in summary["comparisons"]:
            lines.append(f"  {c['verdict']}")
    if summary.get("recovery"):
        r = summary["recovery"]
        s = r.get("seconds")
        lines += ["", f"Retablissement apres panne : {r['recovered_pct']} % "
                      f"des cas" + (f", {s['mean']:.1f} s en moyenne "
                                    f"[{s['ci_low']:.1f}, {s['ci_high']:.1f}]"
                                    if s else "")]
    if summary.get("fault_injection"):
        f = summary["fault_injection"]
        lines += ["", f"Injection de fautes : {f['detected_pct']} % des fautes "
                      f"produisent la reaction attendue ({f['n_checks']} controles)"]
        for name, d in f["by_fault"].items():
            lines.append(f"  {name:18} {d['detected_pct']:5.1f} %  {d['actions']}")
    return "\n".join(lines)
