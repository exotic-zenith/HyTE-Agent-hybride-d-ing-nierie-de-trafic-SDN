"""Interface en ligne de commande de HyTE.

Responsable : T1.

    hyte topologies                      liste les topologies disponibles
    hyte optimum  --topology abilene     calcule l'optimum PL de reference
    hyte train    --config c.yaml        entraine une politique
    hyte eval     --campaign c.yaml      lance une campagne d'evaluation
    hyte run      --backend sim|ryu      fait tourner l'agent
    hyte demo                            demonstration de bout en bout
    hyte figures  --results d            regenere les figures

Tout passe par ici : une campagne se relance a l'identique avec une seule
commande, ce qu'exige la reproductibilite (EF-21).
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from typing import Any, Dict, List, Optional, Sequence

import numpy as np


# =====================================================================
#  Utilitaires
# =====================================================================


def set_all_seeds(seed: int) -> None:
    """Fixe toutes les graines : Python, NumPy et PyTorch (ENF-11)."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.use_deterministic_algorithms(False)
    except ImportError:
        pass


def load_yaml(path: str) -> Dict[str, Any]:
    import yaml
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def _print_header(title: str) -> None:
    print()
    print("=" * 72)
    print(title)
    print("=" * 72)


# =====================================================================
#  Commandes
# =====================================================================


def cmd_topologies(args: argparse.Namespace) -> int:
    from .m1_testbed.topology import BUILTIN, builtin, validate
    from .m3_decision.paths import PathCatalog

    print(f"{'nom':18} {'noeuds':>7} {'liens':>6} {'couples':>8}  description")
    for name, desc in BUILTIN.items():
        t = builtin(name)
        errs = validate(t)
        cat = PathCatalog(t, k=4) if args.detail else None
        pairs = len(cat) if cat else t.n_nodes * (t.n_nodes - 1)
        flag = "" if not errs else f"  !! {errs[0]}"
        print(f"{name:18} {t.n_nodes:7d} {t.n_links:6d} {pairs:8d}  {desc}{flag}")
    print("\nNoms parametriques : synth-waxN-sS, synth-ringN-cC, synth-gridRxC")
    return 0


def cmd_optimum(args: argparse.Namespace) -> int:
    from .m1_testbed.topology import builtin, load_any
    from .m1_testbed.traffic import gravity
    from .m3_decision.baselines import optimum_mlu
    from .m4_verification.lp_optimum import (solve_mcf_optimum,
                                             solve_mcf_optimum_pulp)

    try:
        topo = builtin(args.topology)
    except KeyError:
        topo = load_any(args.topology)
    tm = gravity(topo, seed=args.seed, target_load=args.load)
    dem = dict(tm.demands)

    r = solve_mcf_optimum(topo, dem)
    print(f"topologie    : {topo.topology_id} "
          f"({topo.n_nodes} noeuds, {topo.n_links} liens orientes)")
    print(f"matrice      : gravitaire, graine {args.seed}, charge {args.load}")
    print(f"MLU optimale : {r.objective:.6f}   ({r.solve_ms:.0f} ms, HiGHS)")

    if args.cross_check:
        try:
            r2 = solve_mcf_optimum_pulp(topo, dem)
            delta = abs(r2.objective - r.objective)
            status = "concordant" if delta < 1e-6 else f"ECART {delta:.2e}"
            print(f"controle CBC : {r2.objective:.6f}   "
                  f"({r2.solve_ms:.0f} ms) -> {status}")
        except ImportError as exc:
            print(f"controle CBC : ignore ({exc})")
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    from .m1_testbed.topology import builtin, load_any
    from .m3_decision.env import EnvConfig, TEEnv
    from .m3_decision.gnn import TEGNN, TEMLP
    from .m3_decision.policy import save_model
    from .m3_decision.ppo import PPOConfig, PPOTrainer, evaluate_policy
    from .m3_decision.pretrain import (PretrainConfig, build_samples,
                                       pretrain)

    cfg = load_yaml(args.config) if args.config else {}
    seed = args.seed if args.seed is not None else cfg.get("seed", 0)
    set_all_seeds(seed)

    names = cfg.get("train_topologies", ["abilene"])
    test_names = cfg.get("test_topologies", [])
    kind = args.kind or cfg.get("kind", "gnn")

    def load(n):
        try:
            return builtin(n)
        except KeyError:
            return load_any(n)

    topos = [load(n) for n in names]
    env_cfg = EnvConfig(
        episode_length=cfg.get("episode_length", 12),
        k_paths=cfg.get("k_paths", 4),
        series_per_topology=cfg.get("series_per_topology", 8),
        target_loads=tuple(cfg.get("target_loads", [0.3, 0.5, 0.7, 0.9])),
        fail_prob=cfg.get("fail_prob", 0.1),
        alpha_churn=cfg.get("alpha_churn", 0.5))
    env = TEEnv(topos, env_cfg, seed=seed)

    _print_header(f"Entrainement {kind.upper()} "
                  f"({len(topos)} topologies, graine {seed})")
    t0 = time.perf_counter()
    n_opt = env.precompute_optima()
    print(f"optima de reference : {n_opt} resolus en "
          f"{time.perf_counter() - t0:.0f} s")

    if kind == "gnn":
        model = TEGNN(hidden=cfg.get("hidden", 64),
                      layers=cfg.get("layers", 6))
    else:
        if len(topos) != 1:
            print("ERREUR : la variante a perceptron ne gere qu'une topologie "
                  "a la fois (c'est precisement la limite que l'ablation "
                  "doit montrer).", file=sys.stderr)
            return 2
        model = TEMLP(n_nodes=topos[0].n_nodes, n_links=topos[0].n_links,
                      hidden=cfg.get("hidden", 256))
    print(f"modele : {model.n_parameters()} parametres")

    # ---- etape 1 : pre-entrainement differentiable ---------------------
    if cfg.get("pretrain", True) and not args.skip_pretrain:
        samples = build_samples(env)
        print(f"\npre-entrainement sur {len(samples)} echantillons")
        pcfg = PretrainConfig(epochs=cfg.get("pretrain_epochs", 60),
                              lr=cfg.get("pretrain_lr", 1e-3),
                              batch_size=cfg.get("pretrain_batch", 16))
        pretrain(model, samples, pcfg, seed=seed,
                 on_log=lambda r: print(
                     f"  epoque {r['epoch']:3d} | perte {r['loss']:.4f} "
                     f"| ecart {r['gap']:6.2f} % | {r['elapsed_s']:.0f} s")
                 if r["epoch"] % max(1, pcfg.epochs // 10) == 0 else None)

    # ---- etape 2 : affinage PPO ----------------------------------------
    steps = cfg.get("ppo_steps", 0) if args.ppo_steps is None else args.ppo_steps
    if steps:
        print(f"\naffinage PPO sur {steps} pas")
        trainer = PPOTrainer(
            model, env,
            PPOConfig(total_steps=steps,
                      steps_per_update=cfg.get("ppo_steps_per_update", 512),
                      batch_size=cfg.get("ppo_batch", 128),
                      epochs=cfg.get("ppo_epochs", 6),
                      lr=cfg.get("ppo_lr", 1e-4)),
            seed=seed,
            on_log=lambda r: print(
                f"  {r['steps']:7d} pas | ecart {r['mean_gap']:6.2f} % "
                f"| churn {r['mean_churn']:.3f} | KL {r['kl']:+.4f} "
                f"| {r['elapsed_s']:.0f} s"))
        trainer.train()

    # ---- evaluation ------------------------------------------------------
    eval_idx = list(range(len(env.pool)))
    metrics = evaluate_policy(model, env, min(len(eval_idx), 12),
                              episode_indices=eval_idx)
    print(f"\necart a l'optimum sur les topologies vues : {metrics['gap']:.2f} %")

    if test_names:
        gaps = []
        for n in test_names:
            e = TEEnv([load(n)], env_cfg, seed=seed + 1000)
            e.precompute_optima()
            g = evaluate_policy(model, e, len(e.pool),
                                episode_indices=list(range(len(e.pool))))["gap"]
            gaps.append(g)
            print(f"  topologie non vue {n:18} : {g:6.2f} %")
        metrics["gap_unseen"] = float(np.mean(gaps))
        print(f"ecart moyen sur les topologies non vues  : "
              f"{metrics['gap_unseen']:.2f} %")

    # ---- enregistrement ---------------------------------------------------
    model_id = args.model_id or cfg.get("model_id", f"{kind}-s{seed}")
    card = save_model(model, args.model_dir, model_id, seed, names,
                      {k: float(v) for k, v in metrics.items()})
    print(f"\nmodele enregistre : {args.model_dir}/{model_id}.pt")
    print(f"empreinte SHA-256 : {card.sha256[:16]}...")
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    from .m9_evaluation.campaign import (CampaignRunner, CampaignSpec,
                                         aggregate, format_report)

    spec = CampaignSpec.from_yaml(args.campaign)
    if args.model_id:
        spec.model_id = args.model_id
    if args.seeds:
        spec.seeds = [int(s) for s in args.seeds.split(",")]
    if args.cycles:
        spec.cycles = args.cycles
    set_all_seeds(spec.seeds[0] if spec.seeds else 0)

    _print_header(f"Campagne : {spec.name}")
    print(f"topologies {spec.topologies} | graines {spec.seeds} "
          f"| charges {spec.target_loads} | {spec.cycles} cycles")
    print(f"bras : {[a.name for a in spec.arms]}\n")

    result = CampaignRunner(spec, verbose=not args.quiet).run()
    directory = result.save(args.out)
    summary = aggregate(result)
    with open(os.path.join(directory, "summary.json"), "w",
              encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    report = format_report(summary)
    print()
    print(report)
    with open(os.path.join(directory, "report.txt"), "w",
              encoding="utf-8") as f:
        f.write(report + "\n")
    print(f"\nresultats dans {directory}/")

    if not args.no_figures:
        try:
            from .m9_evaluation.figures import make_all
            paths = make_all(result, directory)
            print(f"figures : {', '.join(os.path.basename(p) for p in paths)}")
        except Exception as exc:                      # noqa: BLE001
            print(f"figures non generees : {exc}")
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    from .m1_testbed.topology import builtin, load_any
    from .m1_testbed.traffic import temporal_series
    from .m8_orchestrator.agent import AgentConfig, HybridAgent, Mode

    set_all_seeds(args.seed)
    mode = Mode(args.mode)

    if args.backend == "ryu":
        from .m6_execution.ryu_backend import RyuBackend
        backend = RyuBackend(base_url=args.controller,
                             token=os.environ.get("HYTE_API_TOKEN", ""))
        topo = backend.get_topology()
        print(f"controleur : {len(topo.nodes)} commutateurs, "
              f"{len(topo.active_links())} liens actifs")
        series = None
    else:
        from .m6_execution.backend import SimBackend
        try:
            topo = builtin(args.topology)
        except KeyError:
            topo = load_any(args.topology)
        series = temporal_series(topo, seed=args.seed, length=args.cycles,
                                 target_load=args.load)
        backend = SimBackend(topo, dict(series[0].demands))

    policy = None
    if mode in (Mode.HYBRID, Mode.AI_ONLY):
        from .m3_decision.paths import PathCatalog
        from .m3_decision.policy import load_model, make_policy
        model, card = load_model(args.model_dir, args.model_id)
        policy = make_policy(model, PathCatalog(topo, k=args.k), card)
        print(f"politique : {card.model_id} ({card.kind}, "
              f"{card.n_parameters} parametres)")

    cfg = AgentConfig(mode=mode, period_s=args.period, k_paths=args.k)
    clock = (lambda: backend.now) if args.backend == "sim" else None
    agent = HybridAgent(backend, cfg, policy=policy, clock=clock)
    agent.start()

    _print_header(f"Agent HyTE en mode {mode.value}")
    print(f"{'cycle':>5} {'action':10} {'raisons':12} {'MLU':>7} {'churn':>7} "
          f"{'conf':>5} {'latence':>9}")
    for i in range(args.cycles):
        if series is not None:
            backend.set_demands(dict(series[i % len(series)].demands))
            backend.advance(args.period)
        else:
            time.sleep(args.period)
        r = agent.run_cycle()
        print(f"{r.cycle:5d} {r.action.value:10} {','.join(r.reasons):12} "
              f"{(r.mlu_after or 0):7.3f} {r.churn:7.3f} "
              f"{(r.confidence or 0):5.2f} "
              f"{r.latencies_ms.get('total', 0):7.0f} ms")

    print()
    for k, v in agent.summary().items():
        print(f"  {k:20} {v}")
    backend.close()
    return 0


def cmd_demo(args: argparse.Namespace) -> int:
    """Demonstration de bout en bout, sans rien installer de plus."""
    from .m1_testbed.topology import builtin
    from .m1_testbed.traffic import temporal_series
    from .m3_decision.baselines import optimum_mlu
    from .m3_decision.env import EnvConfig, TEEnv
    from .m3_decision.gnn import TEGNN
    from .m3_decision.paths import PathCatalog
    from .m3_decision.policy import GNNPolicy
    from .m3_decision.pretrain import (PretrainConfig, build_samples,
                                       pretrain)
    from .m6_execution.backend import SimBackend
    from .m8_orchestrator.agent import AgentConfig, HybridAgent, Mode

    set_all_seeds(args.seed)
    topo = builtin(args.topology)

    _print_header(f"Demonstration HyTE sur {topo.topology_id}")
    print(f"{topo.n_nodes} noeuds, {topo.n_links} liens orientes\n")

    print("1. entrainement rapide de la politique sur graphe")
    env = TEEnv([topo], EnvConfig(episode_length=10, series_per_topology=6,
                                  fail_prob=0.0), seed=args.seed)
    env.precompute_optima()
    model = TEGNN(hidden=64, layers=args.layers)
    samples = build_samples(env)
    pretrain(model, samples, PretrainConfig(epochs=args.epochs,
                                            batch_size=16), seed=args.seed)
    print(f"   {len(samples)} echantillons, {args.epochs} epoques\n")

    print("2. comparaison des trois bras sur la meme sequence de trafic")
    series = temporal_series(topo, seed=args.seed + 77, length=args.cycles,
                             target_load=0.75)
    optima = [optimum_mlu(topo, dict(tm.demands)) for tm in series]
    results: Dict[str, List[float]] = {}

    for label, mode in (("classique (ECMP)", Mode.ECMP),
                        ("IA seule", Mode.AI_ONLY),
                        ("hybride", Mode.HYBRID)):
        backend = SimBackend(topo, dict(series[0].demands))
        catalog = PathCatalog(topo, k=4)
        policy = (GNNPolicy(model, catalog)
                  if mode in (Mode.AI_ONLY, Mode.HYBRID) else None)
        agent = HybridAgent(backend, AgentConfig(mode=mode, period_s=5.0),
                            policy=policy, clock=lambda b=backend: b.now)
        agent.start()
        gaps = []
        for i, tm in enumerate(series):
            backend.set_demands(dict(tm.demands))
            backend.advance(5.0)
            agent.run_cycle()
            opt = optima[i]
            gaps.append(100.0 * (backend.measured_mlu() - opt) / opt
                        if opt else float("nan"))
        results[label] = gaps
        print(f"   {label:18} ecart moyen a l'optimum : "
              f"{np.nanmean(gaps):6.2f} %")

    print("\n3. test du garde-fou : injection d'une proposition corrompue")
    from .m9_evaluation.faults import FaultyPolicy
    backend = SimBackend(topo, dict(series[0].demands))
    catalog = PathCatalog(topo, k=4)
    policy = FaultyPolicy(GNNPolicy(model, catalog), "inject_nan",
                          every=4, start_cycle=2)
    agent = HybridAgent(backend, AgentConfig(mode=Mode.HYBRID, period_s=5.0),
                        policy=policy, clock=lambda: backend.now)
    agent.start()
    actions = []
    for tm in series[:8]:
        backend.set_demands(dict(tm.demands))
        backend.advance(5.0)
        actions.append(agent.run_cycle())
    for r in actions:
        mark = "  <- faute injectee" if "V1" in r.reasons else ""
        print(f"   cycle {r.cycle}: {r.action.value:9} "
              f"({','.join(r.reasons)}){mark}")
    n_fallback = sum(1 for r in actions if r.action.value == "FALLBACK")
    print(f"   {policy.n_injected} fautes injectees, "
          f"{n_fallback} replis declenches")

    print("\n4. test de panne de lien")
    backend = SimBackend(topo, dict(series[0].demands))
    agent = HybridAgent(backend, AgentConfig(mode=Mode.HYBRID, period_s=5.0),
                        policy=GNNPolicy(model, PathCatalog(topo, k=4)),
                        clock=lambda: backend.now)
    agent.start()
    for i, tm in enumerate(series[:8]):
        backend.set_demands(dict(tm.demands))
        backend.advance(5.0)
        if i == 3:
            backend.fail_link("ATLA", "IPLS") if topo.topology_id == "abilene" \
                else backend.fail_link(*[l.key for l in topo.links][0])
            print("   >>> panne de lien")
        r = agent.run_cycle()
        opt = optimum_mlu(backend.get_topology(), dict(tm.demands))
        gap = 100.0 * (backend.measured_mlu() - opt) / opt if opt else 0.0
        print(f"   cycle {r.cycle}: {r.action.value:9} MLU "
              f"{backend.measured_mlu():.3f} ecart {gap:5.1f} % "
              f"liens actifs {len(backend.get_topology().active_links())}")

    print("\nDemonstration terminee.")
    return 0


def cmd_figures(args: argparse.Namespace) -> int:
    from .m9_evaluation.figures import make_all_from_csv
    paths = make_all_from_csv(args.results)
    print(f"{len(paths)} figures generees dans {args.results}/")
    for p in paths:
        print(f"  {os.path.basename(p)}")
    return 0


# =====================================================================
#  Analyseur d'arguments
# =====================================================================


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="hyte",
        description="HyTE : agent hybride d'ingenierie de trafic SDN")
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("topologies", help="liste les topologies disponibles")
    s.add_argument("--detail", action="store_true")
    s.set_defaults(func=cmd_topologies)

    s = sub.add_parser("optimum", help="calcule l'optimum PL de reference")
    s.add_argument("--topology", default="abilene")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--load", type=float, default=0.7)
    s.add_argument("--cross-check", action="store_true",
                   help="verifie l'optimum avec un second solveur (CBC)")
    s.set_defaults(func=cmd_optimum)

    s = sub.add_parser("train", help="entraine une politique")
    s.add_argument("--config", help="fichier YAML d'entrainement")
    s.add_argument("--kind", choices=["gnn", "mlp"])
    s.add_argument("--seed", type=int)
    s.add_argument("--model-dir", default="data/models")
    s.add_argument("--model-id")
    s.add_argument("--ppo-steps", type=int)
    s.add_argument("--skip-pretrain", action="store_true")
    s.set_defaults(func=cmd_train)

    s = sub.add_parser("eval", help="lance une campagne d'evaluation")
    s.add_argument("--campaign", required=True)
    s.add_argument("--model-id")
    s.add_argument("--seeds", help="liste separee par des virgules")
    s.add_argument("--cycles", type=int)
    s.add_argument("--out")
    s.add_argument("--quiet", action="store_true")
    s.add_argument("--no-figures", action="store_true")
    s.set_defaults(func=cmd_eval)

    s = sub.add_parser("run", help="fait tourner l'agent")
    s.add_argument("--backend", choices=["sim", "ryu"], default="sim")
    s.add_argument("--mode", default="hybride",
                   choices=["hybride", "ia_seule", "ecmp", "spf", "oracle"])
    s.add_argument("--topology", default="abilene")
    s.add_argument("--controller", default="http://127.0.0.1:8080/hyte/v1")
    s.add_argument("--model-dir", default="data/models")
    s.add_argument("--model-id", default="gnn-s0")
    s.add_argument("--cycles", type=int, default=20)
    s.add_argument("--period", type=float, default=5.0)
    s.add_argument("--load", type=float, default=0.7)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("-k", type=int, default=4, help="chemins candidats par couple")
    s.set_defaults(func=cmd_run)

    s = sub.add_parser("demo", help="demonstration de bout en bout")
    s.add_argument("--topology", default="abilene")
    s.add_argument("--cycles", type=int, default=10)
    s.add_argument("--epochs", type=int, default=40)
    s.add_argument("--layers", type=int, default=6)
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(func=cmd_demo)

    s = sub.add_parser("figures", help="regenere les figures d'une campagne")
    s.add_argument("--results", required=True)
    s.set_defaults(func=cmd_figures)
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except KeyboardInterrupt:
        print("\ninterrompu", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
