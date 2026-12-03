"""Command-line interface.

rpe validate configs/*.yaml                          # check configs, print cell hashes
rpe plan   configs/data_scaling_local_3seed.yaml     # what is done / pending under runs/
rpe run    configs/smoke.yaml --device cpu           # train + evaluate every cell (resumable)
rpe import-legacy configs/data_scaling_local.yaml    # adopt pre-0.2 runs (verifies, then converts)
rpe analyze --config configs/data_scaling_local.yaml --out results   # tables + summary.md
rpe plot results                                     # figures from the tables
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from rpe.config import Runtime, load_config
from rpe.logging_utils import configure_logging


def _cmd_validate(args: argparse.Namespace) -> int:
    for path in args.configs:
        cfg = load_config(path)
        cells = cfg.cells()
        print(
            f"{path}: OK  study={cfg.name} config_hash={cfg.config_hash()} cells={len(cells)} "
            f"({len(cfg.policies)} policies x {len(cfg.demos)} demo counts x {len(cfg.training_seeds)} seeds)"
        )
        if args.verbose:
            for c in cells:
                print(f"  {c.name:<28} train_hash={c.train_hash} eval_hash={c.eval_hash}")
    return 0


def _cmd_plan(args: argparse.Namespace) -> int:
    from rpe.runner import cell_status

    cfg = load_config(args.config)
    counts: dict[str, int] = {}
    for c in cfg.cells():
        status = cell_status(c, args.runs)
        counts[status] = counts.get(status, 0) + 1
        print(f"{c.name:<28} {c.policy.steps:>7} steps  {status}")
    print(json.dumps(counts))
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    from rpe.runner import run_study, select_cells

    cfg = load_config(args.config)
    runtime = Runtime(device=args.device, num_workers=args.num_workers, dataset_root=args.dataset_root)
    if args.dry_run:
        from rpe.evaluation.evaluate import eval_command
        from rpe.training import final_checkpoint, train_command

        for c in select_cells(cfg, args.only):
            d = args.runs / c.name
            print(" ".join(train_command(c, d / "train", runtime, resume=False)))
            print(
                " ".join(eval_command(c, final_checkpoint(d / "train", c.policy.steps), d / "eval", runtime))
            )
        return 0
    configure_logging(args.runs / "rpe.log.jsonl")
    results = run_study(cfg, args.runs, runtime, only=args.only)
    for r in results:
        print(
            f"{r['cell']}: {r['n_success']}/{r['n_episodes']} successes, "
            f"mean max coverage {r['mean_max_coverage']:.3f}, mean max scaled reward {r['mean_max_scaled_reward']:.3f}"
        )
    return 0


def _cmd_import_legacy(args: argparse.Namespace) -> int:
    from rpe.legacy import import_legacy

    configure_logging(args.runs / "rpe.log.jsonl")
    imported = import_legacy(load_config(args.config), args.runs)
    print(f"imported {len(imported)} legacy run(s)")
    return 0


def _cmd_analyze(args: argparse.Namespace) -> int:
    from rpe.analysis import collect_episodes
    from rpe.reporting import write_results

    configure_logging()
    cfg = load_config(args.config) if args.config else None
    episodes = collect_episodes(args.runs, cfg)
    tables = write_results(
        episodes,
        args.out,
        study=cfg.name if cfg else "all-runs",
        primary=cfg.primary_comparison if cfg else None,
        n_boot=args.n_boot,
        rng_seed=args.rng_seed,
        extra_meta={
            "config": str(args.config) if args.config else None,
            "config_hash": cfg.config_hash() if cfg else None,
            "runs_dir": str(args.runs),
        },
    )
    print((args.out / "summary.md").read_text())
    print(f"wrote {', '.join(f'{k}.csv/.parquet ({len(v)} rows)' for k, v in tables.items())} to {args.out}")
    return 0


def _cmd_plot(args: argparse.Namespace) -> int:
    from rpe.reporting import plot_results

    for p in plot_results(args.results):
        print(p)
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="rpe", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="command", required=True)

    p = sub.add_parser("validate", help="validate config files")
    p.add_argument("configs", nargs="+", type=Path)
    p.add_argument("-v", "--verbose", action="store_true")
    p.set_defaults(func=_cmd_validate)

    p = sub.add_parser("plan", help="show the status of every cell")
    p.add_argument("config", type=Path)
    p.add_argument("--runs", type=Path, default=Path("runs"))
    p.set_defaults(func=_cmd_plan)

    p = sub.add_parser("run", help="train and evaluate cells (resumable)")
    p.add_argument("config", type=Path)
    p.add_argument("--runs", type=Path, default=Path("runs"))
    p.add_argument("--device", default="cuda", help="cuda | mps | cpu")
    p.add_argument("--only", action="append", help="run one cell by name (repeatable); for parallel workers")
    p.add_argument("--dry-run", action="store_true", help="print the commands without running them")
    p.add_argument(
        "--num-workers", type=int, help="LeRobot dataloader workers (0 = load in the main process)"
    )
    p.add_argument("--dataset-root", type=Path, help="local dataset directory (for offline machines)")
    p.set_defaults(func=_cmd_run)

    p = sub.add_parser("import-legacy", help="verify and convert runs made by the pre-0.2 harness")
    p.add_argument("config", type=Path)
    p.add_argument("--runs", type=Path, default=Path("runs"))
    p.set_defaults(func=_cmd_import_legacy)

    p = sub.add_parser("analyze", help="aggregate runs into tidy tables and summary.md")
    p.add_argument("--config", type=Path, help="restrict to cells of this study (recommended)")
    p.add_argument("--runs", type=Path, default=Path("runs"))
    p.add_argument("--out", type=Path, default=Path("results"))
    p.add_argument("--n-boot", type=int, default=10_000)
    p.add_argument("--rng-seed", type=int, default=0)
    p.set_defaults(func=_cmd_analyze)

    p = sub.add_parser("plot", help="draw figures from result tables")
    p.add_argument("results", type=Path, nargs="?", default=Path("results"))
    p.set_defaults(func=_cmd_plot)
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
