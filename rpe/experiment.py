"""Data-scaling study: how does task success grow with the number of demonstrations?

For each (policy, demonstrations) cell this trains a LeRobot policy on a fixed,
seeded subset of PushT demonstrations, then evaluates the final checkpoint in
simulation on held-out seeds. Every cell is resumable: finished runs are skipped.

    python -m rpe.experiment --plan configs/data_scaling.yaml            # full study (GPU)
    python -m rpe.experiment --plan configs/smoke.yaml --device cpu      # 2-minute smoke test
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import yaml

TOTAL_PUSHT_EPISODES = 206


@dataclass(frozen=True)
class Cell:
    policy: str
    demos: int
    steps: int
    batch_size: int
    seed: int

    @property
    def name(self) -> str:
        return f"{self.policy}_demos{self.demos}_seed{self.seed}"


def demo_subset(n: int, seed: int = 0, total: int = TOTAL_PUSHT_EPISODES) -> list[int]:
    """A fixed random subset of episode indices; smaller subsets are prefixes of larger ones (nested)."""
    order = list(range(total))
    random.Random(seed).shuffle(order)
    return sorted(order[:n])


def load_plan(path: Path) -> tuple[list[Cell], dict]:
    plan = yaml.safe_load(path.read_text())
    cells = [
        Cell(policy=p["type"], demos=n, steps=p["steps"], batch_size=p["batch_size"], seed=s)
        for p in plan["policies"]
        for n in plan["demos"]
        for s in plan.get("seeds", [0])
    ]
    return cells, plan


def train_cmd(cell: Cell, out: Path, device: str, dataset: str) -> list[str]:
    return [
        sys.executable, "-m", "lerobot.scripts.lerobot_train",
        f"--policy.type={cell.policy}", f"--policy.device={device}", "--policy.push_to_hub=false",
        f"--dataset.repo_id={dataset}", f"--dataset.episodes={demo_subset(cell.demos)}",
        f"--steps={cell.steps}", f"--batch_size={cell.batch_size}", f"--save_freq={cell.steps}",
        "--log_freq=500", f"--seed={cell.seed}", f"--output_dir={out}", "--trackio.enable=false",
    ]


def eval_cmd(checkpoint: Path, out: Path, device: str, n_episodes: int, eval_seed: int) -> list[str]:
    return [
        sys.executable, "-m", "lerobot.scripts.lerobot_eval",
        f"--policy.path={checkpoint}", f"--policy.device={device}", "--env.type=pusht",
        f"--eval.n_episodes={n_episodes}", f"--eval.batch_size={min(n_episodes, 25)}",
        f"--seed={eval_seed}", f"--output_dir={out}",
    ]


def run_cell(cell: Cell, plan: dict, runs: Path, device: str) -> dict:
    cell_dir = runs / cell.name
    result_file = cell_dir / "result.json"
    if result_file.exists():
        return json.loads(result_file.read_text())
    train_dir = cell_dir / "train"
    checkpoint = train_dir / "checkpoints" / f"{cell.steps:06d}" / "pretrained_model"
    if not checkpoint.exists():
        subprocess.run(train_cmd(cell, train_dir, device, plan["dataset"]), check=True)
    eval_dir = cell_dir / "eval"
    subprocess.run(eval_cmd(checkpoint, eval_dir, device, plan["eval_episodes"], plan["eval_seed"]), check=True)
    overall = json.loads((eval_dir / "eval_info.json").read_text())["overall"]
    result = {
        "policy": cell.policy, "demos": cell.demos, "seed": cell.seed, "steps": cell.steps,
        "n_episodes": overall["n_episodes"], "n_success": overall["n_success"],
        "pc_success": overall["pc_success"], "avg_max_reward": overall["avg_max_reward"],
    }
    result_file.write_text(json.dumps(result, indent=2))
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", type=Path, default=Path("configs/data_scaling.yaml"))
    ap.add_argument("--runs", type=Path, default=Path("runs"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--only", help="run a single cell by name, e.g. act_demos50_seed0 (for parallel workers)")
    args = ap.parse_args()
    cells, plan = load_plan(args.plan)
    if args.only:
        cells = [c for c in cells if c.name == args.only]
    for cell in cells:
        r = run_cell(cell, plan, args.runs, args.device)
        print(f"{cell.name}: {r['n_success']}/{r['n_episodes']} successes", flush=True)


if __name__ == "__main__":
    main()
