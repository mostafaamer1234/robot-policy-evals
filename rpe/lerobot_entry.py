"""Child-process entry point: seed everything, then hand over to LeRobot's training CLI.

    python -m rpe.lerobot_entry train --rpe-seed=0 --rpe-deterministic=1 -- <lerobot_train flags>

LeRobot seeds python/numpy/torch itself from ``--seed``; seeding here as well covers anything that
runs before LeRobot's own ``set_seed`` call and turns on deterministic algorithms, which LeRobot does
not do on its own (it only sets the cuDNN flag).
"""

from __future__ import annotations

import argparse
import sys

from rpe.seeding import seed_everything


def main(argv: list[str] | None = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--" not in argv:
        raise SystemExit(
            "usage: python -m rpe.lerobot_entry train --rpe-seed=N --rpe-deterministic=0|1 -- <flags>"
        )
    split = argv.index("--")
    ap = argparse.ArgumentParser(prog="rpe.lerobot_entry")
    ap.add_argument("command", choices=["train"])
    ap.add_argument("--rpe-seed", type=int, required=True)
    ap.add_argument("--rpe-deterministic", type=int, choices=[0, 1], default=1)
    ns = ap.parse_args(argv[:split])
    seed_everything(ns.rpe_seed, deterministic=bool(ns.rpe_deterministic))

    from lerobot.scripts import lerobot_train

    sys.argv = ["lerobot_train", *argv[split + 1 :]]
    lerobot_train.main()


if __name__ == "__main__":
    main()
