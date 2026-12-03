"""Child-process evaluator: load a LeRobot checkpoint and roll it out in instrumented PushT.

    python -m rpe.evaluation.rollout --checkpoint DIR --out DIR --device mps \
        --episodes 100 --env-seed 100000 --batch-size 25 --max-steps 300 --videos 10 --deterministic 1

This mirrors ``lerobot.scripts.lerobot_eval.eval_main`` (same policy/processor construction and the
same seeding: torch/numpy/python seeded with the first environment seed, episode i reset with
``env_seed + i``), with two differences: environments are synchronous so the coverage wrapper is
active, and the raw per-episode records (including the wrapper's metrics) are written to
``raw_episodes.json`` instead of being reduced to aggregates.
"""

from __future__ import annotations

import argparse
import json
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any

from rpe.seeding import seed_everything

RAW_FILE = "raw_episodes.json"


def run(args: argparse.Namespace) -> dict[str, Any]:
    from rpe.evaluation.wrappers import install_coverage_instrumentation

    seed_report = seed_everything(args.env_seed, deterministic=bool(args.deterministic))
    install_coverage_instrumentation()

    import torch
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.envs import close_envs, make_env, make_env_pre_post_processors
    from lerobot.envs.configs import PushtEnvConfig
    from lerobot.policies import make_policy, make_pre_post_processors
    from lerobot.scripts.lerobot_eval import eval_policy
    from lerobot.utils.device_utils import get_safe_torch_device

    checkpoint = Path(args.checkpoint)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = get_safe_torch_device(args.device, log=True)

    env_cfg = PushtEnvConfig(episode_length=args.max_steps)
    policy_cfg = PreTrainedConfig.from_pretrained(checkpoint)
    policy_cfg.pretrained_path = checkpoint
    policy_cfg.device = args.device

    envs = make_env(env_cfg, n_envs=min(args.batch_size, args.episodes), use_async_envs=False)
    env = next(iter(next(iter(envs.values())).values()))
    env_pre, env_post = make_env_pre_post_processors(env_cfg=env_cfg, policy_cfg=policy_cfg)
    policy = make_policy(cfg=policy_cfg, env_cfg=env_cfg, rename_map={})
    policy.eval()
    pre, post = make_pre_post_processors(
        policy_cfg=policy_cfg,
        pretrained_path=str(checkpoint),
        preprocessor_overrides={
            "device_processor": {"device": str(policy.config.device)},
            "rename_observations_processor": {"rename_map": {}},
        },
    )
    t0 = time.monotonic()
    amp = torch.autocast(device_type=device.type) if getattr(policy_cfg, "use_amp", False) else nullcontext()
    with torch.no_grad(), amp:
        info = eval_policy(
            env=env,
            policy=policy,
            env_preprocessor=env_pre,
            env_postprocessor=env_post,
            preprocessor=pre,
            postprocessor=post,
            n_episodes=args.episodes,
            max_episodes_rendered=args.videos,
            videos_dir=out / "videos" if args.videos else None,
            return_episode_data=False,
            start_seed=args.env_seed,
        )
    close_envs(envs)
    payload = {
        "checkpoint": str(checkpoint),
        "device": str(device),
        "seconds": round(time.monotonic() - t0, 2),
        "seed_report": seed_report.to_dict(),
        "per_episode": info["per_episode"],
        "lerobot_aggregated": info.get("aggregated"),
        "video_paths": info.get("video_paths", []),
    }
    (out / RAW_FILE).write_text(json.dumps(payload, indent=2, default=float))
    return payload


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(prog="rpe.evaluation.rollout")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--episodes", type=int, required=True)
    ap.add_argument("--env-seed", type=int, required=True)
    ap.add_argument("--batch-size", type=int, default=25)
    ap.add_argument("--max-steps", type=int, default=300)
    ap.add_argument("--videos", type=int, default=0)
    ap.add_argument("--deterministic", type=int, choices=[0, 1], default=1)
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    run(parse_args(argv))


if __name__ == "__main__":
    main()
