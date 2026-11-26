# robot-policy-evals

![CI](https://github.com/mostafaamer1234/robot-policy-evals/actions/workflows/ci.yml/badge.svg)
![LeRobot](https://img.shields.io/badge/LeRobot-0.7.0-yellow)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

**Question:** how much does imitation-learning success on a contact-rich manipulation task depend on the number of human demonstrations, and does the answer differ between **ACT** (Action Chunking Transformer) and **Diffusion Policy**?

**Setup:**
- **Task:** [PushT](https://github.com/huggingface/gym-pusht). Push a T-shaped block into a target pose. 206 human teleoperated demonstrations (`lerobot/pusht`).
- **Policies:** ACT and Diffusion Policy as implemented in [LeRobot](https://github.com/huggingface/lerobot) 0.7.0, with identical step budgets and batch sizes.
- **Data scaling:** 25, 50, 100 and 206 demonstrations as *nested* seeded subsets, so each smaller set is contained in the larger ones. That isolates the effect of quantity from the luck of which demos were drawn.
- **Evaluation:** every trained policy runs **100 simulated rollouts on fixed held-out environment seeds**. Success is reported with **95% Wilson score intervals**, which stay honest near 0% and 100%, together with the average maximum target coverage.

## Results

Laptop-scale run (`configs/data_scaling_local.yaml`): both policies trained for the same 10,000 optimizer steps at batch size 64 on an Apple M5 Max (MPS), one training seed per cell, 100 evaluation rollouts per cell.

![Success vs. demonstrations](results/scaling.png)

| Policy | Demonstrations | Success rate (95% CI) | Avg. max coverage |
|---|---|---|---|
| ACT | 25 | 0% (0%–4%) | 0.28 |
| ACT | 50 | 0% (0%–4%) | 0.32 |
| ACT | 100 | 0% (0%–4%) | 0.36 |
| ACT | 206 | 1% (0%–5%) | 0.40 |
| Diffusion | 25 | 5% (2%–11%) | 0.47 |
| Diffusion | 50 | 10% (6%–17%) | 0.63 |
| Diffusion | 100 | 24% (17%–33%) | 0.75 |
| Diffusion | 206 | 28% (20%–37%) | 0.86 |

**What it shows:**
- **Diffusion Policy improves steadily with data:** 5% at 25 demos to 28% at 206, with coverage rising from 0.47 to 0.86. Most of the gain comes by 100 demos; the 100 and 206 intervals overlap, so this run cannot separate them.
- **ACT barely succeeds at this budget.** Coverage still rises with data (0.28 to 0.40), so it is learning, but it rarely finishes the push.
- **At equal steps, Diffusion with 25 demos beats ACT with all 206.**

**Limits:**
- 10k steps is well below published training recipes, so every number here is a lower bound. ACT in particular may simply need more steps; this run does not show where it would end up.
- One training seed per cell. The intervals cover evaluation noise across 100 rollouts, not variation between training runs. `configs/data_scaling.yaml` runs three seeds per cell on a CUDA GPU.

Full numbers: [`results/summary.md`](results/summary.md), [`results/summary.json`](results/summary.json).

## Reproduce

```bash
pip install -e ".[dev]"
pytest -q tests                                                    # harness tests (no GPU needed)
python -m rpe.experiment --plan configs/smoke.yaml --device cpu    # 2-minute end-to-end smoke test
python -m rpe.experiment --plan configs/data_scaling_local.yaml --device mps   # the run above (~23 h on an M5 Max)
python -m rpe.experiment --plan configs/data_scaling.yaml          # full 3-seed study on a CUDA GPU
python -m rpe.analysis --runs runs --out results                   # table + scaling plot
```

The runner can resume: finished cells are skipped. `--only act_demos50_seed0` runs one cell, so several workers can share a GPU.

## Layout

```
rpe/experiment.py     plan -> nested demo subsets -> lerobot-train -> lerobot-eval -> result.json per cell
rpe/analysis.py       pools seeds, Wilson intervals, markdown table, scaling plot
configs/              data_scaling.yaml (full study), data_scaling_local.yaml (laptop run), smoke.yaml (CPU check)
results/              summary table, JSON and scaling plot from the laptop run
tests/                subset nesting, Wilson interval values, aggregation, CLI construction
```
