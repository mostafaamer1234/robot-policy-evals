# Upgrade to 0.2: what changed, why, and how to explain it

Version 0.1 was a 200-line harness that trained and evaluated eight models and drew a plot. It worked, and its headline numbers stand. Version 0.2 makes it something you can defend line by line: every number traceable to a config, a commit and a seed, the metrics named for what they are, and the statistics matched to the actual sources of noise.

## 1. What changed and why

| Problem in 0.1 | Change in 0.2 | Where |
|---|---|---|
| README said `data_scaling.yaml` runs three seeds per cell; the file ran one. | Configs say what they do. `data_scaling_local.yaml` is the measured one-seed run. `data_scaling_local_3seed.yaml` and `data_scaling.yaml` run three seeds. A test pins this. | `configs/`, `tests/test_config.py` |
| "Avg. max coverage" was gym-pusht's reward, `clip(coverage / 0.95, 0, 1)`. 0.86 meant 81.7% coverage, not 86%. | Three separately named per-episode metrics: `success`, `max_coverage`, `max_scaled_reward`. A regression test checks the definitions against the simulator. | `rpe/metrics.py`, `tests/test_metrics.py` |
| LeRobot's eval logs only the clipped reward, so raw coverage was never measured. | The evaluator wraps PushT so the true per-episode max coverage reaches LeRobot's metrics. For old runs, coverage is recovered exactly for failures and marked *censored* (known only to exceed 0.95) for successes. | `rpe/evaluation/` |
| Only 7 aggregate numbers per run were kept. Paired tests needed gitignored raw files. | One tidy row per rollout (env seed, success, coverage, reward, steps), as CSV and Parquet. | `results/episodes.*` |
| Pooled episodes across seeds into one Wilson interval, which treats correlated episodes as independent. | Per-seed rates, between-seed SD and range, a t-interval across seeds, and a hierarchical bootstrap (seeds, then start states). Pooled Wilson is kept only as a labelled reference. | `rpe/stats.py`, `rpe/analysis.py` |
| No significance tests. Overlapping intervals were used informally. | A pre-specified family of 12 comparisons. Each gets an exact paired McNemar test (or Fisher when not paired), a Newcombe or bootstrap CI, and a Holm adjustment across the family. | `results/comparisons.*` |
| Resume trusted file existence. Changing a config and re-running silently reused old results. Partial checkpoints could be accepted. | `train_hash` and `eval_hash` per cell. Progress files are written atomically and checked against the hashes. A stale cell raises an error. Training checkpoints every N steps and resumes with LeRobot's `--resume`. | `rpe/config.py`, `rpe/training.py`, `rpe/runner.py` |
| Nothing recorded what produced a number. | `manifest.json` per cell: git SHA and dirty flag, config hash, package versions, device, all seeds, timing and status per session. | `rpe/manifest.py` |
| Seeds were passed to LeRobot only. | One `seed_everything` (python, numpy, torch, cuDNN, deterministic algorithms), plus `PYTHONHASHSEED` and `CUBLAS_WORKSPACE_CONFIG` set in child processes. Fixed env reset seeds. The smoke test checks that interrupted-then-resumed training reproduces the uninterrupted model on CPU. | `rpe/seeding.py`, `tests/test_smoke.py` |
| Untyped dicts from YAML, `print`, two scripts. | Pydantic config with validation, typed modules (mypy clean), JSON-lines structured logging, one `rpe` CLI. Data, training, evaluation, stats and reporting are separate modules. | `rpe/` |
| 5 tests. CI never imported LeRobot. | 101 tests: stats against SciPy/statsmodels values, metric definitions against gym-pusht, config validation, seeding, orchestration with fake runners, and a real end-to-end smoke test (skips with a reason when LeRobot or the dataset is missing). CI runs lint, types and tests on Python 3.12 and 3.13. | `tests/`, `.github/workflows/ci.yml`, `Makefile` |

**What did not change:** the measured results. The eight models, their 100 rollouts each, and the success counts (ACT 0/0/0/1, Diffusion 5/10/24/28) are the same. They were adopted with `rpe import-legacy`, which first checks each checkpoint's saved training config against the study config: dataset, the exact 25/50/100/206 episode indices, policy, steps, batch size and seed. They are still labelled single-seed everywhere.

**Decisions worth knowing:**
- *Same demos for every training seed* (`vary_subset_with_seed: false`). The spread across seeds then measures training noise only: initialization, batch order, diffusion noise. Setting it to `true` also adds "which demos you drew" noise. Both are defensible. This one isolates one source of noise at a time.
- *Comparison family is fixed in code.* It covers adjacent data sizes, largest vs smallest, and ACT vs Diffusion at each size. The primary comparison (Diffusion, 25 vs 206) is declared in the config. That way the Holm correction can't be gamed by choosing comparisons after seeing the data.
- *LeRobot stays a dependency, not a fork.* Training still goes through LeRobot's CLI, in a child process. The evaluator calls LeRobot's own `eval_policy` with an instrumented environment. On an ACT checkpoint it reproduced the original per-episode rewards to within 1e-4 (CPU now vs MPS then).

## 2. The statistics in plain English

### What one number means
"Diffusion, 206 demos: 28% (95% CI 20–37%)" means this. Out of 100 fixed starting positions, the trained model pushed the block past 95% overlap in 28. If we could test it on endless fresh starting positions, its true success rate is plausibly anywhere from 20% to 37%.

### Wilson interval
For `s` successes in `n` rollouts, write `p̂ = s/n` and `z = 1.96` for 95%:

```
centre    = (p̂ + z²/2n) / (1 + z²/n)
halfwidth = z / (1 + z²/n) · sqrt( p̂(1 − p̂)/n + z²/4n² )
```

The textbook interval is `p̂ ± z·sqrt(p̂(1−p̂)/n)`. It fails exactly where ACT lives. At 0/100 it gives [0%, 0%], which claims certainty from 100 failures. At 1/100 its lower end is −0.9%. Wilson asks a different question: which true rates `p` would make the observed `p̂` unsurprising? It uses `p` in the variance, not `p̂`. The result stays inside [0, 1], never has zero width, and is pulled slightly toward 50% (like adding about 2 successes and 2 failures). At 0/100 its upper bound is 3.7%, close to the "rule of three" (3/n = 3%).

### Why 100 rollouts
It's a budget trade-off. Precision grows with √n, so quadrupling the rollouts only halves the interval.

| Rollouts | Worst-case 95% half-width |
|---|---|
| 100 | ±10 points |
| 385 | ±5 points |
| 1,068 | ±3 points |

100 rollouts is about 4.5 minutes per Diffusion model on the laptop. That separates big effects (5% vs 28%) but not small ones. Detecting 24% vs 28% with 80% power would take about 1,900 rollouts per model (`stats.episodes_per_arm_for_power`). If a decision hinged on a small difference, I'd add rollouts for those cells only.

### What the interval widths mean, and what they leave out
A Wilson interval covers **evaluation noise**: which 100 starting positions happened to be drawn. It does **not** cover **training noise**: retrain with another seed and you get a different model. With one seed per cell, the reported intervals are honest about the first and silent about the second. That is the main limit of the measured results.

### Seed variance, and why pooling is wrong
With three seeds you have 300 rollouts per cell. Putting all 300 into one Wilson interval treats them as independent, but they come in three clusters of 100, one per model. If seed 1 happened to train a better model, all 100 of its rollouts move together. Pooling ignores that, so the interval comes out too narrow. 0.2 reports:
- **each seed's rate**, plus the **mean and SD across seeds**. The SD in percentage points is the answer to "how much does retraining move the number";
- a **t-interval across seeds**. With 3 seeds, t = 4.30 instead of 1.96, so it is wide, and that is accurate;
- a **hierarchical bootstrap**: resample seeds, then resample start states, recompute, and repeat 10,000 times. Start states are drawn jointly across seeds and across the two arms of a comparison, because every model faces the same ones.

### Comparing two models
Every model is tested on the same 100 starting positions, so the right test is **paired**. Exact McNemar looks only at positions where the two models disagree. Diffusion 206 vs 25: the 206-demo model alone solved 27 positions, the 25-demo model alone solved 4, so p < 0.001. Diffusion 206 vs 100: 21 vs 17, so p = 0.63. Fisher's exact test (unpaired) is the fallback. The Newcombe interval gives a CI for the difference that still works at 0%.

### Multiple comparisons
Run 12 tests at the 5% level and you expect about one false positive by luck. Holm's method fixes that. Sort the p-values, multiply the smallest by 12, the next by 11, and so on, keeping the sequence non-decreasing. Diffusion 50 vs 100 has p = 0.009 alone but 0.075 after Holm, so it is reported as suggestive, not established. The primary comparison was declared in the config before analysis.

## 3. How to explain this in an interview

**30-second version.** "I had a working robot-learning study: ACT vs Diffusion Policy on PushT, four data sizes, 100 simulated rollouts each, Wilson intervals. When I audited it I found two honesty problems. The README promised three training seeds but the config ran one. And a column labelled coverage was really a clipped reward. I fixed both. More importantly, I rebuilt the evaluation around the two sources of noise. Wilson intervals cover which test cases you drew. Multiple training seeds, with a bootstrap over seeds, cover which model you trained. Comparisons are paired on the same test cases and corrected for multiple testing. Every number is traceable to a commit, a config hash and a seed."

**Likely follow-ups:**
- *"Why not just report mean ± 1.96 SE?"* At 0 or 1 success in 100 that interval is zero-width or negative. ACT sat exactly there.
- *"Is 24% vs 28% a real difference?"* No. The paired test gives p = 0.63. You'd need about 1,900 rollouts per model to detect a 4-point gap reliably. I say the curve flattens *or* this run can't tell.
- *"What surprised you?"* The 100- and 206-demo models both solved only 7 of the same starting positions. Success isn't about "easy starts"; per-episode outcomes are very noisy. That's why paired tests and multiple seeds matter.
- *"What don't your numbers cover?"* Training-seed variance (one seed so far; the three-seed study is configured, with runtime estimated at about 20 h). Also behaviour beyond 10k training steps, so every number is a lower bound.
- *"How do you know the harness is right?"* Every statistic is tested against SciPy/statsmodels values. The metric definitions are tested against the simulator. The new evaluator reproduces LeRobot's per-episode rewards. A smoke test trains, interrupts, resumes, and checks that the resumed model matches the uninterrupted one.

**Mapping to evaluating LLM features (Rillet):**

| This repo | An accounting AI feature |
|---|---|
| 100 fixed start states | A fixed golden set of real, anonymized tasks |
| `success` (coverage > 0.95) | A deterministic pass check (entry balances, right account, right amount) |
| `max_coverage` partial credit | Field-level accuracy, so progress is visible before the pass rate moves |
| Wilson interval on the pass rate | Same: don't ship on 72% → 75% over 100 items |
| Paired McNemar on the same items | Compare prompt/model versions on the same items, and read the discordant cases |
| Seeds × start states | LLM sampling noise: run each item a few times, bootstrap over runs and items |
| Holm across comparisons | Don't run 20 slices and celebrate the one that "won" |
| Manifest (SHA, config hash, versions) | Eval results pinned to a prompt version, model version and dataset version |
| Hash-checked resume | Never reuse a cached eval run after the prompt or rubric changed |

The general claim: the eval design decides what you can claim. Here it supports one strong statement (more data helps Diffusion: 5% → 28%, paired p < 0.001 after correction). It also says clearly what it can't support yet: the shape of the curve above 100 demos, ACT in general, and training-seed variance until the three-seed run is done.
