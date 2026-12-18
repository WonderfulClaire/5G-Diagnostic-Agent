<div align="center">

# 5G Diagnostic Agent

**Multi-turn Root-Cause Diagnosis Agent for 5G Downlink Throughput Anomalies**

Query radio metrics, neighbor relations, mobility, antenna parameters, handovers, and resource allocation on demand to produce evidence-backed diagnoses and remediation proposals.

[简体中文](README.md) · **English**

[Quickstart](#quickstart) · [Method & Protocol](#method--protocol) · [GPU Training](#gpu-training) · [Experimental Results](#experimental-results) · [Evaluation Boundaries](#evaluation-boundaries)

<img src="docs/assets/project-overview.svg" alt="5G Diagnostic Agent: query-observe loop, evidence tracking, diagnosis proposals, SFT/GRPO, reward-alignment audit, and frozen test evaluation" width="100%" />

</div>

[![TeleLogs protocol CI](https://github.com/WonderfulClaire/5G-Diagnostic-Agent/actions/workflows/tests.yml/badge.svg)](https://github.com/WonderfulClaire/5G-Diagnostic-Agent/actions/workflows/tests.yml)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776ab?logo=python&logoColor=white)](.github/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-00b7c7.svg)](LICENSE)

- **On-demand, multi-turn diagnosis** — Query and observation execute across turns; submission is gated on observing at least two non-empty views.
- **Traceable evidence & explicit query cost** — Tracks information gain via content hashes and evidence IDs while logging tool calls and reward decomposition.
- **Closed learning, auditing, and evaluation loop** — Connects single-GPU LoRA-SFT / GRPO, offline reward-alignment audits, and frozen held-out test comparisons.

## Quickstart

Environment, data preprocessing, and evaluation tests run independently of GPU training dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-test.txt
python -m pytest tests/recipes/telelogs -q
```

Test coverage includes evidence isolation, batch queries, atomic rejection, empty queries, duplicate vs. novel records, argument validation, state resets, step budgets, and set-level evaluation metrics.

### Model Inference

Connect any OpenAI-compatible model endpoint (for example, a local inference server). Each JSONL row contains `id`, `split`, `symptom`, `case`, and evaluation-only `ground_truth`; `case.sections` stores the six queryable tool views.

```bash
python -m recipes.telelogs.evaluation.run_agent cases.jsonl \
  --base-url http://localhost:8000/v1 --model MODEL_NAME \
  --max-steps 8 --harness-variant canonical \
  --output runs/predictions.jsonl
python -m recipes.telelogs.evaluation.evaluate_predictions runs/predictions.jsonl
```

Pass authentication via `MODEL_API_KEY` when required. The runner enforces tool-turn and HTTP timeout limits and never exposes full case state or labels to the model; outputs preserve turn-by-turn trajectories.

## Method & Protocol

- **Query–Observe–Submit protocol**: Complete case state remains environment-side; the model only receives symptoms and returned tool observations. Submitting requires at least two non-empty views and cannot share a turn with tool queries.
- **Evidence novelty & call cost**: Content hashes and evidence IDs reward newly uncovered records, penalize duplicate or malformed calls, and charge per-query cost. Re-querying the same tool for genuinely new records still earns novelty reward.
- **LoRA + GRPO training setup**: The environment hands multi-turn rollouts to the trainer with configurable group sampling, KL regularization, LoRA, and train/dev splits. Full GPU training requires a pretrained model and compatible runtime.
- **Layered evaluation & auditable trajectories**: Logs actions, observations, reward breakdowns, and failure types; reports root-cause Exact Match, mean per-case set F1, Micro F1, tool failure rate, and average calls. Includes an offline reward-alignment audit that recomputes every GRPO group's learning route to catch unintended optimizer updates.
- **Harness generalization**: Supports three semantically equivalent tool schemas (`canonical`, `compact`, `alternate`). Aliases map back to canonical actions before entering the environment while logging both raw and canonical actions to separate task capability from schema overfitting.

## Learning Loop

Executable single-GPU LoRA-SFT and multi-turn GRPO trainers with real rollouts, response-token masking, frozen reference policy, per-group learning-signal checks, and group-level reward/gradient/KL logs. A data flywheel consumes these trajectories to route cases toward demonstrations, RL, or reward auditing, followed by incremental retraining with replay and KL protection.

[Learning loop & flywheel integration](docs/LEARNING_LOOP.md) · [Experiment records](reports/experiments/20260915/REPORT.md)

## GPU Training

Follow [installation instructions](docs/INSTALLATION.md) first, validate hardware/dependencies, and select checkpoints strictly on train-derived dev splits while reserving official tests for final evaluation.

```bash
python scripts/preflight.py --backend cuda
DATA_DIR=/path/to/data MODEL_PATH=/path/to/model CUDA_VISIBLE_DEVICES=0 \
  bash examples/telelogs/run_grpo_interview.sh
```

The launcher provides a single-GPU small-scale LoRA-GRPO configuration with Hydra overrides. Training is verified on CUDA; Ascend/NPU trainer and rollout adaptation remain unverified.

## Experimental Results

> **2026-09-15 Audit Update**: Early synthetic case IDs embedded root-cause identifiers in prompts, creating label leakage. Case IDs have been removed from model inputs and replaced with a [verified leakage-free curriculum protocol](docs/VERIFIED_CURRICULUM.md). Earlier dev results remain archived for debugging traceability only and are not used as leakage-free capability claims.

Latest [leakage-free curriculum comparison](reports/experiments/20260915-verified-curriculum/REPORT.md): holding a 1.7B model and 2048 steps fixed, a mixed single/dual-fault curriculum reached **27/32** on the first 32 frozen synthetic test cases vs. **16/32** for single-fault-only curriculum (both 16/16 on single-fault with 0 tool errors). Gains come from curriculum SFT and must not be attributed to RL or treated as real-network performance. Full raw predictions, source-grouped bootstrap intervals, and release gates are checked in.

Two additional seeds each improved by +11/32, raising 3-seed mean accuracy from **44.79% → 79.17%**. Even though `seed123` improved overall score, it was rejected by the release gate due to regression on sub-category `C7`; best seeds are never cherry-picked as universal claims.

Legacy debugging comparisons (affected by the earlier ID leakage, kept for auditability): [root-cause field weighting](reports/experiments/20260915-retention/REPORT.md) · [0.6B/1.7B capacity & retraining](reports/experiments/20260915-capacity/REPORT.md).

[Paired hard-negative & decision learning](reports/experiments/20260915-decision/REPORT.md) compares decision SFT vs. SFT+DPO: the DPO combination retained 8/8 single-fault cases but remained 0/4 on dual-fault cases, did not surpass the initial model in total accuracy, and did not pass release acceptance.

## Evaluation Boundaries

Passing protocol checks does not imply improved diagnostic accuracy. Small-model synthetic GPU runs are documented above; no production-network GRPO gain is claimed. Heuristic reward terms for evidence/remediation matching remain susceptible to gaming—always inspect evidence IDs, raw observations, and independent evaluators alongside reward. `macro_f1` is retained as a legacy alias for `mean_sample_set_f1` (not class-averaged Macro F1).

Checkpoint comparisons report paired-bootstrap 95% CIs over identical held-out cases; see [Experiment Protocol](docs/EXPERIMENT_PROTOCOL.md).

Offline reward-alignment audit:

```bash
python -m scripts.telelogs.audit_reward_alignment runs/grpo/metrics.jsonl --strict
```

This recomputes `learning_route` from saved reward, correctness, and efficiency-cost vectors to detect route mismatches, unintended updates under reward-quality conflict, or skipped valid updates. It verifies trainer contract compliance rather than proving reward correctness itself.

[Experiment Protocol](docs/EXPERIMENT_PROTOCOL.md) · [Harness Generalization](docs/HARNESS_GENERALIZATION.md) · [Release Validation](reports/release_validation.md) · [Third-Party Notices](THIRD_PARTY_NOTICES.md)

This repository distributes no restricted TeleLogs samples, private network logs, or model weights. Original work focuses on the 5G environment, evidence protocol, reward auditing, and evaluation adapters; upstream framework attributions are listed in `THIRD_PARTY_NOTICES.md`.
