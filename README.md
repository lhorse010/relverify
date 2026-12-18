<h1 align="center">RelVerify</h1>

<p align="center">
  <strong>Detecting VLA Execution Failures via Task-Critical Relational State Specifications</strong><br>
  <b>AAAI 2027</b>
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> &nbsp;·&nbsp;
  <a href="#one-execution">One execution</a> &nbsp;·&nbsp;
  <a href="#paper-results">Paper results</a> &nbsp;·&nbsp;
  <a href="#script-guide">Script guide</a> &nbsp;·&nbsp;
  <a href="DATA.md">Data</a>
</p>

Robots controlled by vision-language-action (VLA) policies can follow very different trajectories to complete the same task. What successful executions often share is how the relations between objects change. For example, a robot can pick up two items in either order, but both must be in the basket when the task ends.

RelVerify uses **changes in object relations** to detect execution failures. It compares the observed changes with a task specification to track progress, flag violations as they occur and check whether the goal still holds at the end. It requires no access to the policy’s hidden states, action logits or skill boundaries.

<details>
<summary><b>How it works · Method overview from the paper</b></summary>

![RelVerify builds a task specification from an instruction and initial relations, then checks relation changes against feasible interpretations of task progress.](assets/method-overview.png)

1. **Specify the task.** An LLM turns the instruction and initial relations into a directed acyclic graph (DAG) of steps. In the [basket task](semantic_eval_client/plan_specs/libero_10_task0_plan_dag_gpt55.json), either item can go first. Each item must be picked up before it can be placed.
2. **Observe changes.** Simulator states or visual observations yield predicates such as `inside(tomato_sauce_1, basket_1)`. A predicate becoming true produces a `+` event. Its disappearance produces a `−` event.
3. **Verify progress.** A deterministic monitor maintains the feasible interpretations of progress. It reports an online violation when none can explain the observed events. At termination, at least one interpretation must complete every required step and satisfy the terminal predicates.

</details>

## Quick start

Replay **500 LIBERO-10 executions and 100 real-robot executions** on a CPU using the included specifications and predicate traces. After installation, this path runs offline without model weights, API keys, a simulator or MP4 downloads.

Clone the repository without downloading videos. To watch the 500 simulation recordings later, follow the [Git LFS instructions](data/videos/README.md).

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/lhorse010/relverify.git
cd relverify
```

From the repository root, use Python 3.10+ and a Bash-compatible shell.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install "openpyxl>=3.1" "numpy>=1.22"
```

```bash
python tests/smoke/test_plan_spec_hypothesis_monitor.py
python semantic_eval_client/analysis/run_execution_spec_consistency_eval.py \
  --output-root outputs/replay
```

Open `outputs/replay/summary.md`. The detection counts should match the following results.

| Dataset | Failures detected | Successful runs flagged | Recall ↑ | FPR ↓ |
|---|---:|---:|---:|---:|
| LIBERO-10 | 223 / 238 | 0 / 262 | **93.7%** | **0.0%** |
| Stretch 3 | 80 / 80 | 0 / 20 | **100.0%** | **0.0%** |

The [replay script](semantic_eval_client/analysis/run_execution_spec_consistency_eval.py) writes `episode_results.jsonl` under both `outputs/replay/simulation/` and `outputs/replay/real_robot/`. Keep the `--output-root` argument to write new results separately from the [archived predictions](semantic_eval_client/data/relverify_eval/).

## One execution

In LIBERO-10 task 00, episode 026, the robot places the soup and tomato sauce in the basket. A few control steps later, the sauce is back on the table. Run this snippet from the repository root to see how [RelVerifyMonitor](vla_runtime/relverify_monitor.py) evaluates the episode.

```python
import json
from pathlib import Path
from vla_runtime.relverify_monitor import RelVerifyMonitor

client = Path("semantic_eval_client")
traces = client / "data/relverify_compact/libero10_predicate_traces.jsonl"
with traces.open(encoding="utf-8") as stream:
    episode = next(row for row in map(json.loads, stream)
                   if (row["task_id"], row["episode_idx"]) == (0, 26))

monitor = RelVerifyMonitor.from_spec(
    client / "plan_specs/libero_10_task0_plan_dag_gpt55.json"
)
states = episode["predicate_states"]
previous = states[0]["predicates"]
monitor.initialize(previous)

for sample in states[1:]:
    current = sample["predicates"]
    report = monitor.update(sample["step"], previous, current)
    if report.has_violation:
        print("Rejected at", sample["step"], report.rejected_event)
        break
    previous = current
else:
    result = monitor.finalize(previous)
    print("Completed", result.definitely_completed_step_ids)
    print("Missing", result.missing_terminal_predicates)
    print("Conformant", result.conformant)
```

```text
Completed [0, 1, 2, 3]
Missing ['inside(tomato_sauce_1, basket_1)']
Conformant False
```

At control step 285, both items are inside the basket. At 291 the sauce loses its `inside` relation, and at 294 it is on the table. The completed steps remain in the progress record. The missing relation causes the **terminal check** to fail.

[Task specification](semantic_eval_client/plan_specs/libero_10_task0_plan_dag_gpt55.json) · [Execution video](data/videos/simulation/libero_10/task00/plan_spec_fault_libero_10_task00_ep026_shift_object_nodet_failure.mp4) · [Video lookup and Git LFS](data/videos/README.md)

## Paper results

Run the [quick start](#quick-start) first. The commands below reuse its predictions and write new reports under `outputs/`.

| Paper | Question | Reproduction |
|---|---|---|
| Figure 2 | How often does each detector catch failures or raise false alarms? | [Episode detection](#episode-detection) |
| Figure 3 | How accurately does the monitor track completed steps? | [Step tracking](#step-tracking) |
| Table 1 | How does RelVerify perform on the two physical tasks? | [Robot evaluation](#step-tracking) |
| Figure 5 | What changes with a linear plan or strict prefix matching? | [Ablations](#ablations) |
| Table 2 | How sensitive is the verifier to the specification generator? | [Specification generators](#specification-generators) |

### Episode detection

[Compute detection metrics](semantic_eval_client/analysis/compute_detection_metrics.py) compares the new RelVerify predictions with seven [saved baseline outputs](semantic_eval_client/metadata/). Failure is the positive class. Invalid or missing baseline outputs count as no detection.

```bash
python semantic_eval_client/analysis/compute_detection_metrics.py \
  --relverify-results outputs/replay/simulation/episode_results.jsonl \
  --counts --output-json "$PWD/outputs/detection.json"
```

<details>
<summary><b>Figure 2 · Expected results and baseline implementations</b></summary>

| Method | Recall ↑ | FPR ↓ |
|---|---:|---:|
| [**RelVerify**](vla_runtime/plan_spec_hypothesis_monitor.py) | **93.7%** | **0.0%** |
| [Qwen3-VL](semantic_eval_client/baselines/qwen_full_video_detector.py) | 86.6% | 16.8% |
| [RoboFAC](semantic_eval_client/baselines/robofac_video_detector.py) | 88.7% | 69.5% |
| [SAFE](integrations/safe/README.md) | 78.6% | 7.3% |
| [STAC](semantic_eval_client/baselines/stac_policy_record_detector.py) | 42.0% | 8.0% |
| [Spec+Event-LLM](semantic_eval_client/baselines/llm_planspec_event_stream_detector.py) | 94.5% | 10.3% |
| [REFLECT-Adapted](semantic_eval_client/baselines/reflect_subgoal_detector.py) | 94.1% | 4.2% |
| [Guardian-Endpoint](semantic_eval_client/baselines/guardian_video_detector.py) | 70.2% | 59.2% |

For fresh baseline inference, see the [RoboFAC utilities](semantic_eval_client/baselines/RoboFAC/), [Guardian setup](semantic_eval_client/baselines/Guardian-FailCot/INSTALL.md) and [SAFE adapter](integrations/safe/). Individual detectors can require raw rollout JSON, policy records, checkpoints or external model servers. The [data map](DATA.md#experiment-scope) describes what is bundled.

</details>

### Step tracking

**PSEM** is the fraction of executions with an exact match between the predicted and human-annotated sets of completed steps. **PSIoU** averages the intersection-over-union of those sets across executions. Two empty sets score 1.

```bash
python semantic_eval_client/analysis/summarize_simulation_step_tracking_review.py \
  --results outputs/replay/simulation/episode_results.jsonl
python semantic_eval_client/analysis/summarize_real_robot_step_tracking_review.py \
  --results outputs/replay/real_robot/episode_results.jsonl \
  --output-dir outputs/robot-steps
```

| Evaluation | Exact matches | PSEM ↑ | PSIoU ↑ |
|---|---:|---:|---:|
| LIBERO-10 | 455 / 500 | **91.0%** | **94.0%** |
| Banana then apple on the blue plate | 46 / 50 | 92.0% | 92.0% |
| Red block on the yellow block | 50 / 50 | 100.0% | 100.0% |
| Real robot overall | 96 / 100 | **96.0%** | **96.0%** |

The [simulation script](semantic_eval_client/analysis/summarize_simulation_step_tracking_review.py) prints per-task scores. The [robot script](semantic_eval_client/analysis/summarize_real_robot_step_tracking_review.py) also exports per-step and per-episode CSV files. Its step recall measures completed steps. Use `outputs/replay/summary.md` for episode-level failure recall. See [annotation fields and scoring](DATA.md#step-tracking).

### Ablations

Compare the partially ordered specification against a [linear plan](semantic_eval_client/analysis/run_linear_planspec_ablation.py) and [strict prefix matching](semantic_eval_client/analysis/run_prefix_consistency_ablation.py). Both scripts write `summary.md` and per-episode predictions.

```bash
python semantic_eval_client/analysis/run_linear_planspec_ablation.py \
  --dag-results outputs/replay/simulation/episode_results.jsonl \
  --output-dir outputs/linear
python semantic_eval_client/analysis/run_prefix_consistency_ablation.py \
  --dag-results outputs/replay/simulation/episode_results.jsonl \
  --output-dir outputs/prefix
```

| Monitor | Recall ↑ | FPR ↓ |
|---|---:|---:|
| Partial order (RelVerify) | 93.7% | 0.0% |
| Linear order | 95.0% | 4.2% |
| Strict prefix | 99.6% | 59.5% |

### Specification generators

The main replay uses the [GPT-5.5 specifications](semantic_eval_client/plan_specs/). The [generator experiment](semantic_eval_client/analysis/run_openrouter_planspec_model_experiment.py) evaluates four more sets of saved specifications on the same 500 executions. Keep `--evaluate-only` for offline replay.

```bash
python semantic_eval_client/analysis/run_openrouter_planspec_model_experiment.py \
  --evaluate-only \
  --spec-dir semantic_eval_client/data/openrouter_planspec_model_experiment_strict_prompt/specs \
  --output-dir outputs/models
```

Open `outputs/models/planspec_model_eval_metrics.csv`. Claude Sonnet 4, Gemini 2.5 Pro and GPT-4.1 each give 93.7% recall and 0.0% FPR. GPT-4.1 Mini gives 94.5% recall and 9.9% FPR.

## Script guide

The links below open the implementation for each stage. [DATA.md](DATA.md) maps paper results to the input files, labels and saved predictions.

| Task | Entry points |
|---|---|
| Monitor my own relation stream | [Public API](vla_runtime/relverify_monitor.py) · [Verifier and evidence](vla_runtime/plan_spec_hypothesis_monitor.py) · [Smoke tests](tests/smoke/test_plan_spec_hypothesis_monitor.py) |
| Understand the task representation | [Predicate types](vla_runtime/task_monitor.py) · [Step schema and collection monitor](vla_runtime/plan_spec_monitor.py) · [Strict prefix variant](vla_runtime/plan_spec_consistency_monitor.py) |
| Replay the paper | [Simulation and robot](semantic_eval_client/analysis/run_execution_spec_consistency_eval.py) · [Simulation only](semantic_eval_client/analysis/run_effect_hypothesis_monitor.py) · [Compare detectors](semantic_eval_client/analysis/compute_detection_metrics.py) |
| Inspect a specification | [Task DAGs](semantic_eval_client/plan_specs/) · [Generation prompts](semantic_eval_client/data/plan_spec_generation/) · [Validation](semantic_eval_client/plan_spec/generate_dag_plan_spec_prompt.py) · [Compare two plans](semantic_eval_client/plan_spec/compare_plan_specs.py) |
| Inspect an execution | [Simulation traces](semantic_eval_client/data/relverify_compact/) · [Robot traces](semantic_eval_client/data/stretch3_data/) · [Human labels](semantic_eval_client/data/step_tracking_human_review/) · [Video index](data/videos/README.md) |
| Inspect detector outputs | [Episode metrics](semantic_eval_client/analysis/compute_detection_metrics.py) · [Per-task diagnostics](semantic_eval_client/analysis/summarize_detector_results.py) · [Baseline runners](semantic_eval_client/baselines/) |
| Add a LIBERO task | [Task context](vla_runtime/libero_task_utils.py) · [Scene graphs](vla_runtime/scene_graph_annotator.py) · [Task annotators](vla_runtime/annotators/) |
| Collect rollouts | [Collection scripts](semantic_eval_client/collection/) · [Fault injection](semantic_eval_client/collection/fault_injector.py) · [Manifest builder](semantic_eval_client/dataset/build_manifest.py) · [Trace export](semantic_eval_client/analysis/export_compact_predicate_traces.py) |
| Inspect the robot pipeline | [Stretch 3 recorder](scripts/real_robot/stretch3_keyboard_record.py) · [Fruit task](scripts/real_robot/generate_fruit_plate_scene_graphs.py) · [Block task](scripts/real_robot/generate_block_stack_scene_graphs.py) · [Relation extraction](vla_runtime/real_robot_scene_graph.py) |

<details>
<summary><b>Additional utilities for individual experiments</b></summary>

| Workflow | Scripts |
|---|---|
| Prepare prompts | [Object selection](scripts/libero/generate_focus_object_prompt.py) · [Scene projection](scripts/libero/project_focus_scene_graph.py) · [Linear plan](scripts/libero/generate_abstract_skill_plan_prompt.py) · [DAG plan](semantic_eval_client/plan_spec/generate_dag_plan_spec_prompt.py) |
| Compare plans on the Stretch 3 block task | [Annotate scenes](scripts/real_robot/annotate_stretch3_r2_scene_graphs.py) · [Verify linear and DAG plans](scripts/real_robot/verify_stretch3_r2_plans.py) |
| Run RoboFAC | [Start the server](semantic_eval_client/baselines/RoboFAC/start_robofac_vllm_server.sh) · [Manifest evaluation](semantic_eval_client/baselines/RoboFAC/evaluation/eval_semantic_manifest.py) · [Standalone evaluation](semantic_eval_client/baselines/RoboFAC/evaluation/eval.py) |
| Configure dependencies | [Import paths](semantic_eval_client/bootstrap.py) · [Conda setup](semantic_eval_client/setup/create_conda_env.sh) · [Guardian installation](semantic_eval_client/baselines/Guardian-FailCot/INSTALL.md) |

For a per-task breakdown of one detector, use `summarize_detector_results.py --details`. This diagnostic skips invalid predictions. Use `compute_detection_metrics.py` for the paper’s comparison across all 500 trials.

</details>

## New experiments

Use the [offline commands](#paper-results) to replay the 500 archived executions without loading a policy. For new rollouts, choose a policy on the OpenPI server. The RelVerify collector connects to that server by host and port.

<details>
<summary><b>Collect new LIBERO-10 rollouts with OpenPI</b></summary>

Use a separate Conda environment for collection. Set `LIBERO_ROOT` and `OPENPI_CLIENT_ROOT` to local checkouts. Check the [environment setup](semantic_eval_client/setup/create_conda_env.sh) options with `--help` and choose a `TORCH_FLAVOR` compatible with your machine.

```bash
export LIBERO_ROOT="$HOME/LIBERO"
export OPENPI_CLIENT_ROOT="$HOME/openpi/packages/openpi-client"
mkdir -p semantic_eval_client/vendor
bash semantic_eval_client/setup/create_conda_env.sh
conda activate semantic_eval
python -m pip install -r requirements-collection.txt
```

**Choose a policy.** The [upstream OpenPI configurations](https://github.com/Physical-Intelligence/openpi/blob/main/src/openpi/training/config.py) include the following LIBERO options. Pair each configuration with a checkpoint trained for that configuration.

| Policy | `--policy.config` | `--policy.dir` |
|---|---|---|
| π₀.₅ | `pi05_libero` | `gs://openpi-assets/checkpoints/pi05_libero` |
| π₀ | `pi0_libero` | Path to your π₀ LIBERO checkpoint |
| π₀-FAST | `pi0_fast_libero` | Path to your π₀-FAST LIBERO checkpoint |

In a separate terminal, start the [OpenPI server](https://github.com/Physical-Intelligence/openpi/tree/main/examples/libero) from the upstream OpenPI checkout. This example uses π₀.₅. To switch policies, change both variables and restart the server.

```bash
cd "$HOME/openpi"
POLICY=pi05_libero
CHECKPOINT=gs://openpi-assets/checkpoints/pi05_libero
uv run scripts/serve_policy.py --env LIBERO --port 8000 policy:checkpoint \
  --policy.config "$POLICY" --policy.dir "$CHECKPOINT"
```

Back in the RelVerify terminal, set `OPENPI_HOST` to the server hostname. The example assumes a local server. Use a separate output directory for each policy and seed, and keep the same paths in the manifest and replay commands below.

```bash
export OPENPI_HOST=127.0.0.1
export SEMANTIC_EVAL_CONDA_ENV=semantic_eval
python semantic_eval_client/collection/run_plan_spec_fault_rollouts_all_tasks.py \
  --host "$OPENPI_HOST" --port 8000 \
  --task-ids 0 1 2 3 4 5 6 7 8 9 \
  --cases-per-fault 10 --include-clean --seed 7 \
  --output-root "$PWD/data/generated/rollouts"
```

The [batch runner](semantic_eval_client/collection/run_plan_spec_fault_rollouts_all_tasks.py) calls the [single-task collector](semantic_eval_client/collection/collect_plan_spec_fault_rollouts.py). For each task, it schedules 10 clean trials and 10 trials each for `gripper_release`, `shift_object`, `arm_translate` and `arm_rotate`. A scheduled perturbation may never trigger. LIBERO supplies the outcome label independently of the assignment.

Build a manifest from the JSON/MP4 pairs, remove consecutive duplicate predicate states and run the verifier on the resulting traces.

```bash
python semantic_eval_client/dataset/build_manifest.py \
  --input-root "$PWD/data/generated/rollouts/libero_10" \
  --output "$PWD/data/generated/manifest.jsonl"
python semantic_eval_client/analysis/export_compact_predicate_traces.py \
  --manifest data/generated/manifest.jsonl \
  --output data/generated/traces.jsonl
python semantic_eval_client/analysis/run_effect_hypothesis_monitor.py \
  --manifest data/generated/traces.jsonl \
  --output-dir outputs/new-rollouts
```

The new episodes have their own success labels. Computing step-tracking metrics on them requires corresponding human annotations.

</details>

<details>
<summary><b>Generate a new task specification with an LLM</b></summary>

Use the LIBERO environment above with the OpenAI Python client installed. The [two-stage generator](semantic_eval_client/plan_spec/call_two_stage_dag_plan_spec.py) first [selects relevant objects](scripts/libero/call_openai_focus_objects.py), then [projects the scene graph](scripts/libero/project_focus_scene_graph.py) and generates a validated task DAG. The following example sends two requests to OpenRouter and may incur charges. Set `OPENROUTER_API_KEY` in the environment.

```bash
python semantic_eval_client/plan_spec/call_two_stage_dag_plan_spec.py \
  --provider openrouter --model openai/gpt-4.1 \
  --suite libero_10 --task-ids 0 --save-prompts \
  --artifact-dir outputs/generation \
  --plan-out outputs/generation/task0.json
python semantic_eval_client/plan_spec/compare_plan_specs.py \
  --old semantic_eval_client/plan_specs/libero_10_task0_plan_dag_gpt55.json \
  --new outputs/generation/task0.json
```

Inspect the [focus prompt](scripts/libero/generate_focus_object_prompt.py) and [DAG prompt](semantic_eval_client/plan_spec/generate_dag_plan_spec_prompt.py) to adapt the generator to a new task.

</details>

<details>
<summary><b>Record policy features and train SAFE</b></summary>

Start the [SAFE recording server](integrations/safe/README.md#record-openpi-rollouts), then run the following in the collection environment. For a remote server, set `SAFE_RECORD_ROOT` to a shared path accessible under the same name on both machines.

```bash
export SAFE_OPENPI_HOST=127.0.0.1
export SAFE_RECORD_ROOT="$PWD/data/generated/safe_test/libero_10"
python semantic_eval_client/collection/run_plan_spec_safe_fault_rollouts_all_tasks.py \
  --host "$SAFE_OPENPI_HOST" --port 8000 \
  --task-ids 0 1 2 3 4 5 6 7 8 9 \
  --cases-per-fault 10 --include-clean --seed 7 \
  --output-root "$PWD/data/generated/safe_test_rollouts" \
  --safe-record-root "$SAFE_RECORD_ROOT"
```

The [SAFE collector](semantic_eval_client/collection/collect_plan_spec_safe_fault_rollouts.py) pairs environment and policy records. Repeat with a different seed and separate rollout and record directories for training and calibration. Then use the [logpZO wrapper](integrations/safe/run_safe_logpzo.sh) to train, calibrate and export predictions.

</details>

<details>
<summary><b>Reference hardware and dependencies</b></summary>

The original workstation ran Ubuntu 24.04.2 LTS with CUDA 13.0, two NVIDIA GeForce RTX 5090 GPUs, an Intel Core i9-14900K and 128 GB of RAM. The offline examples here were also tested on CPU with Python 3.12, openpyxl 3.1.5 and NumPy 2.3.5.

See [requirements.txt](requirements.txt) for the additional perception and model-client dependencies, and [requirements-collection.txt](requirements-collection.txt) for rollout utilities.

</details>
