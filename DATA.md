# Data Map

| Paper component | Public artifact |
|---|---|
| 500 LIBERO-10 executions | `semantic_eval_client/data/relverify_compact/libero10_predicate_traces.jsonl` |
| 500 LIBERO-10 execution videos | `data/videos/simulation/libero_10/` |
| RelVerify episode predictions | `semantic_eval_client/data/relverify_eval/simulation/episode_results.jsonl` |
| Main baseline outputs | `semantic_eval_client/metadata/*_results.jsonl` |
| OpenPI rollout and fault-injection pipeline | `semantic_eval_client/collection/` |
| Rollout-to-manifest conversion | `semantic_eval_client/dataset/build_manifest.py` |
| SAFE/logpZO adapter and export workflow | `integrations/safe/` |
| Collection environment setup | `semantic_eval_client/setup/create_conda_env.sh` |
| Main task specifications | `semantic_eval_client/plan_specs/` |
| LLM-generation prompts | `semantic_eval_client/data/plan_spec_generation/` |
| Generator sensitivity | `semantic_eval_client/data/openrouter_planspec_model_experiment_strict_prompt/` |
| DAG/linear ablation | `semantic_eval_client/data/linear_plan_ablation/` |
| Linear task specifications | `semantic_eval_client/data/linear_specs/` |
| Strict-prefix ablation | `semantic_eval_client/data/prefix_consistency_ablation/` |
| Real-robot predicate traces | `semantic_eval_client/data/stretch3_data/` |
| Final predictions on 100 real-robot episodes | `semantic_eval_client/data/relverify_eval/real_robot/episode_results.jsonl` |
| Real-robot scene-graph generators | `scripts/real_robot/generate_fruit_plate_scene_graphs.py`, `scripts/real_robot/generate_block_stack_scene_graphs.py` |
| Simulation manual step labels | `semantic_eval_client/data/step_tracking_human_review/simulation_step_tracking_review.xlsx` |
| Real-robot manual step labels | `semantic_eval_client/data/step_tracking_human_review/real_robot_review.xlsx` |

## Linking episodes

Use [the simulation index](data/videos/simulation/index.jsonl) to join the
workbook's `review_id` with `episode_id` in the compact traces, final predictions
and baseline outputs. Paths in the index are relative to the repository root.
The workbook and the archived collection manifest retain historical paths.
For playback use the index's `video_path`. See [video checks](data/videos/README.md).

The 500 LIBERO-10 executions cover 10 tasks with 50 trials each. Each task has
10 clean trials and 10 assigned to each perturbation type. `forced_fault`
records the assignment. A non-null `fault_triggered_step` records a trigger.
Of 400 trials with perturbations enabled, 391 reached a trigger. The counts
are 97 gripper releases, 98 object shifts, 97 arm translations and 99 arm
rotations. All 500 executions enter the evaluation. The environment determines
`success` independently of intervention or detection. The `det` and `nodet`
filename tags refer to the collection monitor. Use the final predictions for
the paper's results.

For real-robot trials, the episode directory name in column D equals the
`episode_id` in the prediction file. Its `scene_graph_path` points to the
released predicate trace. For each task, episodes 000–009 are successful
and episodes 010–049 are failures. The verifier replays these traces directly.

## Step tracking

Each row in the [review workbooks](semantic_eval_client/data/step_tracking_human_review/)
represents one execution. Column E lists the task plan with zero-based step
IDs. Column F lists the steps completed according to the verifier, and G lists
those identified by the human annotator. Each step occupies one line. A blank
cell in F or G represents the empty set.

**PSEM** is the fraction of executions for which the two sets match exactly.
**PSIoU** is the mean of the per-execution intersection-over-union scores.
Two empty sets score 1. Round only after averaging over all executions.

### Simulation (Figure 3)

Column H (`agree`) records the human judgment of exact agreement. Average H
across all 500 executions to obtain PSEM. For PSIoU, use 1 when H is 1 and
the numeric score in column I when H is 0.

The [simulation summary](semantic_eval_client/analysis/summarize_simulation_step_tracking_review.py)
checks the step IDs against the plan, verifies F against the predictions and
compares the scores with the two step sets. Expected results are 455/500
exact matches (91.0%) and 94.0% mean IoU.

### Real robot (Table 1)

The [real-robot summary](semantic_eval_client/analysis/summarize_real_robot_step_tracking_review.py)
compares the top-level `definitely_completed_step_ids` in each prediction
with column G. If replay detects a violation, it retains the last consistent
set of completed steps. Otherwise it uses the terminal set. Use
`--workbook-only` to compare columns F and G directly.

Expected exact matches are 46/50 for the fruit task and 50/50 for the block
task. Overall PSEM and PSIoU are both 96.0%.

## Experiment scope

The offline comparison uses the seven archived baseline outputs. Invalid or
missing predictions count as no detection, including one Guardian-Endpoint
trial. The compact traces contain deduplicated predicate states for verifier
replay. The raw rollout JSON files referenced by some baseline collection
scripts, actions, checkpoints and SAFE features are outside this release.
New OpenPI rollouts default to `data/generated/`, which Git ignores.
See the [collection instructions](README.md#new-experiments) for policy
selection and the [SAFE guide](integrations/safe/README.md) for recording
policy features.
