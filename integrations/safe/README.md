# SAFE/logpZO Reproduction

This directory releases the RelVerify adapter used to produce the paper's
SAFE result rows. SAFE and its OpenPI fork remain external dependencies; this
repository provides the exact upstream revisions, our adapter patch, the
recording client, and the result-export command.

## Training and evaluation data

Following SAFE's original protocol, we trained the detector on a separate
dataset generated under the same perturbation settings as the main
experiment. The [training wrapper](run_safe_logpzo.sh)
uses `dataset=pizero` and `pre_velocity` features.

For the Figure 2 comparison, the [archived SAFE predictions](../../semantic_eval_client/metadata/safe_results.jsonl)
match all 500 episode IDs and outcome labels in the
[evaluation manifest](../../semantic_eval_client/metadata/manifest_new.jsonl).
The [offline evaluation](../../README.md#episode-detection) reads these predictions
directly without loading a policy checkpoint.

## Fixed Upstream Revisions

- SAFE: [`vla-safe/SAFE`](https://github.com/vla-safe/SAFE), commit `b6036ab`
- SAFE OpenPI fork: [`vla-safe/openpi`](https://github.com/vla-safe/openpi),
  commit `9c99ed5`

Follow the upstream installation instructions for CUDA, model checkpoints, and
LIBERO. Then apply the released adapter to a clean SAFE checkout:

```bash
git clone https://github.com/vla-safe/SAFE.git
cd SAFE
git checkout b6036ab
git apply /path/to/relverify/integrations/safe/relverify-safe-adapter.patch
```

The patch adds robust episode matching between environment and policy records,
semantic-evaluation metadata in SAFE's `Rollout` objects, and calibrated JSONL
export from the learned logpZO score.

## Record OpenPI Rollouts

```bash
git clone --recurse-submodules https://github.com/vla-safe/openpi.git
cd openpi
git checkout 9c99ed5

POLICY=pi0_libero
CHECKPOINT=s3://openpi-assets/checkpoints/pi0_libero
uv run scripts/serve_policy.py \
  --env LIBERO \
  --record \
  --save_name relverify-libero-10 \
  policy:checkpoint \
  --policy.config "$POLICY" \
  --policy.dir "$CHECKPOINT"
```

Use the SAFE recording collector described in the top-level README. Each policy
request contains task, episode, fault, and output metadata. The server writes
`policy_records/`, while the client writes matching `env_records/`. When client
and server run on different machines, `--safe-record-root` must denote a shared
path visible under the same name. Collect separate calibration and evaluation
roots; evaluation labels are not used to select the detector threshold.

## Train and Export SAFE

Set the paths and run the released wrapper:

```bash
export SAFE_ROOT=/path/to/SAFE
export SAFE_TRAIN_RECORDS=/path/to/safe_policy_records_train/libero_10
export SAFE_TEST_RECORDS=/path/to/safe_policy_records_test/libero_10
export RELVERIFY_ROOT=/path/to/relverify

bash integrations/safe/run_safe_logpzo.sh
```

The paper configuration trains SAFE's learned `logpZO` detector using
`pre_velocity` features. The episode score is the maximum score observed by the
final execution time. A binary threshold targeting 5% FPR is selected on
`val_seen`; predictions are exported only for `val_unseen`. The default output
is `semantic_eval_client/metadata/safe_results_reproduced.jsonl`.

```bash
python semantic_eval_client/analysis/compute_detection_metrics.py \
  --manifest semantic_eval_client/metadata/manifest_new.jsonl \
  --extra-result SAFE=semantic_eval_client/metadata/safe_results_reproduced.jsonl \
  --counts
```
