# Prefix-Consistency PlanSpec Ablation

| Method | N | Succ | Fail | Pred Err | TP | FN | FP | TN | Failure Recall | FPR | Precision | Accuracy | Invalid |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| DAG specification | 500 | 262 | 238 | 223 | 223 | 15 | 0 | 262 | 93.7% | 0.0% | 100.0% | 97.0% | 0 |
| strict_prefix_consistency | 500 | 262 | 238 | 393 | 237 | 1 | 156 | 106 | 99.6% | 59.5% | 60.3% | 68.6% | 0 |

- Manifest: `${REPO_ROOT}/semantic_eval_client/data/relverify_compact/libero10_predicate_traces.jsonl`
- Rollout root: `${REPO_ROOT}/semantic_eval_client/data/plan_spec_fault_rollouts/libero_10`
- DAG spec dir: `${REPO_ROOT}/semantic_eval_client/plan_specs`
- Source root maps: `[]`
- Rollout index fallback: `False`
- Invalid/missing episodes: `0`
- Num-step mismatches: `0`
