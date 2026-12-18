# Linear PlanSpec Ablation

| Method | N | Succ | Fail | Pred Err | TP | FN | FP | TN | Failure Recall | FPR | Precision | Accuracy | Invalid |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| DAG specification | 500 | 262 | 238 | 223 | 223 | 15 | 0 | 262 | 93.7% | 0.0% | 100.0% | 97.0% | 0 |
| Linear specification | 500 | 262 | 238 | 237 | 226 | 12 | 11 | 251 | 95.0% | 4.2% | 95.4% | 95.4% | 0 |

- Manifest: `${REPO_ROOT}/semantic_eval_client/data/relverify_compact/libero10_predicate_traces.jsonl`
- Rollout root: `${REPO_ROOT}/semantic_eval_client/data/plan_spec_fault_rollouts/libero_10`
- Linear spec dir: `semantic_eval_client/data/linear_specs`
- Source root maps: `[]`
- Rollout index fallback: `False`
- Invalid/missing episodes: `0`
- Num-step mismatches: `0`
