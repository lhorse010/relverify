# OpenRouter PlanSpec Model Experiment

- Manifest: `${REPO_ROOT}/semantic_eval_client/data/relverify_compact/libero10_predicate_traces.jsonl`
- Task IDs: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
- Models: {'gpt41': 'openai/gpt-4.1', 'gpt41mini': 'openai/gpt-4.1-mini', 'claude': 'anthropic/claude-sonnet-4', 'gemini': 'google/gemini-2.5-pro'}

## Detection Metrics

| Model | Valid Specs | Recall | FPR | Precision | Accuracy | Invalid Episodes |
|---|---:|---:|---:|---:|---:|---:|
| claude | 10/10 | 93.7% | 0.0% | 100.0% | 97.0% | 0 |
| gemini | 10/10 | 93.7% | 0.0% | 100.0% | 97.0% | 0 |
| gpt41 | 10/10 | 93.7% | 0.0% | 100.0% | 97.0% | 0 |
| gpt41mini | 10/10 | 94.5% | 9.9% | 89.6% | 92.2% | 0 |

## Generated Files

- Generation CSV: `${REPO_ROOT}/semantic_eval_client/data/openrouter_planspec_model_experiment_strict_prompt/planspec_model_generation.csv`
- Metrics CSV: `${REPO_ROOT}/semantic_eval_client/data/openrouter_planspec_model_experiment_strict_prompt/planspec_model_eval_metrics.csv`
- Episode predictions: `${REPO_ROOT}/semantic_eval_client/data/openrouter_planspec_model_experiment_strict_prompt/planspec_model_episode_predictions.jsonl`
