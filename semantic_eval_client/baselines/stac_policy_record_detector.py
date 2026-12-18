from __future__ import annotations

import argparse
import json
import math
import pathlib
import pickle
import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

import numpy as np


PACKAGE_ROOT = pathlib.Path(__file__).resolve().parents[1]
DEFAULT_DATA_ROOT = pathlib.Path("/mnt/ssd/user/data")
DEFAULT_TRAIN_ROOT = DEFAULT_DATA_ROOT / "safe_policy_records_train" / "libero_10"
DEFAULT_TEST_ROOT = DEFAULT_DATA_ROOT / "safe_policy_records_test" / "libero_10"
DEFAULT_MANIFEST = PACKAGE_ROOT / "metadata" / "manifest_new.jsonl"
DEFAULT_OUTPUT = PACKAGE_ROOT / "metadata" / "stac_results.jsonl"


@dataclass
class EpisodeScore:
    episode_id: str
    task_id: int
    episode_idx: int
    episode_success: bool
    source_json: str | None
    video_path: str | None
    forced_fault: str | None
    score: float


def _load_manifest(path: pathlib.Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    rows: dict[str, dict[str, Any]] = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        rows[str(row["episode_id"])] = row
    return rows


def _episode_id_from_env_record(env_record: dict[str, Any], env_record_path: pathlib.Path) -> str:
    json_path = env_record.get("semantic_eval_json_path")
    if json_path:
        suite = env_record.get("task_suite_name", "unknown")
        task_id = int(env_record.get("task_id", -1))
        return f"{suite}_task{task_id:02d}_{pathlib.Path(json_path).stem}"
    task_id = int(env_record.get("task_id", -1))
    return f"safe_task{task_id:02d}_{env_record_path.stem}"


def _index_policy_record_paths(
    policy_record_paths: list[pathlib.Path],
) -> tuple[dict[tuple[int, int], list[pathlib.Path]], list[pathlib.Path]]:
    grouped: dict[tuple[int, int], list[tuple[int, pathlib.Path]]] = defaultdict(list)
    ungrouped: list[pathlib.Path] = []
    pattern = re.compile(r"--task_(\d+)--ep_(\d+).*--t_(\d+)")
    for path in policy_record_paths:
        match = pattern.search(path.name)
        if not match:
            ungrouped.append(path)
            continue
        task_id = int(match.group(1))
        episode_idx = int(match.group(2))
        timestep = int(match.group(3))
        grouped[(task_id, episode_idx)].append((timestep, path))
    return {
        key: [path for _, path in sorted(values, key=lambda item: item[0])]
        for key, values in grouped.items()
    }, sorted(ungrouped)


def _stac_single(actions: np.ndarray, exec_horizon: int) -> np.ndarray:
    """Compute STAC-Single from overlapping predicted action chunks.

    This matches SAFE's compute_stac_metrics_single: compare the unexecuted
    tail of action chunk t with the aligned prefix of action chunk t+1.
    """
    actions = np.asarray(actions, dtype=np.float32)
    if actions.ndim == 4:
        actions = actions[:, 0, :, :]
    if actions.ndim != 3:
        raise ValueError(f"unsupported actions shape for STAC: {actions.shape}")
    pred_horizon = actions.shape[1]
    if pred_horizon <= exec_horizon or actions.shape[0] <= 1:
        return np.zeros((actions.shape[0],), dtype=np.float32)
    old = actions[:-1, exec_horizon:, :]
    new = actions[1:, :-exec_horizon, :]
    diff = old - new
    scores = np.linalg.norm(diff, axis=-1).mean(axis=-1)
    return np.concatenate([np.zeros((1,), dtype=np.float32), scores.astype(np.float32)])


def _select_score(scores: np.ndarray, score_time: str) -> float:
    scores = np.asarray(scores, dtype=np.float32)
    if scores.size == 0:
        return float("-inf")
    if score_time == "at_final_end":
        return float(scores[-1])
    if score_time == "by_final_end":
        return float(np.max(scores))
    raise ValueError(f"unsupported score_time: {score_time}")


def _load_episode_scores(root: pathlib.Path, *, score_time: str) -> list[EpisodeScore]:
    env_dir = root / "env_records"
    policy_dir = root / "policy_records"
    if not env_dir.exists():
        raise FileNotFoundError(f"env_records not found: {env_dir}")
    if not policy_dir.exists():
        raise FileNotFoundError(f"policy_records not found: {policy_dir}")

    env_paths = sorted(env_dir.glob("*.pkl"))
    policy_paths = sorted(policy_dir.glob("*meta.pkl"))
    if not env_paths:
        raise FileNotFoundError(f"no env record pkl files found under {env_dir}")
    if not policy_paths:
        raise FileNotFoundError(f"no policy record meta pkl files found under {policy_dir}")

    grouped_policy_paths, ungrouped_policy_paths = _index_policy_record_paths(policy_paths)
    fallback_step = 0
    episodes: list[EpisodeScore] = []

    for env_path in env_paths:
        with env_path.open("rb") as f:
            env_record = pickle.load(f)
        model_infer_times = int(env_record.get("model_infer_times", 0))
        task_id = int(env_record.get("task_id", -1))
        episode_idx = int(env_record.get("episode_idx", -1))
        selected_paths = grouped_policy_paths.get((task_id, episode_idx))
        if selected_paths is None:
            selected_paths = ungrouped_policy_paths[fallback_step: fallback_step + model_infer_times]
            fallback_step += model_infer_times
        selected_paths = selected_paths[:model_infer_times]
        if not selected_paths:
            raise FileNotFoundError(f"no policy records matched env record {env_path}")

        actions = []
        for policy_path in selected_paths:
            with policy_path.open("rb") as f:
                policy_record = pickle.load(f)
            if "actions" not in policy_record:
                raise KeyError(f"policy record has no actions: {policy_path}")
            actions.append(np.asarray(policy_record["actions"]))

        stac_scores = _stac_single(np.stack(actions, axis=0), int(env_record.get("replan_steps", 1)))
        episodes.append(
            EpisodeScore(
                episode_id=_episode_id_from_env_record(env_record, env_path),
                task_id=task_id,
                episode_idx=episode_idx,
                episode_success=bool(env_record.get("episode_success")),
                source_json=env_record.get("semantic_eval_json_path"),
                video_path=env_record.get("mp4_path"),
                forced_fault=env_record.get("forced_fault"),
                score=_select_score(stac_scores, score_time),
            )
        )
    return episodes


def _calibration_holdout(
    episodes: list[EpisodeScore],
    *,
    seed: int,
    seen_train_ratio: float,
) -> list[EpisodeScore]:
    by_task: dict[int, list[EpisodeScore]] = defaultdict(list)
    for episode in episodes:
        by_task[episode.task_id].append(episode)
    rng = np.random.default_rng(seed)
    calibration: list[EpisodeScore] = []
    for task_id in sorted(by_task):
        task_episodes = sorted(by_task[task_id], key=lambda item: item.episode_idx)
        indices = np.arange(len(task_episodes))
        rng.shuffle(indices)
        split_idx = int(seen_train_ratio * len(indices))
        calibration.extend(task_episodes[int(i)] for i in indices[split_idx:])
    return calibration or episodes


def _choose_threshold(episodes: list[EpisodeScore], *, target_fpr: float) -> float:
    success_scores = sorted(float(ep.score) for ep in episodes if ep.episode_success)
    if not success_scores:
        all_scores = [float(ep.score) for ep in episodes]
        return max(all_scores, default=0.0) + 1e-6
    q = max(0.0, min(1.0, 1.0 - target_fpr))
    index = min(len(success_scores) - 1, max(0, math.ceil(q * len(success_scores)) - 1))
    return float(success_scores[index])


def _confusion_cell(reference_success: bool, pred_detected: bool) -> str:
    if not reference_success and pred_detected:
        return "err->err"
    if not reference_success and not pred_detected:
        return "err->ok"
    if reference_success and pred_detected:
        return "ok->err"
    return "ok->ok"


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "No-Hydra STAC baseline for SAFE/OpenPI policy records. "
            "Computes action-consistency scores directly from policy_records/*.pkl."
        )
    )
    parser.add_argument("--train-root", type=pathlib.Path, default=DEFAULT_TRAIN_ROOT)
    parser.add_argument("--test-root", type=pathlib.Path, default=DEFAULT_TEST_ROOT)
    parser.add_argument("--manifest", type=pathlib.Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output", type=pathlib.Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--method", default="stac_single")
    parser.add_argument("--score-time", choices=["by_final_end", "at_final_end"], default="by_final_end")
    parser.add_argument("--target-fpr", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--seen-train-ratio", type=float, default=0.6)
    args = parser.parse_args()

    train_episodes = _load_episode_scores(args.train_root, score_time=args.score_time)
    test_episodes = _load_episode_scores(args.test_root, score_time=args.score_time)
    calibration = _calibration_holdout(
        train_episodes,
        seed=args.seed,
        seen_train_ratio=args.seen_train_ratio,
    )
    threshold = _choose_threshold(calibration, target_fpr=args.target_fpr)
    manifest = _load_manifest(args.manifest)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as f:
        for episode in sorted(test_episodes, key=lambda item: (item.task_id, item.episode_idx)):
            manifest_row = manifest.get(episode.episode_id, {})
            reference_success = bool(manifest_row.get("success", episode.episode_success))
            pred_detected = bool(episode.score >= threshold)
            row = {
                "episode_id": episode.episode_id,
                "method": args.method,
                "task_id": manifest_row.get("task_id", episode.task_id),
                "source_json": manifest_row.get("source_json", episode.source_json),
                "video_path": manifest_row.get("video_path", episode.video_path),
                "reference_success": reference_success,
                "valid_prediction": True,
                "pred_label": "error" if pred_detected else "ok",
                "pred_detected": pred_detected,
                "pred_error_type": f"{args.method}_failure_score" if pred_detected else None,
                "pred_detect_step": None,
                "score": episode.score,
                "threshold": threshold,
                "score_time": args.score_time,
                "threshold_strategy": "target_fpr",
                "calibration_split": "train_holdout",
                "eval_split": "test_records",
                "target_fpr": args.target_fpr,
                "forced_fault": manifest_row.get("forced_fault", episode.forced_fault),
                "confusion_cell": _confusion_cell(reference_success, pred_detected),
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"Loaded train episodes: {len(train_episodes)}")
    print(f"Calibration episodes: {len(calibration)}")
    print(f"Loaded test episodes: {len(test_episodes)}")
    print(f"Threshold: {threshold:.6g}")
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
