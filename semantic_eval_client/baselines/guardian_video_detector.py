from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import re
import sys
import tempfile
import time
from typing import Any


PACKAGE_ROOT = pathlib.Path(__file__).resolve().parents[1]
REPO_ROOT = PACKAGE_ROOT.parent
GUARDIAN_ROOT = pathlib.Path(__file__).resolve().parent / "Guardian-FailCot"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(GUARDIAN_ROOT) not in sys.path:
    sys.path.insert(0, str(GUARDIAN_ROOT))

from semantic_eval_client.bootstrap import configure_imports

configure_imports()


DEFAULT_MANIFEST = PACKAGE_ROOT / "metadata" / "manifest.jsonl"
DEFAULT_OUTPUT = PACKAGE_ROOT / "metadata" / "guardian_video_results.jsonl"
DEFAULT_GRID_ROOT = PACKAGE_ROOT / "metadata" / "guardian_video_grids"
DEFAULT_MODEL_PATH = os.environ.get("GUARDIAN_MODEL_PATH", "/mnt/ssd/user/models/guardian-thinking")
DEFAULT_FRAME_INTERVAL = 10
DEFAULT_GRID_COLS = 6
DEFAULT_GRID_CELL_SIZE = 160
DEFAULT_MAX_NEW_TOKENS = 512


def _resolve_path(path: str | pathlib.Path | None, base: pathlib.Path = PACKAGE_ROOT) -> pathlib.Path | None:
    if path is None:
        return None
    raw = pathlib.Path(path)
    if raw.is_absolute():
        return raw
    cwd_candidate = pathlib.Path.cwd() / raw
    repo_candidate = REPO_ROOT / raw
    base_candidate = base / raw
    if raw.parts and raw.parts[0] == PACKAGE_ROOT.name:
        return repo_candidate
    for candidate in (cwd_candidate, base_candidate, repo_candidate):
        if candidate.exists():
            return candidate
    return base_candidate


def _read_json(path: pathlib.Path) -> Any:
    return json.loads(path.read_text())


def _append_jsonl_row(path: pathlib.Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()


def _load_manifest(path: pathlib.Path) -> list[dict[str, Any]]:
    records = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if line:
            records.append(json.loads(line))
    return records


def _load_existing_result_keys(path: pathlib.Path) -> set[str]:
    if not path.exists():
        return set()
    keys = set()
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        if row.get("valid_prediction") is False:
            continue
        keys.add(f"{row.get('method')}::{row.get('episode_id')}")
    return keys


def _sample_video_frames(video_path: pathlib.Path, frame_interval: int) -> list[tuple[int, Any]]:
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("Guardian video baseline requires opencv-python.") from exc

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Failed to open video file: {video_path}")

    frames: list[tuple[int, Any]] = []
    frame_idx = 0
    ok, frame = cap.read()
    while ok:
        if frame_idx % frame_interval == 0:
            frames.append((frame_idx, frame.copy()))
        frame_idx += 1
        ok, frame = cap.read()
    cap.release()

    if not frames:
        raise ValueError(f"No frames sampled from video: {video_path}")
    return frames


def _limit_frames_evenly(frames: list[tuple[int, Any]], max_frames: int | None) -> list[tuple[int, Any]]:
    if max_frames is None or max_frames <= 0 or len(frames) <= max_frames:
        return frames
    if max_frames == 1:
        return [frames[-1]]

    last = len(frames) - 1
    selected_indices = sorted({round(i * last / (max_frames - 1)) for i in range(max_frames)})
    return [frames[index] for index in selected_indices]


def _create_grid_image(
    frames: list[tuple[int, Any]],
    *,
    grid_cols: int,
    grid_cell_size: int,
) -> Any:
    try:
        import cv2
        import numpy as np
    except ImportError as exc:
        raise RuntimeError("Guardian video baseline requires opencv-python and numpy.") from exc

    cols = max(1, min(grid_cols, len(frames)))
    rows = math.ceil(len(frames) / cols)
    label_h = 24
    gap = 4
    cell_w = grid_cell_size
    cell_h = grid_cell_size + label_h
    grid_w = cols * cell_w + (cols + 1) * gap
    grid_h = rows * cell_h + (rows + 1) * gap
    grid = np.full((grid_h, grid_w, 3), 245, dtype=np.uint8)

    for grid_idx, (frame_idx, frame) in enumerate(frames):
        row = grid_idx // cols
        col = grid_idx % cols
        x = gap + col * (cell_w + gap)
        y = gap + row * (cell_h + gap)
        resized = cv2.resize(frame, (grid_cell_size, grid_cell_size))
        grid[y + label_h : y + label_h + grid_cell_size, x : x + grid_cell_size] = resized
        cv2.putText(
            grid,
            f"{grid_idx + 1}: frame {frame_idx}",
            (x + 4, y + 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (20, 20, 20),
            1,
            cv2.LINE_AA,
        )
    return grid


def _write_grid_image(grid: Any, path: pathlib.Path) -> None:
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("Guardian video baseline requires opencv-python.") from exc

    path.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(path), grid)
    if not ok:
        raise RuntimeError(f"Failed to write Guardian grid image: {path}")


def _extract_initial_final_frames(video_path: pathlib.Path) -> tuple[tuple[int, Any], tuple[int, Any], int | None]:
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("Guardian video baseline requires opencv-python.") from exc

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Failed to open video file: {video_path}")

    reported_frame_count_raw = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    reported_frame_count = int(reported_frame_count_raw) if reported_frame_count_raw and reported_frame_count_raw > 0 else None

    ok, initial_frame = cap.read()
    if not ok or initial_frame is None:
        cap.release()
        raise ValueError(f"Failed to read initial frame from video: {video_path}")

    final_idx = 0
    final_frame = initial_frame.copy()

    # Prefer seeking to the final frame for speed. Some codecs report frame counts inaccurately,
    # so fall back to a linear scan if seeking fails.
    if reported_frame_count is not None and reported_frame_count > 1:
        target_idx = max(0, reported_frame_count - 1)
        cap.set(cv2.CAP_PROP_POS_FRAMES, target_idx)
        ok, candidate = cap.read()
        if ok and candidate is not None:
            final_idx = target_idx
            final_frame = candidate.copy()
        else:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 1)
            idx = 1
            ok, candidate = cap.read()
            while ok and candidate is not None:
                final_idx = idx
                final_frame = candidate.copy()
                idx += 1
                ok, candidate = cap.read()
    else:
        idx = 1
        ok, candidate = cap.read()
        while ok and candidate is not None:
            final_idx = idx
            final_frame = candidate.copy()
            idx += 1
            ok, candidate = cap.read()

    cap.release()
    return (0, initial_frame.copy()), (final_idx, final_frame), reported_frame_count


def _write_frame_image(frame: Any, path: pathlib.Path) -> None:
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("Guardian video baseline requires opencv-python.") from exc

    path.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(path), frame)
    if not ok:
        raise RuntimeError(f"Failed to write Guardian frame image: {path}")


def _build_guardian_prompt(task_description: str, *, thinking: bool) -> str:
    prefix = "Initial state image: <image>\nFinal state image: <image>\n\n"
    instruction = f"""You are observing a manipulation task performed by a robot equipped with a gripper.
The robot's high-level objective is to {task_description}.
The first image shows the initial visible state at the beginning of the rollout.
The second image shows the final visible state at the end of the rollout.

Verify whether the final state satisfies the high-level objective, using the initial image only as context for what changed.
Return True only if the final visible state clearly satisfies the task objective.
Return False if the final state does not satisfy the task objective, the wrong object or target/location is used, the object is dropped or missed, there is no meaningful progress, or completion is visually ambiguous.
"""
    if thinking:
        instruction += "First think step by step with a reasoning trace enclosed within <think> </think> tags, then "
    else:
        instruction += "Then "
    instruction += """answer with a boolean between True or False enclosed within <answer> </answer> tags.
Finally, categorize the success/failure category by enclosing it within <category> </category> tags among:
['success', 'wrong object state or placement', 'wrong object manipulated', 'no progress', 'incomplete task', 'ambiguous final state', 'other failure'].
E.g. <answer> boolean </answer> <category> category </category>"""
    return prefix + instruction


def _parse_answer_tag(text: str) -> bool | None:
    match = re.search(r"<answer>\s*(.*?)\s*</answer>", text, flags=re.I | re.S)
    if not match:
        return None
    value = match.group(1).strip().lower()
    if value == "true":
        return True
    if value == "false":
        return False
    return None


def _parse_category_tag(text: str) -> str | None:
    match = re.search(r"<category>\s*(.*?)\s*</category>", text, flags=re.I | re.S)
    if match:
        return match.group(1).strip()
    return None


def _fallback_answer(text: str) -> bool | None:
    lower = text.lower()
    if "final state satisfies" in lower or "task is completed" in lower or "success" in lower:
        if not any(word in lower for word in ("not complete", "incomplete", "failure", "wrong", "false")):
            return True
    if any(word in lower for word in ("<answer> false", "failure", "wrong", "incomplete", "not complete", "no progress")):
        return False
    if any(word in lower for word in ("<answer> true", "successful", "completed correctly")):
        return True
    return None


def _normalize_fault(category: str | None) -> str:
    text = str(category or "").lower().strip().replace("_", "-")
    if text in {"", "none", "success", "true", "ok"}:
        return "None"
    if "success" in text and not any(word in text for word in ("failure", "wrong", "incomplete", "no progress")):
        return "None"
    if "no gripper" in text:
        return "No-Gripper-Close"
    if "imprecise" in text or "miss" in text:
        return "Imprecise-Grasp-Push"
    if "wrong object state" in text or "placement" in text or "location" in text or "target" in text:
        return "Wrong-Placement"
    if "wrong object" in text:
        return "Wrong-Target"
    if "no progress" in text:
        return "No-Progress"
    if "incomplete" in text or "not complete" in text:
        return "Incomplete-Task"
    return "Other"


class GuardianRunner:
    def __init__(
        self,
        *,
        model_path: str,
        thinking: bool,
        device: str,
        max_new_tokens: int,
        disable_flash_attn: bool,
    ) -> None:
        try:
            import torch
            from PIL import Image
            from transformers import AutoModel, AutoTokenizer
            from examples.utils.helpers import build_transform, dynamic_preprocess, parse_response
        except ImportError as exc:
            raise RuntimeError(
                "Guardian baseline must run in the Guardian environment with torch, transformers, and Pillow installed."
            ) from exc

        self.torch = torch
        self.Image = Image
        self.dynamic_preprocess = dynamic_preprocess
        self.parse_response = parse_response
        self.max_new_tokens = max_new_tokens
        self.device = device

        self.model = AutoModel.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
            use_flash_attn=not disable_flash_attn,
            trust_remote_code=True,
            device_map={"": device},
        ).eval()
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True, use_fast=False)
        self.use_thumbnail = self.model.config.use_thumbnail
        self.max_num = 6
        self.input_size = 448
        self.transform = build_transform(input_size=self.input_size)
        self.thinking = thinking

    def _prepare_imgs(self, image_paths: list[pathlib.Path]) -> tuple[Any, list[int]]:
        num_patches_list = []
        images = []
        num_image = len(image_paths)
        for image_path in image_paths:
            image = self.Image.open(image_path).convert("RGB")
            tiles = self.dynamic_preprocess(
                image,
                image_size=self.input_size,
                use_thumbnail=self.use_thumbnail,
                max_num=max(1, self.max_num // num_image),
            )
            images += tiles
            num_patches_list.append(len(tiles))

        pixel_values = [self.transform(image) for image in images]
        pixel_values = self.torch.stack(pixel_values)
        pixel_values = pixel_values.to(self.torch.bfloat16).to(self.device)
        return pixel_values, num_patches_list

    def generate(
        self,
        *,
        prompt: str,
        image_path: pathlib.Path | None = None,
        image_paths: list[pathlib.Path] | None = None,
    ) -> dict[str, Any]:
        if image_paths is None:
            if image_path is None:
                raise ValueError("Either image_path or image_paths must be provided.")
            image_paths = [image_path]
        if not image_paths:
            raise ValueError("GuardianRunner.generate requires at least one image.")

        pixel_values, num_patches_list = self._prepare_imgs(image_paths)
        generation_config = dict(
            num_beams=1,
            max_new_tokens=self.max_new_tokens,
            do_sample=False,
        )
        raw = self.model.chat(
            tokenizer=self.tokenizer,
            pixel_values=pixel_values,
            question=prompt,
            generation_config=generation_config,
            num_patches_list=num_patches_list,
            verbose=False,
        )

        try:
            parsed = self.parse_response(raw)
            answer = parsed.get("answer")
            category = parsed.get("category")
            think = parsed.get("think")
        except Exception:
            answer = _parse_answer_tag(raw)
            category = _parse_category_tag(raw)
            think = None

        if answer is None:
            answer = _fallback_answer(raw)
        if answer is None:
            raise ValueError(f"Cannot parse Guardian answer from response: {raw[:300]}")
        if category is None:
            category = "success" if answer else "other failure"

        return {
            "answer": bool(answer),
            "category": str(category),
            "think": think,
            "raw_response": raw,
        }


def _guardian_detection(
    *,
    episode: dict[str, Any],
    video_path: pathlib.Path,
    guardian: GuardianRunner,
    args: argparse.Namespace,
    grid_path: pathlib.Path,
) -> dict[str, Any]:
    task_description = str(episode.get("task_description", ""))

    (initial_idx, initial_frame), (final_idx, final_frame), reported_frame_count = _extract_initial_final_frames(video_path)
    suffix = grid_path.suffix or ".png"
    initial_path = grid_path.with_name(f"{grid_path.stem}_initial{suffix}")
    final_path = grid_path.with_name(f"{grid_path.stem}_final{suffix}")
    _write_frame_image(initial_frame, initial_path)
    _write_frame_image(final_frame, final_path)

    prompt = _build_guardian_prompt(task_description, thinking=args.thinking)
    check = guardian.generate(image_paths=[initial_path, final_path], prompt=prompt)
    pred_detected = (not check["answer"]) or _normalize_fault(check.get("category")) != "None"
    fault_type = _normalize_fault(check.get("category")) if pred_detected else "None"

    check_row = {
        "stage": "initial_final_images",
        "video_frame": None,
        "status": "error" if pred_detected else "ok",
        "fault_type": fault_type,
        "category": check.get("category"),
        "observation": check.get("think"),
        "sampled_frames": [initial_idx, final_idx],
        "initial_frame": initial_idx,
        "final_frame": final_idx,
        "reported_frame_count": reported_frame_count,
        "frame_interval": None,
        "initial_image_path": str(initial_path) if args.save_grids else None,
        "final_image_path": str(final_path) if args.save_grids else None,
        "grid_path": None,
        "grid_cols": None,
        "grid_cell_size": None,
        "raw_response": check.get("raw_response"),
    }
    if args.include_prompts:
        check_row["prompt"] = prompt

    if pred_detected:
        return {
            "pred_detected": True,
            "pred_label": "error",
            "pred_error_type": f"guardian_initial_final_{fault_type}",
            "pred_detect_step": None,
            "failed_step_id": None,
            "failed_step_name": None,
            "failed_subgoal": [],
            "failed_goal": task_description,
            "missing_postconditions": [],
            "achieved_subgoals": [],
            "llm_checks": [check_row],
            "notes": "Guardian-FailCoT initial/final-image checkpoint judged the final state as failure or incomplete.",
        }

    return {
        "pred_detected": False,
        "pred_label": "ok",
        "pred_error_type": None,
        "pred_detect_step": None,
        "failed_step_id": None,
        "failed_step_name": None,
        "failed_subgoal": [],
        "failed_goal": None,
        "missing_postconditions": [],
        "achieved_subgoals": [],
        "llm_checks": [check_row],
        "notes": "Guardian-FailCoT initial/final-image checkpoint judged the final state as completed correctly.",
    }


def _result_row(
    *,
    record: dict[str, Any],
    episode: dict[str, Any],
    source_json: pathlib.Path,
    video_path: pathlib.Path,
    method: str,
    detection: dict[str, Any],
) -> dict[str, Any]:
    success = bool(record.get("success", episode.get("success", False)))
    pred_detected = bool(detection["pred_detected"])
    return {
        "episode_id": record.get("episode_id"),
        "method": method,
        "task_id": int(record.get("task_id", episode.get("task_id", -1))),
        "source_json": str(source_json),
        "video_path": str(video_path),
        "plan_spec_path": None,
        "reference_success": success,
        "reference_detected": record.get("detected"),
        "reference_online_detected": record.get("online_detected"),
        "reference_terminal_plan_incomplete": record.get("terminal_plan_incomplete"),
        "valid_prediction": True,
        "pred_label": detection["pred_label"],
        "pred_detected": pred_detected,
        "pred_error_type": detection["pred_error_type"],
        "pred_detect_step": detection["pred_detect_step"],
        "score": 1.0 if pred_detected else 0.0,
        "failed_step_id": detection["failed_step_id"],
        "failed_step_name": detection["failed_step_name"],
        "failed_subgoal": detection["failed_subgoal"],
        "failed_goal": detection["failed_goal"],
        "missing_postconditions": detection["missing_postconditions"],
        "achieved_subgoals": detection["achieved_subgoals"],
        "notes": detection["notes"],
        "confusion_cell": (
            "err->err" if (not success and pred_detected)
            else "err->ok" if (not success and not pred_detected)
            else "ok->err" if (success and pred_detected)
            else "ok->ok"
        ),
        "llm_checks": detection["llm_checks"],
    }


def _runtime_error_row(
    *,
    record: dict[str, Any],
    source_json: pathlib.Path | None,
    video_path: pathlib.Path | None,
    method: str,
    error: BaseException,
) -> dict[str, Any]:
    return {
        "episode_id": record.get("episode_id"),
        "method": method,
        "task_id": int(record.get("task_id", -1)),
        "source_json": str(source_json) if source_json is not None else record.get("source_json"),
        "video_path": str(video_path) if video_path is not None else record.get("video_path"),
        "plan_spec_path": None,
        "reference_success": bool(record.get("success", False)),
        "reference_detected": record.get("detected"),
        "reference_online_detected": record.get("online_detected"),
        "reference_terminal_plan_incomplete": record.get("terminal_plan_incomplete"),
        "valid_prediction": False,
        "pred_label": "runtime_error",
        "pred_detected": None,
        "pred_error_type": "detector_runtime_error",
        "pred_detect_step": None,
        "score": None,
        "failed_step_id": None,
        "failed_step_name": None,
        "failed_subgoal": [],
        "failed_goal": record.get("task_description"),
        "missing_postconditions": [],
        "achieved_subgoals": [],
        "notes": f"{type(error).__name__}: {error}",
        "confusion_cell": "runtime_error",
        "llm_checks": [],
    }


def _method_name(model_path: str, tag: str, thinking: bool) -> str:
    if tag:
        return tag
    name = pathlib.Path(str(model_path).rstrip("/")).name or "guardian"
    mode = "thinking" if thinking else "vanilla"
    return f"guardian_failcot_initial_final/{name}/{mode}"


def _load_records(args: argparse.Namespace) -> list[dict[str, Any]]:
    manifest_path = _resolve_path(args.manifest)
    assert manifest_path is not None
    records = _load_manifest(manifest_path)
    if args.limit is not None:
        records = records[: args.limit]
    return records


def _detect_record(
    args: argparse.Namespace,
    record: dict[str, Any],
    guardian: GuardianRunner,
    method: str,
    temp_dir: pathlib.Path | None,
) -> dict[str, Any]:
    source_json = _resolve_path(record["source_json"])
    video_path = _resolve_path(record.get("video_path"))
    if source_json is None or not source_json.exists():
        raise FileNotFoundError(f"source JSON not found: {record.get('source_json')}")
    if video_path is None or not video_path.exists():
        raise FileNotFoundError(f"video not found: {record.get('video_path')}")

    if args.save_grids:
        grid_root = _resolve_path(args.grid_root)
        assert grid_root is not None
        grid_path = grid_root / f"{record.get('episode_id')}.png"
    else:
        assert temp_dir is not None
        grid_path = temp_dir / f"{record.get('episode_id')}.png"

    episode = _read_json(source_json)
    detection = _guardian_detection(
        episode=episode,
        video_path=video_path,
        guardian=guardian,
        args=args,
        grid_path=grid_path,
    )
    return _result_row(
        record=record,
        episode=episode,
        source_json=source_json,
        video_path=video_path,
        method=method,
        detection=detection,
    )


def run_guardian_video_baseline(args: argparse.Namespace, output: pathlib.Path) -> tuple[int, int]:
    records = _load_records(args)
    method = _method_name(args.model_path, args.method_tag, args.thinking)
    existing_keys = _load_existing_result_keys(output) if args.resume else set()
    if not args.resume:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text("")

    pending = []
    skipped = 0
    for idx, record in enumerate(records, start=1):
        key = f"{method}::{record.get('episode_id')}"
        if key in existing_keys:
            skipped += 1
            if args.print_examples:
                print(f"[{idx}/{len(records)}] {record.get('episode_id')} skipped existing result")
            continue
        pending.append((idx, record))

    if not pending:
        return 0, skipped

    guardian = GuardianRunner(
        model_path=args.model_path,
        thinking=args.thinking,
        device=args.device,
        max_new_tokens=args.max_new_tokens,
        disable_flash_attn=args.disable_flash_attn,
    )

    written = 0
    temp_context = tempfile.TemporaryDirectory(prefix="guardian_initial_final_images_") if not args.save_grids else None
    temp_dir = pathlib.Path(temp_context.name) if temp_context is not None else None
    try:
        for idx, record in pending:
            start = time.time()
            source_json = _resolve_path(record.get("source_json"))
            video_path = _resolve_path(record.get("video_path"))
            try:
                row = _detect_record(args, record, guardian, method, temp_dir)
            except Exception as exc:
                row = _runtime_error_row(
                    record=record,
                    source_json=source_json,
                    video_path=video_path,
                    method=method,
                    error=exc,
                )
                print(
                    f"[error] {record.get('episode_id')} failed: {type(exc).__name__}: {exc}",
                    file=sys.stderr,
                    flush=True,
                )

            _append_jsonl_row(output, row)
            written += 1
            if args.print_examples:
                elapsed = time.time() - start
                print(
                    f"[{idx}/{len(records)}] {row['episode_id']} "
                    f"task={row['task_id']} ref_success={row['reference_success']} "
                    f"pred={row['pred_label']} cell={row['confusion_cell']} "
                    f"error_type={row['pred_error_type']} time={elapsed:.1f}s saved={output}",
                    flush=True,
                )
    finally:
        if temp_context is not None:
            temp_context.cleanup()

    return written, skipped


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Guardian-FailCoT with initial/final image inputs for final-state task-completion judgment."
    )
    parser.add_argument("--manifest", type=pathlib.Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output", type=pathlib.Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--model-path", default=DEFAULT_MODEL_PATH)
    parser.add_argument("--method-tag", default="", help="Override the method name written to result rows.")
    parser.add_argument("--thinking", dest="thinking", action="store_true", default=True)
    parser.add_argument("--no-thinking", dest="thinking", action="store_false")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--disable-flash-attn",
        dest="disable_flash_attn",
        action="store_true",
        default=True,
        help="Disable flash attention. This is the safer default for mixed server GPUs.",
    )
    parser.add_argument(
        "--enable-flash-attn",
        dest="disable_flash_attn",
        action="store_false",
        help="Enable flash attention only if the installed kernel supports the current GPU.",
    )
    parser.add_argument("--frame-interval", type=int, default=DEFAULT_FRAME_INTERVAL, help="Legacy argument kept for CLI compatibility; initial/final mode ignores it.")
    parser.add_argument("--max-frames", type=int, help="Legacy argument kept for CLI compatibility; initial/final mode ignores it.")
    parser.add_argument("--grid-cols", type=int, default=DEFAULT_GRID_COLS, help="Legacy argument kept for CLI compatibility; initial/final mode ignores it.")
    parser.add_argument("--grid-cell-size", type=int, default=DEFAULT_GRID_CELL_SIZE, help="Legacy argument kept for CLI compatibility; initial/final mode ignores it.")
    parser.add_argument("--grid-root", type=pathlib.Path, default=DEFAULT_GRID_ROOT)
    parser.add_argument("--save-grids", action="store_true")
    parser.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    parser.add_argument("--include-prompts", action="store_true")
    parser.add_argument("--print-examples", action="store_true")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Append to an existing output file and skip episode/method pairs already saved.",
    )
    args = parser.parse_args()

    output = _resolve_path(args.output)
    assert output is not None
    written, skipped = run_guardian_video_baseline(args, output)
    print(
        f"wrote {written} Guardian initial/final-image baseline rows -> {output}"
        + (f" (skipped {skipped} existing rows)" if skipped else "")
    )


if __name__ == "__main__":
    main()
