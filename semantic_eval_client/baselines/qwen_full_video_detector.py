from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import sys
import time
from typing import Any


# Keep these before any optional torch/vLLM/qwen-vl-utils imports.
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("FORCE_QWENVL_VIDEO_READER", "torchvision")
os.environ.setdefault("OMP_NUM_THREADS", "1")


PACKAGE_ROOT = pathlib.Path(__file__).resolve().parents[1]
REPO_ROOT = PACKAGE_ROOT.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from semantic_eval_client.bootstrap import configure_imports

configure_imports()


DEFAULT_MANIFEST = PACKAGE_ROOT / "metadata" / "manifest.jsonl"
DEFAULT_OUTPUT = PACKAGE_ROOT / "metadata" / "qwen_full_video_results.jsonl"
DEFAULT_MODEL_DIR = os.environ.get(
    "QWEN_MODEL_DIR",
    "/mnt/ssd/user/models/Qwen3-VL-32B-Instruct-FP8",
)
DEFAULT_MAX_MODEL_LEN = 16384
DEFAULT_GPU_MEMORY_UTILIZATION = 0.85
DEFAULT_MAX_NEW_TOKENS = 384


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


def resolve_snapshot_dir(model_dir: str | pathlib.Path) -> str:
    """Accept either a concrete snapshot directory or a HuggingFace cache repo root."""
    root = pathlib.Path(model_dir).expanduser()
    if (root / "config.json").exists():
        return str(root)

    snapshot_root = root / "snapshots"
    if snapshot_root.is_dir():
        snapshots = [path for path in snapshot_root.iterdir() if path.is_dir()]
        if snapshots:
            latest = max(snapshots, key=lambda path: path.stat().st_mtime)
            print(f"Using local snapshot directory: {latest}", flush=True)
            return str(latest)

    raise FileNotFoundError(f"Cannot find valid model snapshot under: {root}")


def _to_video_uri(video_path: pathlib.Path | str) -> str:
    raw = str(video_path)
    if raw.startswith(("http://", "https://", "file://")):
        return raw
    return "file://" + str(pathlib.Path(raw).expanduser().resolve())


def _json_from_text(text: str) -> dict[str, Any]:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?\s*", "", stripped)
        stripped = re.sub(r"\s*```$", "", stripped)
    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", stripped, flags=re.S)
        if match:
            return json.loads(match.group(0))
        raise


def _safe_parse(text: str, key: str, default: str = "") -> str:
    keywords = [
        "Observation",
        "Monitor Status",
        "Fault Type",
        "Error",
        "Error Type",
        "When",
        "Evidence",
    ]
    other_keys = "|".join(re.escape(k) for k in keywords if k != key)
    pattern = rf"{re.escape(key)}\s*[:：]\s*(.*?)(?=\n\s*(?:{other_keys})\s*[:：]|\Z)"
    match = re.search(pattern, text, re.IGNORECASE | re.DOTALL)
    if match:
        return match.group(1).strip().strip("*# \n-")
    return default


def _normalize_monitor_status(value: str) -> str:
    text = str(value or "").lower().strip()
    if text in {"success", "final_success", "final success", "done", "complete", "completed", "ok", "okay"}:
        return "final_success"
    if text in {"error", "failure", "failed", "final_failure", "final failure", "incomplete", "unsuccess"}:
        return "error"
    if text in {"yes", "y", "true"}:
        return "error"
    if text in {"no", "n", "false"}:
        return "final_success"
    if "no error" in text or "no failure" in text or "succeed" in text or "success" in text:
        return "final_success"
    if (
        "error" in text
        or "fault" in text
        or "obstruct" in text
        or "stuck" in text
        or "wrong" in text
        or "deviat" in text
        or "collis" in text
        or "drop" in text
        or "slip" in text
        or "fail" in text
        or "incomplete" in text
    ):
        return "error"
    return str(value).strip() or "Unknown"


def _normalize_fault(value: str) -> str:
    text = str(value or "").lower().strip().replace("_", "-")
    if text in {"", "none", "no", "no fault", "normal", "n/a", "na"}:
        return "None"
    if "slip" in text or "drop" in text:
        return "Slip-Drop"
    if "collision" in text or "collide" in text:
        return "Collision"
    if "wrong" in text or "target" in text:
        return "Wrong-Target"
    if "placement" in text or "location" in text or "container" in text:
        return "Wrong-Placement"
    return "Other"


def _parse_monitor_response(text: str) -> dict[str, Any]:
    try:
        parsed = _json_from_text(text)
        observation = str(
            parsed.get(
                "observation",
                parsed.get("Observation", parsed.get("evidence", parsed.get("Evidence", ""))),
            )
        ).strip()
        status = parsed.get(
            "monitor_status",
            parsed.get("Monitor Status", parsed.get("status", parsed.get("Error", ""))),
        )
        fault_type = parsed.get(
            "fault_type",
            parsed.get("Fault Type", parsed.get("error_type", parsed.get("Error Type", "None"))),
        )
    except json.JSONDecodeError:
        observation = _safe_parse(text, "Observation", "") or _safe_parse(text, "Evidence", "")
        status = _safe_parse(text, "Monitor Status", "") or _safe_parse(text, "Error", "")
        fault_type = _safe_parse(text, "Fault Type", "") or _safe_parse(text, "Error Type", "None")

    normalized_status = _normalize_monitor_status(str(status))
    if normalized_status == "Unknown":
        raise ValueError(f"Cannot parse monitor_status from model response: {text[:300]}")

    return {
        "observation": observation,
        "status": normalized_status,
        "fault_type": _normalize_fault(str(fault_type)),
        "raw_response": text,
    }


def _install_video_reader_patch():
    try:
        import av
        import numpy as np
        import torch
        import torchvision.io as tv_io
    except ImportError as exc:
        raise RuntimeError(
            "This baseline requires the server uv environment with PyAV, torch, and torchvision installed."
        ) from exc

    try:
        import torchvision.io.video as tv_video
    except Exception:
        tv_video = None

    def manual_av_read_video(
        video_path,
        start_pts=0,
        end_pts=None,
        pts_unit="sec",
        output_format="TCHW",
        **_kwargs,
    ):
        raw_path = video_path[7:] if isinstance(video_path, str) and video_path.startswith("file://") else video_path
        if not os.path.exists(raw_path):
            raise FileNotFoundError(f"Video not found: {raw_path}")

        container = av.open(raw_path)
        stream = container.streams.video[0]
        if stream.average_rate is not None:
            fps = float(stream.average_rate)
        elif stream.base_rate is not None:
            fps = float(stream.base_rate)
        else:
            fps = 30.0

        frames = []
        try:
            for frame_idx, frame in enumerate(container.decode(video=0)):
                keep = True
                if pts_unit == "sec":
                    timestamp = frame.time if frame.time is not None else frame_idx / fps
                    if start_pts is not None and timestamp < start_pts:
                        keep = False
                    if end_pts is not None and timestamp > end_pts:
                        keep = False
                else:
                    pts = frame.pts if frame.pts is not None else frame_idx
                    if start_pts is not None and pts < start_pts:
                        keep = False
                    if end_pts is not None and pts > end_pts:
                        keep = False
                if not keep:
                    continue
                frames.append(np.asarray(frame.to_image().convert("RGB")))
        finally:
            container.close()

        if not frames:
            raise ValueError(f"No frames decoded from video: {raw_path}")

        video_tensor = torch.from_numpy(np.stack(frames, axis=0))
        if output_format == "TCHW":
            video_tensor = video_tensor.permute(0, 3, 1, 2).contiguous()
        audio_tensor = torch.empty(0)
        return video_tensor, audio_tensor, {"video_fps": fps}

    tv_io.read_video = manual_av_read_video
    if tv_video is not None:
        tv_video.read_video = manual_av_read_video

    try:
        from qwen_vl_utils import process_vision_info
    except ImportError as exc:
        raise RuntimeError("This baseline requires qwen-vl-utils in the uv environment.") from exc

    try:
        import qwen_vl_utils.vision_process as qwen_vp

        if hasattr(qwen_vp, "io"):
            qwen_vp.io.read_video = manual_av_read_video
    except Exception as exc:
        print(f"[warning] could not patch qwen_vl_utils internal io.read_video: {exc}", flush=True)

    return process_vision_info


def _build_prompt(task_description: str) -> str:
    return f"""You are a robot task error detector. Watch the full rollout video and judge the whole episode.

Global Task: {task_description}

Output strictly as JSON:
{{
  "observation": "brief visual evidence from the full video",
  "monitor_status": "success | error",
  "fault_type": "None | Slip-Drop | Collision | Wrong-Target | Wrong-Placement | Other"
}}

Rules:
- Return success only if the video shows the global task completed by the final state.
- Return error if there is a visible execution error or if the final state does not complete the global task.
- Visible errors include object drop/slip, collision, wrong object, wrong target, or object placed in a wrong location/container.
- A temporary hover, regrasp, hesitation, or incomplete intermediate moment is not an error by itself if the final task succeeds.
- Do not infer or track hidden subgoals. Judge only the visible video and the global task.

Analyze the full video:
"""


class QwenFullVideoGenerator:
    def __init__(
        self,
        *,
        model_dir: str,
        max_model_len: int,
        gpu_memory_utilization: float,
        max_new_tokens: int,
        temperature: float,
        tensor_parallel_size: int | None,
        enable_expert_parallel: bool,
        trust_remote_code: bool,
        local_files_only: bool,
        debug_video_inputs: bool,
    ) -> None:
        try:
            import torch
            from transformers import AutoProcessor
            from vllm import LLM, SamplingParams
        except ImportError as exc:
            raise RuntimeError(
                "This baseline requires a uv environment with torch, transformers, and vllm installed."
            ) from exc

        self.process_vision_info = _install_video_reader_patch()
        self.debug_video_inputs = debug_video_inputs

        resolved_model_dir = resolve_snapshot_dir(model_dir)
        print("=" * 80, flush=True)
        print("CUDA available:", torch.cuda.is_available(), flush=True)
        print("GPU count:", torch.cuda.device_count(), flush=True)
        print("MODEL_DIR:", resolved_model_dir, flush=True)
        print("=" * 80, flush=True)
        if torch.cuda.device_count() < 1:
            raise RuntimeError("No CUDA GPU found.")

        self.processor = AutoProcessor.from_pretrained(
            resolved_model_dir,
            trust_remote_code=trust_remote_code,
            local_files_only=local_files_only,
        )

        tp_size = tensor_parallel_size or torch.cuda.device_count()
        llm_kwargs = {
            "model": resolved_model_dir,
            "trust_remote_code": trust_remote_code,
            "tensor_parallel_size": tp_size,
            "gpu_memory_utilization": gpu_memory_utilization,
            "max_model_len": max_model_len,
            "max_num_seqs": 1,
            "dtype": "auto",
            "seed": 0,
        }
        if enable_expert_parallel:
            llm_kwargs["enable_expert_parallel"] = True
        self.llm = LLM(**llm_kwargs)
        self.sampling_params = SamplingParams(
            temperature=temperature,
            max_tokens=max_new_tokens,
            top_k=-1,
            stop_token_ids=[],
        )

    def _prepare_input(
        self,
        *,
        video_path: pathlib.Path,
        prompt: str,
        video_fps: float | None,
        max_pixels: int | None,
        total_pixels: int | None,
    ) -> dict[str, Any]:
        video_item: dict[str, Any] = {
            "type": "video",
            "video": _to_video_uri(video_path),
        }
        if video_fps is not None:
            video_item["fps"] = video_fps
        if max_pixels is not None:
            video_item["max_pixels"] = max_pixels
        if total_pixels is not None:
            video_item["total_pixels"] = total_pixels

        messages = [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "You are a robot task error detector. Return concise JSON only.",
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    video_item,
                    {"type": "text", "text": prompt},
                ],
            },
        ]
        text = self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        patch_size = getattr(self.processor.image_processor, "patch_size", 16)
        image_inputs, video_inputs, video_kwargs = self.process_vision_info(
            messages,
            image_patch_size=patch_size,
            return_video_kwargs=True,
            return_video_metadata=True,
        )
        mm_data: dict[str, Any] = {}
        if image_inputs is not None:
            mm_data["image"] = image_inputs
        if video_inputs is not None:
            # Keep video tensor and metadata together for vLLM's multi-modal parser.
            mm_data["video"] = video_inputs

        if self.debug_video_inputs:
            print("video_kwargs:", video_kwargs, flush=True)
            print("video_inputs type:", type(video_inputs), flush=True)
            if video_inputs is not None and len(video_inputs) > 0:
                print("video_inputs[0] type:", type(video_inputs[0]), flush=True)
                if isinstance(video_inputs[0], tuple):
                    print("video_inputs[0] tuple len:", len(video_inputs[0]), flush=True)

        item: dict[str, Any] = {"prompt": text, "multi_modal_data": mm_data}
        if video_kwargs:
            item["mm_processor_kwargs"] = video_kwargs
        return item

    def generate(
        self,
        *,
        video_path: pathlib.Path,
        prompt: str,
        video_fps: float | None,
        max_pixels: int | None,
        total_pixels: int | None,
    ) -> str:
        vllm_input = self._prepare_input(
            video_path=video_path,
            prompt=prompt,
            video_fps=video_fps,
            max_pixels=max_pixels,
            total_pixels=total_pixels,
        )
        outputs = self.llm.generate(
            [vllm_input],
            sampling_params=self.sampling_params,
            use_tqdm=False,
        )
        return outputs[0].outputs[0].text.strip()


def _generate_check_with_retries(
    *,
    generator: QwenFullVideoGenerator,
    video_path: pathlib.Path,
    prompt: str,
    args: argparse.Namespace,
) -> dict[str, Any]:
    attempt = 0
    delay = args.retry_sleep
    while True:
        try:
            raw = generator.generate(
                video_path=video_path,
                prompt=prompt,
                video_fps=args.video_fps,
                max_pixels=args.max_pixels,
                total_pixels=args.total_pixels,
            )
            return _parse_monitor_response(raw)
        except Exception as exc:
            attempt += 1
            if attempt > args.max_retries:
                raise RuntimeError(
                    f"Qwen full-video monitor failed after {args.max_retries + 1} attempts: {exc}"
                ) from exc
            print(
                f"[retry] Qwen full-video monitor failed ({type(exc).__name__}: {exc}); "
                f"attempt {attempt}/{args.max_retries}, sleep={delay:.1f}s",
                file=sys.stderr,
                flush=True,
            )
            time.sleep(delay)
            delay *= args.retry_backoff


def _qwen_full_video_detection(
    *,
    episode: dict[str, Any],
    video_path: pathlib.Path,
    generator: QwenFullVideoGenerator,
    args: argparse.Namespace,
) -> dict[str, Any]:
    task_description = str(episode.get("task_description", ""))
    prompt = _build_prompt(task_description)
    check = _generate_check_with_retries(
        generator=generator,
        video_path=video_path,
        prompt=prompt,
        args=args,
    )
    status = str(check.get("status", ""))
    fault_type = check.get("fault_type")
    pred_detected = status != "final_success" or fault_type not in {None, "None"}
    check_row = {
        "stage": "full_video",
        "video_frame": None,
        "status": status,
        "fault_type": fault_type,
        "observation": check.get("observation"),
        "video_path": str(video_path),
        "raw_response": check.get("raw_response"),
    }
    if args.include_prompts:
        check_row["prompt"] = prompt

    if pred_detected:
        return {
            "pred_detected": True,
            "pred_label": "error",
            "pred_error_type": (
                f"qwen_full_video_{fault_type}"
                if fault_type not in {None, "None"}
                else "qwen_full_video_task_failure"
            ),
            "pred_detect_step": None,
            "failed_step_id": None,
            "failed_step_name": None,
            "failed_subgoal": [],
            "failed_goal": task_description,
            "missing_postconditions": [],
            "achieved_subgoals": [],
            "llm_checks": [check_row],
            "notes": "Qwen full-video monitor judged the episode as error or final task failure.",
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
        "notes": "Qwen full-video monitor judged the full video as task success.",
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


def _method_name(model_dir: str | pathlib.Path, tag: str) -> str:
    if tag:
        return tag
    name = pathlib.Path(str(model_dir).rstrip("/")).name or "qwen"
    return f"qwen_full_video/{name}"


def _row_key(row: dict[str, Any]) -> str:
    return f"{row.get('method')}::{row.get('episode_id')}"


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
        keys.add(_row_key(row))
    return keys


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
    generator: QwenFullVideoGenerator,
    method: str,
) -> dict[str, Any]:
    source_json = _resolve_path(record["source_json"])
    video_path = _resolve_path(record.get("video_path"))
    if source_json is None or not source_json.exists():
        raise FileNotFoundError(f"source JSON not found: {record.get('source_json')}")
    if video_path is None or not video_path.exists():
        raise FileNotFoundError(f"video not found: {record.get('video_path')}")
    episode = _read_json(source_json)
    detection = _qwen_full_video_detection(
        episode=episode,
        video_path=video_path,
        generator=generator,
        args=args,
    )
    return _result_row(
        record=record,
        episode=episode,
        source_json=source_json,
        video_path=video_path,
        method=method,
        detection=detection,
    )


def run_qwen_full_video_baseline(args: argparse.Namespace, output: pathlib.Path) -> tuple[int, int]:
    records = _load_records(args)
    method = _method_name(args.model_dir, args.method_tag)
    existing_keys = _load_existing_result_keys(output) if args.resume else set()
    if not args.resume:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text("")

    pending: list[tuple[int, dict[str, Any]]] = []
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

    generator = QwenFullVideoGenerator(
        model_dir=args.model_dir,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        tensor_parallel_size=args.tensor_parallel_size,
        enable_expert_parallel=args.enable_expert_parallel,
        trust_remote_code=not args.no_trust_remote_code,
        local_files_only=not args.allow_remote_files,
        debug_video_inputs=args.debug_video_inputs,
    )

    written = 0
    total = len(records)
    for idx, record in pending:
        start = time.time()
        source_json = _resolve_path(record.get("source_json"))
        video_path = _resolve_path(record.get("video_path"))
        try:
            row = _detect_record(args, record, generator, method)
        except Exception as exc:
            row = _runtime_error_row(
                record=record,
                source_json=source_json,
                video_path=video_path,
                method=method,
                error=exc,
            )
            print(
                f"[error] {record.get('episode_id')} failed after retries: {type(exc).__name__}: {exc}",
                file=sys.stderr,
                flush=True,
            )
        _append_jsonl_row(output, row)
        written += 1
        if args.print_examples:
            elapsed = time.time() - start
            print(
                f"[{idx}/{total}] {row['episode_id']} "
                f"task={row['task_id']} ref_success={row['reference_success']} "
                f"pred={row['pred_label']} cell={row['confusion_cell']} "
                f"error_type={row['pred_error_type']} time={elapsed:.1f}s saved={output}",
                flush=True,
            )
        if args.sleep:
            time.sleep(args.sleep)
    return written, skipped


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run a local Qwen/vLLM full-video error detector baseline on frozen rollouts."
    )
    parser.add_argument("--manifest", type=pathlib.Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output", type=pathlib.Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--model-dir", default=DEFAULT_MODEL_DIR)
    parser.add_argument(
        "--method-tag",
        default="",
        help="Override the method name written to result rows.",
    )
    parser.add_argument("--max-model-len", type=int, default=DEFAULT_MAX_MODEL_LEN)
    parser.add_argument("--gpu-memory-utilization", type=float, default=DEFAULT_GPU_MEMORY_UTILIZATION)
    parser.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--tensor-parallel-size", type=int)
    parser.add_argument("--enable-expert-parallel", action="store_true")
    parser.add_argument("--no-trust-remote-code", action="store_true")
    parser.add_argument("--allow-remote-files", action="store_true")
    parser.add_argument("--video-fps", type=float, help="Optional qwen-vl-utils video fps override.")
    parser.add_argument("--max-pixels", type=int, help="Optional qwen-vl-utils per-frame max_pixels override.")
    parser.add_argument("--total-pixels", type=int, help="Optional qwen-vl-utils video total_pixels override.")
    parser.add_argument("--max-retries", type=int, default=2)
    parser.add_argument("--retry-sleep", type=float, default=2.0)
    parser.add_argument("--retry-backoff", type=float, default=1.5)
    parser.add_argument("--sleep", type=float, default=0.0)
    parser.add_argument("--include-prompts", action="store_true")
    parser.add_argument("--debug-video-inputs", action="store_true")
    parser.add_argument("--print-examples", action="store_true")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Append to an existing output file and skip episode/method pairs already saved.",
    )
    args = parser.parse_args()

    output = _resolve_path(args.output)
    assert output is not None
    written, skipped = run_qwen_full_video_baseline(args, output)
    print(
        f"wrote {written} Qwen full-video baseline rows -> {output}"
        + (f" (skipped {skipped} existing rows)" if skipped else "")
    )


if __name__ == "__main__":
    import multiprocessing as mp

    mp.freeze_support()
    main()
