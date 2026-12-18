"""Collect OpenPI LIBERO rollouts with controlled execution faults.

Select the LIBERO policy and checkpoint on the OpenPI server. This client
requests actions from that server and records videos, scene-graph transitions,
fault metadata, and environment outcomes for clean and perturbed trials.
Collection-time monitor fields are metadata. The released paper metrics
are produced by replaying the traces with RelVerify.

Example:
    python semantic_eval_client/collection/collect_plan_spec_fault_rollouts.py \\
        --args.host <OPENPI_HOST> \\
        --args.task-id 0 \\
        --args.plan-spec-path semantic_eval_client/plan_specs/libero_10_task0_plan_dag_gpt55.json \\
        --args.cases-per-fault 10
"""
from __future__ import annotations

import collections
import dataclasses
import json
import logging
import math
import os
import pathlib
import pickle
import sys
from typing import Any

for _k in ("http_proxy", "https_proxy", "all_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
    os.environ.pop(_k, None)


def _default_mujoco_gl_backend() -> str:
    if sys.platform == "darwin":
        return "cgl"
    if sys.platform.startswith("linux"):
        return "egl"
    return "glfw"


os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/numba_cache")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig")
if os.environ.get("MUJOCO_GL") == "cgl" and sys.platform != "darwin":
    os.environ["MUJOCO_GL"] = _default_mujoco_gl_backend()
else:
    os.environ.setdefault("MUJOCO_GL", _default_mujoco_gl_backend())

PACKAGE_ROOT = pathlib.Path(__file__).resolve().parents[1]
DEFAULT_DATA_ROOT = PACKAGE_ROOT.parent / "data" / "generated"
SEMANTIC_EVAL_DATA_ROOT = pathlib.Path(
    os.environ.get("SEMANTIC_EVAL_DATA_ROOT", str(DEFAULT_DATA_ROOT))
)
if str(PACKAGE_ROOT.parent) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT.parent))

from semantic_eval_client.bootstrap import configure_imports, vendor_path

configure_imports()

import imageio
import numpy as np
import tqdm
import tyro

import torch as _torch

_orig_torch_load = _torch.load


def _patched_torch_load(*args, **kwargs):
    kwargs.setdefault("weights_only", False)
    return _orig_torch_load(*args, **kwargs)


_torch.load = _patched_torch_load

from libero.libero import benchmark
from libero.libero import get_libero_path
from libero.libero.envs import OffScreenRenderEnv
from openpi_client import image_tools
from openpi_client import websocket_client_policy as _websocket_client_policy

from vla_runtime.libero_task_utils import default_annotator_spec, load_annotator_class
from vla_runtime.plan_spec_monitor import PlanSpecMonitor

from semantic_eval_client.collection.fault_injector import ALL_FAULT_TYPES, FaultInjector


LIBERO_DUMMY_ACTION = [0.0] * 6 + [-1.0]
LIBERO_ENV_RESOLUTION = 256
DEFAULT_OUTPUT_ROOT = SEMANTIC_EVAL_DATA_ROOT / "plan_spec_fault_rollouts"


def _resolve_output_root(path: str) -> pathlib.Path:
    output_root = pathlib.Path(path)
    if not output_root.is_absolute():
        output_root = PACKAGE_ROOT / output_root
    return output_root


def _resolve_optional_root(path: str | None) -> pathlib.Path | None:
    if not path:
        return None
    root = pathlib.Path(path)
    if not root.is_absolute():
        root = PACKAGE_ROOT / root
    return root


@dataclasses.dataclass
class Args:
    task_suite: str = "libero_10"
    task_id: int = 0
    plan_spec_path: str | None = None
    annotator: str | None = None

    host: str = "0.0.0.0"
    port: int = 8000
    resize_size: int = 224
    replan_steps: int = 5

    num_steps_wait: int = 10
    cases_per_fault: int = 10
    fault_types: tuple[str, ...] = ()
    include_clean: bool = False
    clean_only: bool = False
    stop_on_detection: bool = False

    output_root: str = str(DEFAULT_OUTPUT_ROOT)
    seed: int = 7

    safe_record_root: str | None = None
    safe_run_note: str = "planspec_safe_records"
    save_safe_env_records: bool = False
    save_wrist_video: bool = False


def _relation_key(rel: dict) -> tuple:
    return (
        rel.get("relation_type"),
        rel.get("subject_label"),
        rel.get("object_label"),
        rel.get("object_label_1"),
        rel.get("object_label_2"),
        rel.get("object_value"),
    )


def _sg_diff(prev: list[dict], curr: list[dict]) -> dict[str, list[dict]]:
    prev_keys = {_relation_key(r) for r in prev}
    curr_keys = {_relation_key(r) for r in curr}
    return {
        "added": [r for r in curr if _relation_key(r) not in prev_keys],
        "removed": [r for r in prev if _relation_key(r) not in curr_keys],
    }


def _max_steps_for_suite(suite: str) -> int:
    return {
        "libero_spatial": 220,
        "libero_object": 280,
        "libero_goal": 300,
        "libero_10": 520,
        "libero_90": 400,
    }[suite]


def _default_plan_path(task_suite: str, task_id: int) -> pathlib.Path:
    dag_path = PACKAGE_ROOT / "plan_specs" / f"{task_suite}_task{task_id}_plan_dag_gpt55.json"
    if dag_path.exists():
        return dag_path
    return vendor_path("task_specs", "plan_specs", f"{task_suite}_task{task_id}_plan_two_stage_gpt55.json")


def _resolve_plan_path(args: Args) -> pathlib.Path:
    path = pathlib.Path(args.plan_spec_path) if args.plan_spec_path else _default_plan_path(args.task_suite, args.task_id)
    if not path.is_absolute():
        candidates = [
            PACKAGE_ROOT / path,
            PACKAGE_ROOT.parent / path,
            vendor_path(str(path)),
        ]
        path = next((candidate for candidate in candidates if candidate.exists()), candidates[0])
    if not path.exists():
        raise FileNotFoundError(f"PlanSpec not found: {path}")
    return path


def _load_plan_data(path: pathlib.Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def _monitor_entry(report) -> dict[str, Any]:
    return {
        "current_step_id": report.current_step_id,
        "current_step_name": report.current_step_name,
        "completed_step_ids": report.completed_step_ids,
        "all_completed_step_ids": getattr(report, "all_completed_step_ids", []),
        "available_step_ids": getattr(report, "available_step_ids", []),
        "active_step_ids": getattr(report, "active_step_ids", []),
        "observed_effects": report.observed_effects,
        "violations": [v.to_dict() for v in report.violations],
        "done": report.done,
        "step_started": report.step_started,
        "pending_frames": report.pending_frames,
        "pending_postconditions": report.pending_postconditions,
    }


def _violation_key(violation: dict[str, Any]) -> tuple:
    return (
        violation.get("type"),
        violation.get("step_id"),
        violation.get("step_name"),
        violation.get("predicate"),
    )


def _last_plan_monitor_entry(trajectory: list[dict[str, Any]]) -> dict[str, Any] | None:
    for item in reversed(trajectory):
        entry = item.get("plan_monitor")
        if isinstance(entry, dict):
            return entry
    return None


def _final_step(trajectory: list[dict[str, Any]]) -> int | None:
    for item in reversed(trajectory):
        if "step" in item:
            return int(item["step"])
    return None


def _terminal_plan_status(
    trajectory: list[dict[str, Any]],
    env_done: bool,
) -> dict[str, Any]:
    final_monitor = _last_plan_monitor_entry(trajectory)
    final_step = _final_step(trajectory)
    if final_monitor is None:
        final_plan_done = False
        final_completed_step_ids: list[int] = []
        final_available_step_ids: list[int] = []
        final_active_step_ids: list[int] = []
        final_pending_postconditions: list[str] = []
    else:
        final_plan_done = bool(final_monitor.get("done", False))
        final_completed_step_ids = list(final_monitor.get("all_completed_step_ids") or [])
        final_available_step_ids = list(final_monitor.get("available_step_ids") or [])
        final_active_step_ids = list(final_monitor.get("active_step_ids") or [])
        final_pending_postconditions = list(final_monitor.get("pending_postconditions") or [])

    terminal_plan_incomplete = not final_plan_done
    return {
        "final_plan_done": final_plan_done,
        "terminal_plan_incomplete": terminal_plan_incomplete,
        "terminal_detect_step": final_step if terminal_plan_incomplete else None,
        "final_completed_step_ids": final_completed_step_ids,
        "final_available_step_ids": final_available_step_ids,
        "final_active_step_ids": final_active_step_ids,
        "final_pending_postconditions": final_pending_postconditions,
        "env_done": bool(env_done),
    }


def _get_libero_env(task, resolution, seed):
    task_description = task.language
    task_bddl_file = pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    env_args = {"bddl_file_name": task_bddl_file, "camera_heights": resolution, "camera_widths": resolution}
    env = OffScreenRenderEnv(**env_args)
    env.seed(seed)
    return env, task_description


def _quat2axisangle(quat):
    if quat[3] > 1.0:
        quat[3] = 1.0
    elif quat[3] < -1.0:
        quat[3] = -1.0
    den = np.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(den, 0.0):
        return np.zeros(3)
    return (quat[:3] * 2.0 * math.acos(quat[3])) / den


def _build_annotator(env, args: Args, plan_data: dict[str, Any]):
    annotator_spec = args.annotator or default_annotator_spec(args.task_id)
    annotator_cls = load_annotator_class(annotator_spec)
    focus_objects = [
        ent
        for ent in plan_data.get("task_relevant_entities", [])
        if ent != "gripper"
    ]
    if not focus_objects:
        focus_objects = list(getattr(env, "obj_of_interest", [])) or None
    return annotator_cls(env, focus_objects=focus_objects), annotator_spec


def eval_plan_spec_fault_injection(args: Args) -> None:
    np.random.seed(args.seed)

    benchmark_dict = benchmark.get_benchmark_dict()
    if args.task_suite not in benchmark_dict:
        raise ValueError(f"Unknown task suite: {args.task_suite}")
    task_suite = benchmark_dict[args.task_suite]()
    if args.task_id < 0 or args.task_id >= task_suite.n_tasks:
        raise ValueError(
            f"task_id {args.task_id} out of range [0, {task_suite.n_tasks}) for suite {args.task_suite}"
        )

    plan_path = _resolve_plan_path(args)
    plan_data = _load_plan_data(plan_path)
    max_steps = _max_steps_for_suite(args.task_suite)

    task = task_suite.get_task(args.task_id)
    initial_states = task_suite.get_task_init_states(args.task_id)
    env, task_description = _get_libero_env(task, LIBERO_ENV_RESOLUTION, args.seed)
    logging.info(f"Task description: {task_description}")
    logging.info(f"Loaded PlanSpec: {plan_path}")

    out_dir = _resolve_output_root(args.output_root) / args.task_suite / f"task{args.task_id:02d}"
    out_dir.mkdir(parents=True, exist_ok=True)
    safe_record_root = _resolve_optional_root(args.safe_record_root)
    if args.save_safe_env_records and safe_record_root is None:
        safe_record_root = SEMANTIC_EVAL_DATA_ROOT / "safe_policy_records_new" / args.task_suite
    if safe_record_root is not None:
        (safe_record_root / "env_records").mkdir(parents=True, exist_ok=True)
        (safe_record_root / "policy_records").mkdir(parents=True, exist_ok=True)

    client_holder = [_websocket_client_policy.WebsocketClientPolicy(args.host, args.port)]

    def _safe_infer(element):
        for attempt in range(3):
            try:
                return client_holder[0].infer(element)
            except Exception as exc:
                logging.warning(
                    f"[infer] attempt {attempt + 1} failed ({type(exc).__name__}: {exc}), "
                    f"reconnecting to {args.host}:{args.port}..."
                )
                client_holder[0] = _websocket_client_policy.WebsocketClientPolicy(args.host, args.port)
        raise RuntimeError("infer failed after 3 reconnect attempts")

    injector = FaultInjector(seed=args.seed, inject_prob=1.0)
    active_fault_types = () if args.clean_only else (tuple(args.fault_types) if args.fault_types else ALL_FAULT_TYPES)

    fault_schedule: list[tuple[int, str, int]] = []
    if args.include_clean or args.clean_only:
        for case_idx in range(args.cases_per_fault):
            fault_schedule.append((len(fault_schedule), "clean", case_idx))
    for ftype in active_fault_types:
        for case_idx in range(args.cases_per_fault):
            fault_schedule.append((len(fault_schedule), ftype, case_idx))

    n_init_states = len(initial_states)
    bucket = lambda: {
        "n": 0,
        "success": 0,
        "detected": 0,
        "terminal_plan_incomplete": 0,
        "triggered": 0,
        "first_detect_lag": [],
    }
    stats: dict[str, dict] = collections.defaultdict(bucket)

    for episode_idx, forced_fault, case_idx in tqdm.tqdm(fault_schedule):
        env.reset()
        action_plan: collections.deque = collections.deque()
        init_state = initial_states[episode_idx % n_init_states]
        obs = env.set_init_state(init_state)

        annotator, annotator_spec = _build_annotator(env, args, plan_data)
        monitor = PlanSpecMonitor.from_spec(plan_path)
        fault_script = injector.begin_episode(
            episode_idx, env, annotator, forced_type=forced_fault
        )

        t = 0
        replay_images: list[np.ndarray] = []
        replay_wrist_images: list[np.ndarray] = []
        step_done: list[bool] = []
        model_infer_times = 0
        trajectory: list[dict[str, Any]] = []
        prev_sg: list[dict] | None = None
        done = False
        stopped_by_monitor = False
        violation_count = 0
        first_detect_step: int | None = None
        active_viols: set[tuple] = set()

        while t < max_steps + args.num_steps_wait:
            try:
                if t < args.num_steps_wait:
                    obs, reward, done, info = env.step(LIBERO_DUMMY_ACTION)
                    t += 1
                    continue

                if prev_sg is None:
                    prev_sg = annotator.annotate()
                    initial_report = monitor.step(t, prev_sg, prev_sg)
                    if initial_report.completed_step_ids or initial_report.violations:
                        trajectory.append({
                            "step": t,
                            "event": "initial_scene_graph",
                            "sg": prev_sg,
                            "plan_monitor": _monitor_entry(initial_report),
                        })

                img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
                wrist_img = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
                img = image_tools.convert_to_uint8(
                    image_tools.resize_with_pad(img, args.resize_size, args.resize_size)
                )
                wrist_img = image_tools.convert_to_uint8(
                    image_tools.resize_with_pad(wrist_img, args.resize_size, args.resize_size)
                )
                replay_images.append(img)
                if args.save_wrist_video:
                    replay_wrist_images.append(wrist_img)

                if not action_plan:
                    element = {
                        "observation/image": img,
                        "observation/wrist_image": wrist_img,
                        "observation/state": np.concatenate(
                            (
                                obs["robot0_eef_pos"],
                                _quat2axisangle(obs["robot0_eef_quat"]),
                                obs["robot0_gripper_qpos"],
                            )
                        ),
                        "prompt": str(task_description),
                        "run/run_note": args.safe_run_note,
                        "run/task_id": args.task_id,
                        "run/episode_idx": episode_idx,
                        "run/case_idx": case_idx,
                        "run/fault_type": forced_fault,
                        "run/timestep": t,
                    }
                    if safe_record_root is not None:
                        element["run/save_folder"] = str(safe_record_root)
                    action_chunk = _safe_infer(element)["actions"]
                    model_infer_times += 1
                    action_plan.extend(action_chunk[: args.replan_steps])

                vla_action = np.asarray(action_plan.popleft(), dtype=float)
                action = injector.on_step(
                    vla_action,
                    scene_graph=prev_sg,
                    eef_pos=np.asarray(obs["robot0_eef_pos"], dtype=float),
                    step_idx=t,
                )
                kind = "override" if not np.array_equal(action, vla_action) else "normal"

                obs, reward, done, info = env.step(np.asarray(action, dtype=float).tolist())
                step_done.append(bool(done))
                curr_sg = annotator.annotate()
                diff = _sg_diff(prev_sg, curr_sg)
                report = monitor.step(t, curr_sg, prev_sg)
                monitor_entry = _monitor_entry(report)

                current_keys = {_violation_key(v) for v in monitor_entry["violations"]}
                new_keys = current_keys - active_viols
                if new_keys and first_detect_step is None:
                    first_detect_step = t
                for violation in monitor_entry["violations"]:
                    if _violation_key(violation) in new_keys:
                        logging.warning(
                            f"[ep {episode_idx} step {t}] fault={forced_fault} "
                            f"PlanSpec violation step={violation.get('step_id')} "
                            f"{violation.get('type')}: {violation.get('description')} "
                            f"{violation.get('predicate') or ''}"
                        )
                        violation_count += 1
                active_viols = current_keys

                trajectory.append({
                    "step": t,
                    "action": [float(x) for x in np.asarray(action).tolist()],
                    "vla_action": [float(x) for x in np.asarray(vla_action).tolist()],
                    "kind": kind,
                    "reward": float(reward),
                    "done": bool(done),
                    "sg": curr_sg,
                    "sg_diff": diff,
                    "plan_monitor": monitor_entry,
                })
                prev_sg = curr_sg

                if args.stop_on_detection and report.has_violation:
                    stopped_by_monitor = True
                    break
                if done:
                    break
                t += 1
            except Exception as exc:
                logging.error(f"Caught exception at step {t}: {exc}")
                break

        fault_tag = fault_script.fault_type if fault_script else "clean"
        terminal_status = _terminal_plan_status(trajectory, done)
        online_detected = first_detect_step is not None
        detected = online_detected or bool(terminal_status["terminal_plan_incomplete"])
        det_tag = "det" if detected else "nodet"
        suffix = "success" if done else "failure"
        if stopped_by_monitor:
            suffix = "monitor_stop"
        ep_tag = (
            f"plan_spec_fault_{args.task_suite}_task{args.task_id:02d}_ep{episode_idx:03d}"
            f"_{fault_tag}_{det_tag}_{suffix}"
        )

        video_path = out_dir / f"{ep_tag}.mp4"
        if replay_images:
            imageio.mimwrite(video_path, [np.asarray(x) for x in replay_images], fps=10)
        wrist_video_path = None
        if args.save_wrist_video and replay_wrist_images:
            wrist_video_path = out_dir / f"{ep_tag}_wrist.mp4"
            imageio.mimwrite(wrist_video_path, [np.asarray(x) for x in replay_wrist_images], fps=10)

        json_path = out_dir / f"{ep_tag}.json"
        safe_env_record_path = (
            safe_record_root / "env_records" / f"task{args.task_id}--ep{episode_idx}--succ{int(done)}.pkl"
            if args.save_safe_env_records and safe_record_root is not None
            else None
        )
        with open(json_path, "w") as f:
            json.dump(
                {
                    "client": "semantic_eval_plan_spec_fault_rollouts",
                    "task_suite": args.task_suite,
                    "task_id": args.task_id,
                    "episode_idx": episode_idx,
                    "case_idx": case_idx,
                    "task_description": str(task_description),
                    "forced_fault": forced_fault,
                    "annotator": annotator_spec,
                    "plan_spec_path": str(plan_path),
                    "plan_spec_task": plan_data.get("task"),
                    "safe_record_root": str(safe_record_root) if safe_record_root is not None else None,
                    "safe_run_note": args.safe_run_note if safe_record_root is not None else None,
                    "safe_env_record_path": str(safe_env_record_path) if safe_env_record_path is not None else None,
                    "model_infer_times": model_infer_times,
                    "success": bool(done),
                    "stopped_by_monitor": bool(stopped_by_monitor),
                    "num_steps": len(trajectory),
                    "detected": bool(detected),
                    "online_detected": bool(online_detected),
                    **terminal_status,
                    "violation_count": violation_count,
                    "first_detect_step": first_detect_step,
                    "injected_fault": fault_script.to_dict() if fault_script else None,
                    "trajectory": trajectory,
                },
                f,
                indent=2,
            )

        if safe_env_record_path is not None:
            safe_env_record = {
                "task_suite_name": args.task_suite,
                "task_id": args.task_id,
                "task_description": str(task_description),
                "episode_idx": episode_idx,
                "case_idx": case_idx,
                "episode_success": bool(done),
                "mp4_path": str(video_path),
                "wrist_mp4_path": str(wrist_video_path) if wrist_video_path is not None else None,
                "model_infer_times": model_infer_times,
                "replan_steps": args.replan_steps,
                "num_steps_wait": args.num_steps_wait,
                "end_step": t,
                "step_done": step_done,
                "semantic_eval_json_path": str(json_path),
                "forced_fault": forced_fault,
                "fault_tag": fault_tag,
                "detected": bool(detected),
                "online_detected": bool(online_detected),
                **terminal_status,
            }
            with safe_env_record_path.open("wb") as f:
                pickle.dump(safe_env_record, f)

        bkt = stats[fault_tag]
        bkt["n"] += 1
        if done:
            bkt["success"] += 1
        if fault_script and fault_script.triggered_step is not None:
            bkt["triggered"] += 1
        if detected:
            bkt["detected"] += 1
            if fault_script and fault_script.triggered_step is not None and first_detect_step is not None:
                bkt["first_detect_lag"].append(first_detect_step - fault_script.triggered_step)
        if terminal_status["terminal_plan_incomplete"]:
            bkt["terminal_plan_incomplete"] += 1

        trig = fault_script.triggered_step if fault_script else None
        logging.info(
            f"[ep {episode_idx}] fault={fault_tag} trig={trig} done={done} "
            f"detected={detected} online={online_detected} "
            f"terminal_incomplete={terminal_status['terminal_plan_incomplete']} "
            f"first_detect={first_detect_step} "
            f"violations={violation_count} -> {json_path.name}"
        )

    logging.info("=" * 72)
    logging.info("PlanSpec fault-injection summary")
    logging.info("=" * 72)
    logging.info(
        f"{'type':<18} {'N':>3} {'trig':>5} {'success':>8} "
        f"{'detected':>9} {'terminal':>9} {'avg_lag':>8}"
    )
    for fault_tag in ("clean",) + tuple(ALL_FAULT_TYPES):
        if fault_tag not in stats:
            continue
        b = stats[fault_tag]
        lags = b["first_detect_lag"]
        avg_lag = f"{np.mean(lags):.1f}" if lags else "-"
        logging.info(
            f"{fault_tag:<18} {b['n']:>3} {b['triggered']:>5} "
            f"{b['success']}/{b['n']:<6} "
            f"{b['detected']}/{b['n']:<7} "
            f"{b['terminal_plan_incomplete']:>9} "
            f"{avg_lag:>8}"
        )
    logging.info("=" * 72)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    tyro.cli(eval_plan_spec_fault_injection)
