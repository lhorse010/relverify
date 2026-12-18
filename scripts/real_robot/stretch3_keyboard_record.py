#!/usr/bin/env python3
"""Gamepad teleoperation and camera recording for Stretch 3.

This script is meant to run on the Stretch robot. It uses Stretch Body for
teleoperation and records camera streams into episode folders with a JSONL
manifest that can be consumed by the evaluation pipeline.

Key bindings:
    r           start recording one episode
    t           stop current episode, append it to manifest.jsonl, and quit
    e           choose one episode id to replace on the next recording
    f           finalize manifest and quit
    q           quit

By default, robot motion is controlled by stretch_body.gamepad_teleop. Use
--control-mode keyboard if you want keyboard teleoperation mode.

Example:
    python scripts/real_robot/stretch3_keyboard_record.py \
      --output-root ~/data/user/stretch3_keyboard_record \
      --task-id r2_red_on_yellow \
      --task-description "put the red block on the yellow block" \
      --episode-type clean_success \
      ep000
"""

from __future__ import annotations

import argparse
import curses
import json
import os
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


D405_COLOR_SIZE = [640, 480]
D405_DEPTH_SIZE = [640, 480]
D405_FPS = 15

D435I_COLOR_SIZE = [640, 480]
D435I_DEPTH_SIZE = [640, 480]
D435I_FPS = 30

UVC_COLOR_SIZE = [1280, 720]
UVC_FPS = 30
UVC_VIDEO_INDEX = "/dev/hello-nav-head-camera"
UVC_VIDEO_FORMAT = "MJPG"
MERGED_TILE_HEIGHT = 480
FFMPEG_TRANSCODE_TIMEOUT_SEC = 600

DEFAULT_R1_TYPE_ORDER = [
    "clean_success",
    "wrong_grasp_object",
    "banana_drop",
    "order_violation",
    "apple_drop",
]

DEFAULT_R2_TYPE_ORDER = [
    "clean_success",
    "wrong_grasp_object",
    "wrong_on_put",
    "reversed_stack",
    "block_drop",
]


@dataclass
class FrameBundle:
    color: np.ndarray | None
    depth: np.ndarray | None
    timestamp: float


def now_id() -> str:
    return time.strftime("%Y%m%d_%H%M%S")


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def remove_manifest_episode_rows(path: Path, *, task_id: str, episode_index: int) -> int:
    if not path.exists():
        return 0
    kept_lines: list[str] = []
    removed = 0
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if not stripped:
                continue
            try:
                row = json.loads(stripped)
            except json.JSONDecodeError:
                kept_lines.append(line.rstrip("\n"))
                continue
            if row.get("task_id") == task_id and row.get("episode_index") == episode_index:
                removed += 1
                continue
            kept_lines.append(line.rstrip("\n"))
    tmp_path = path.with_name(path.name + ".tmp")
    path.parent.mkdir(parents=True, exist_ok=True)
    with tmp_path.open("w", encoding="utf-8") as f:
        for line in kept_lines:
            f.write(line + "\n")
    tmp_path.replace(path)
    return removed


def safe_label(text: str | None) -> str:
    if not text:
        return "episode"
    allowed = []
    for ch in text.lower():
        if ch.isalnum() or ch in ("-", "_"):
            allowed.append(ch)
        elif ch in (" ", "/", ":"):
            allowed.append("_")
    value = "".join(allowed).strip("_")
    return value or "episode"


def canonical_episode_type(text: str | None) -> str:
    return safe_label(text).replace("-", "_")


def parse_episode_id(value: str) -> int:
    text = value.strip().lower()
    if text.isdigit():
        return int(text)
    pos = text.find("ep")
    if pos >= 0:
        pos += 2
        digits = []
        while pos < len(text) and text[pos].isdigit():
            digits.append(text[pos])
            pos += 1
        if digits:
            return int("".join(digits))
    raise argparse.ArgumentTypeError(
        "--episode-id should be an integer like 13, or an id containing ep013"
    )


def task_family(task_id: str) -> str:
    low = task_id.lower()
    if low.startswith("r2") or "stack" in low or "block" in low:
        return "r2"
    if low.startswith("r1") or "plate" in low:
        return "r1"
    return "default"


def default_type_order(task_id: str) -> list[str]:
    family = task_family(task_id)
    if family == "r2":
        return list(DEFAULT_R2_TYPE_ORDER)
    return list(DEFAULT_R1_TYPE_ORDER)


def parse_type_order(task_id: str, value: str | None) -> list[str]:
    if value:
        return [canonical_episode_type(v) for v in value.split(",") if v.strip()]
    return default_type_order(task_id)


def count_existing_type_rows(
    manifest_path: Path,
    *,
    task_id: str,
    episode_type: str,
) -> int:
    if not manifest_path.exists():
        return 0
    count = 0
    canonical = canonical_episode_type(episode_type)
    with manifest_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("task_id") != task_id:
                continue
            if canonical_episode_type(row.get("episode_type")) == canonical:
                count += 1
    return count


def infer_expected_verdict(episode_type: str, episode_type_index: int) -> str:
    if infer_groundtruth_success(episode_type, episode_type_index):
        return "conformant"
    if (
        "missing" in episode_type
        or "drop" in episode_type
        or "premature_release" in episode_type
    ):
        return "incomplete"
    return "nonconformant_or_incomplete"


def infer_groundtruth_success(episode_type: str, episode_type_index: int) -> bool:
    return episode_type_index == 0 or episode_type.startswith("clean_")


class CameraStreamManager:
    """Owns camera threads and exposes latest frames for recording."""

    def __init__(
        self,
        cameras: list[str],
        *,
        usb_cam: str | None = None,
        usb_cam_name: str | None = None,
        rotate_for_display: bool = True,
    ):
        self.cameras = cameras
        self.usb_cam = usb_cam
        self.usb_cam_name = usb_cam_name
        self.rotate_for_display = rotate_for_display
        self.latest: dict[str, FrameBundle] = {}
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.threads: list[threading.Thread] = []
        self.errors: list[str] = []

    def start(self) -> None:
        if not self.cameras:
            return
        for cam in self.cameras:
            if cam == "d405":
                self._start_thread("d405", self._run_realsense, ("d405",),
                                   D405_COLOR_SIZE, D405_DEPTH_SIZE, D405_FPS)
            elif cam == "d435i":
                self._start_thread("d435i", self._run_realsense, ("d435i",),
                                   D435I_COLOR_SIZE, D435I_DEPTH_SIZE, D435I_FPS)
            elif cam == "navigation":
                self._start_thread("navigation", self._run_uvc, None)
            elif cam == "usb":
                self._start_thread("usb", self._run_uvc, self.usb_cam or self.usb_cam_name)
            else:
                raise ValueError(f"unknown camera: {cam}")

    def stop(self) -> None:
        self.stop_event.set()
        for thread in self.threads:
            thread.join(timeout=2.0)

    def snapshot(self) -> dict[str, FrameBundle]:
        with self.lock:
            out: dict[str, FrameBundle] = {}
            for name, bundle in self.latest.items():
                color = None if bundle.color is None else bundle.color.copy()
                depth = None if bundle.depth is None else bundle.depth.copy()
                out[name] = FrameBundle(color=color, depth=depth, timestamp=bundle.timestamp)
            return out

    def _start_thread(self, name: str, target, *args) -> None:
        thread = threading.Thread(target=target, args=(name, *args), daemon=True)
        thread.start()
        self.threads.append(thread)

    def _set_latest(self, name: str, color: np.ndarray | None, depth: np.ndarray | None) -> None:
        color = self._orient_color(name, color)
        with self.lock:
            self.latest[name] = FrameBundle(color=color, depth=depth, timestamp=time.time())

    def _orient_color(self, name: str, color: np.ndarray | None) -> np.ndarray | None:
        if color is None or not self.rotate_for_display:
            return color
        import cv2
        if name == "d435i":
            return cv2.rotate(color, cv2.ROTATE_90_CLOCKWISE)
        if name == "navigation":
            return cv2.rotate(color, cv2.ROTATE_90_COUNTERCLOCKWISE)
        return color

    def _run_realsense(
        self,
        stream_name: str,
        camera_name_patterns: tuple[str, ...],
        color_size: list[int],
        depth_size: list[int],
        fps: int,
    ) -> None:
        try:
            import pyrealsense2 as rs
            import stretch_body.hello_utils as hu

            ctx = rs.context()
            serial = None
            device_names: list[str] = []
            for device in ctx.devices:
                name = device.get_info(rs.camera_info.name)
                device_names.append(name)
                normalized_name = name.lower()
                if any(pattern.lower() in normalized_name for pattern in camera_name_patterns):
                    serial = device.get_info(rs.camera_info.serial_number)
                    break
            if serial is None:
                patterns = ",".join(camera_name_patterns)
                available = ", ".join(device_names) if device_names else "none"
                self.errors.append(
                    f"{stream_name}: unable to find RealSense matching [{patterns}]; "
                    f"available: {available}"
                )
                return
            pipeline = hu.setup_realsense_camera(
                serial_number=serial,
                color_size=color_size,
                depth_size=depth_size,
                fps=fps,
            )
            try:
                while not self.stop_event.is_set():
                    frames = pipeline.wait_for_frames()
                    color_frame = frames.get_color_frame()
                    depth_frame = frames.get_depth_frame()
                    color = np.asanyarray(color_frame.get_data()) if color_frame else None
                    depth = np.asanyarray(depth_frame.get_data()) if depth_frame else None
                    self._set_latest(stream_name, color, depth)
            finally:
                pipeline.stop()
        except Exception as exc:  # pragma: no cover - only runs on robot
            self.errors.append(f"{stream_name}: {type(exc).__name__}: {exc}")

    def _run_uvc(self, stream_name: str, video_source: str | None) -> None:
        try:
            import stretch_body.hello_utils as hu

            if stream_name == "navigation":
                if not os.path.exists(UVC_VIDEO_INDEX):
                    self.errors.append(f"navigation: missing {UVC_VIDEO_INDEX}")
                    return
                camera = hu.setup_uvc_camera(
                    UVC_VIDEO_INDEX,
                    UVC_COLOR_SIZE,
                    UVC_FPS,
                    UVC_VIDEO_FORMAT,
                )
            else:
                source = video_source
                if source and not str(source).startswith("/dev/"):
                    source = hu.get_video_device_port(source)
                if source is None or not os.path.exists(source):
                    self.errors.append(f"usb: missing camera source {source}")
                    return
                camera = hu.setup_uvc_camera(source)
            try:
                while not self.stop_event.is_set():
                    ok, image = camera.read()
                    if ok:
                        self._set_latest(stream_name, image, None)
                    else:
                        time.sleep(0.01)
            finally:
                camera.release()
        except Exception as exc:  # pragma: no cover - only runs on robot
            self.errors.append(f"{stream_name}: {type(exc).__name__}: {exc}")


class EpisodeRecorder:
    def __init__(
        self,
        output_root: Path,
        manifest_path: Path,
        *,
        task_id: str,
        task_description: str,
        episode_type: str,
        expected_verdict: str,
        episode_type_order: list[str],
        episode_type_index: int,
        existing_type_count: int,
        episodes_per_type: int,
        allow_type_overflow: bool,
        forced_episode_index: int | None,
        operator: str | None,
        record_fps: float,
        save_depth: bool,
        h264_transcode: bool,
    ):
        self.output_root = output_root
        self.manifest_path = manifest_path
        self.task_id = task_id
        self.task_description = task_description
        self.episode_type = canonical_episode_type(episode_type)
        self.expected_verdict = expected_verdict
        self.episode_type_order = episode_type_order
        self.episode_type_index = episode_type_index
        self.existing_type_count = existing_type_count
        self.episodes_per_type = episodes_per_type
        self.allow_type_overflow = allow_type_overflow
        self.default_forced_episode_index = forced_episode_index
        self.forced_episode_index = forced_episode_index
        self.forced_episode_index_one_shot = False
        self.groundtruth_success = infer_groundtruth_success(self.episode_type, episode_type_index)
        self.operator = operator
        self.record_fps = record_fps
        self.save_depth = save_depth
        self.h264_transcode = h264_transcode
        self.active = False
        self.episode_id: str | None = None
        self.episode_dir: Path | None = None
        self.started_at: float | None = None
        self.next_sample_time = 0.0
        self.frame_counts: dict[str, int] = {}
        self.video_paths: dict[str, str] = {}
        self.depth_dirs: dict[str, str] = {}
        self.writers: dict[str, Any] = {}
        self.frames_jsonl: Path | None = None
        self.keyboard_jsonl: Path | None = None
        self.recorded_count = 0
        self.current_episode_index: int | None = None
        self.current_type_count: int | None = None

    def set_one_shot_episode_index(self, episode_index: int) -> None:
        self.forced_episode_index = episode_index
        self.forced_episode_index_one_shot = True

    def clear_one_shot_episode_index(self) -> None:
        self.forced_episode_index = self.default_forced_episode_index
        self.forced_episode_index_one_shot = False

    def start(self) -> str:
        if self.active:
            return self.episode_id or ""
        self.started_at = time.time()
        if self.forced_episode_index is None:
            self.current_type_count = self.existing_type_count + self.recorded_count
            self.current_episode_index = (
                self.episode_type_index * self.episodes_per_type
                + self.current_type_count
            )
        else:
            self.current_episode_index = self.forced_episode_index
            type_base = self.episode_type_index * self.episodes_per_type
            self.current_type_count = self.current_episode_index - type_base
            if (
                not self.allow_type_overflow
                and not (0 <= self.current_type_count < self.episodes_per_type)
            ):
                start_ep = type_base
                end_ep = type_base + self.episodes_per_type - 1
                raise RuntimeError(
                    f"episode id ep{self.current_episode_index:03d} does not belong to "
                    f"episode type {self.episode_type!r}; expected ep{start_ep:03d}-ep{end_ep:03d}"
                )
        if (
            self.forced_episode_index is None
            and not self.allow_type_overflow
            and self.current_type_count >= self.episodes_per_type
        ):
            raise RuntimeError(
                f"episode type {self.episode_type!r} already has "
                f"{self.current_type_count}/{self.episodes_per_type} rows in manifest"
            )
        prefix = "_".join([
            safe_label(self.task_id),
            f"ep{self.current_episode_index:03d}",
            safe_label(self.episode_type),
        ])
        self.episode_id = prefix
        self.episode_dir = self.output_root / safe_label(self.task_id) / prefix
        (self.episode_dir / "videos").mkdir(parents=True, exist_ok=True)
        (self.episode_dir / "metadata").mkdir(parents=True, exist_ok=True)
        if self.save_depth:
            (self.episode_dir / "depth").mkdir(parents=True, exist_ok=True)
        self.frames_jsonl = self.episode_dir / "metadata" / "frames.jsonl"
        self.keyboard_jsonl = self.episode_dir / "metadata" / "keyboard_events.jsonl"
        if self.forced_episode_index is not None:
            self._clear_existing_episode_outputs()
        self.frame_counts = {}
        self.video_paths = {}
        self.depth_dirs = {}
        self.writers = {}
        self.next_sample_time = 0.0
        self.active = True
        self.log_keyboard_event("record_start", {"episode_id": self.episode_id})
        return self.episode_id

    def stop(self) -> dict[str, Any] | None:
        if not self.active:
            return None
        assert self.episode_dir is not None
        assert self.started_at is not None
        self.log_keyboard_event("record_stop", {"episode_id": self.episode_id})
        for writer in self.writers.values():
            writer.release()
        self.writers = {}
        merged_video_path = self._write_merged_video()
        video_postprocess = self._transcode_videos_for_vscode()
        ended_at = time.time()
        duration = ended_at - self.started_at
        forced_episode_index = self.forced_episode_index
        row = {
            "episode_id": self.episode_id,
            "episode_index": self.current_episode_index,
            "task_id": self.task_id,
            "task_description": self.task_description,
            "episode_type": self.episode_type,
            "forced_fault": self.episode_type,
            "fault_subtype": self.episode_type,
            "episode_type_index": self.episode_type_index,
            "episode_type_count": self.current_type_count,
            "episode_type_order": self.episode_type_order,
            "episodes_per_type": self.episodes_per_type,
            "forced_episode_index": forced_episode_index,
            "expected_verdict": self.expected_verdict,
            "groundtruth_success": self.groundtruth_success,
            "groundtruth_label": "success" if self.groundtruth_success else "failure",
            "source": "stretch3_keyboard_record",
            "robot": "stretch3",
            "operator": self.operator,
            "episode_dir": str(self.episode_dir),
            "video_paths": self.video_paths,
            "video_path": self._primary_video_path(),
            "merged_video_path": merged_video_path,
            "video_postprocess": video_postprocess,
            "depth_dirs": self.depth_dirs,
            "frames_jsonl": str(self.frames_jsonl),
            "keyboard_events_jsonl": str(self.keyboard_jsonl),
            "frame_counts": dict(self.frame_counts),
            "start_time_unix": self.started_at,
            "end_time_unix": ended_at,
            "duration_sec": duration,
            "final_success": self.groundtruth_success,
            "trace_valid": self.groundtruth_success,
            "success": self.groundtruth_success,
        }
        metadata_path = self.episode_dir / "metadata" / "metadata.json"
        metadata_path.write_text(json.dumps(row, indent=2, ensure_ascii=False), encoding="utf-8")
        row["metadata_path"] = str(metadata_path)
        if forced_episode_index is not None and self.current_episode_index is not None:
            remove_manifest_episode_rows(
                self.manifest_path,
                task_id=self.task_id,
                episode_index=self.current_episode_index,
            )
        append_jsonl(self.manifest_path, row)
        self.recorded_count += 1
        self.active = False
        self.episode_id = None
        self.episode_dir = None
        self.started_at = None
        self.current_episode_index = None
        self.current_type_count = None
        if self.forced_episode_index_one_shot:
            self.clear_one_shot_episode_index()
        return row

    def _clear_existing_episode_outputs(self) -> None:
        if self.episode_dir is None:
            return
        for relative in (
            "videos/head_color.mp4",
            "videos/wrist_color.mp4",
            "videos/merged_color.mp4",
            "videos/original_head_color.mp4",
            "videos/usb_color.mp4",
            "metadata/frames.jsonl",
            "metadata/keyboard_events.jsonl",
            "metadata/metadata.json",
        ):
            path = self.episode_dir / relative
            if path.exists():
                path.unlink()

    def sample(self, frames: dict[str, FrameBundle]) -> None:
        if not self.active:
            return
        now = time.time()
        if now < self.next_sample_time:
            return
        self.next_sample_time = now + 1.0 / max(self.record_fps, 1e-6)
        for name, bundle in frames.items():
            if bundle.color is None:
                continue
            self._write_color_frame(name, bundle.color, bundle.timestamp)
            if self.save_depth and bundle.depth is not None:
                self._write_depth_frame(name, bundle.depth, bundle.timestamp)

    def log_keyboard_event(self, event: str, payload: dict[str, Any] | None = None) -> None:
        if not self.active or self.keyboard_jsonl is None:
            return
        append_jsonl(self.keyboard_jsonl, {
            "time_unix": time.time(),
            "event": event,
            "payload": payload or {},
        })

    def _write_color_frame(self, camera: str, frame: np.ndarray, frame_time: float) -> None:
        import cv2

        assert self.episode_dir is not None
        storage_camera = self._storage_camera_name(camera)
        frame = self._prepare_color_frame_for_storage(camera, frame)
        if storage_camera not in self.writers:
            h, w = frame.shape[:2]
            video_path = self.episode_dir / "videos" / f"{storage_camera}_color.mp4"
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(video_path), fourcc, self.record_fps, (w, h))
            if not writer.isOpened():
                raise RuntimeError(f"failed to open video writer: {video_path}")
            self.writers[storage_camera] = writer
            self.video_paths[storage_camera] = str(video_path)
            self.frame_counts[storage_camera] = 0
        frame_idx = self.frame_counts[storage_camera]
        self.writers[storage_camera].write(frame)
        self.frame_counts[storage_camera] += 1
        if self.frames_jsonl is not None:
            append_jsonl(self.frames_jsonl, {
                "camera": storage_camera,
                "source_camera": camera,
                "kind": "color",
                "frame_idx": frame_idx,
                "camera_time_unix": frame_time,
                "record_time_unix": time.time(),
                "video_path": self.video_paths[storage_camera],
                "saved_crop": self._storage_crop_description(camera),
            })

    def _write_depth_frame(self, camera: str, depth: np.ndarray, frame_time: float) -> None:
        assert self.episode_dir is not None
        storage_camera = self._storage_camera_name(camera)
        frame_idx = max(0, self.frame_counts.get(storage_camera, 1) - 1)
        depth_dir = self.episode_dir / "depth" / storage_camera
        depth_dir.mkdir(parents=True, exist_ok=True)
        depth_path = depth_dir / f"{frame_idx:06d}.npy"
        np.save(depth_path, depth)
        self.depth_dirs[storage_camera] = str(depth_dir)
        if self.frames_jsonl is not None:
            append_jsonl(self.frames_jsonl, {
                "camera": storage_camera,
                "source_camera": camera,
                "kind": "depth",
                "frame_idx": frame_idx,
                "camera_time_unix": frame_time,
                "record_time_unix": time.time(),
                "depth_path": str(depth_path),
            })

    def _primary_video_path(self) -> str | None:
        for preferred in ("merged", "head", "wrist", "usb", "original_head"):
            if preferred in self.video_paths:
                return self.video_paths[preferred]
        return next(iter(self.video_paths.values()), None)

    @staticmethod
    def _storage_camera_name(camera: str) -> str:
        if camera == "d405":
            return "wrist"
        if camera == "d435i":
            return "original_head"
        if camera == "navigation":
            return "head"
        return camera

    @staticmethod
    def _prepare_color_frame_for_storage(camera: str, frame: np.ndarray) -> np.ndarray:
        if camera != "navigation":
            return frame
        h = frame.shape[0]
        crop_h = max(1, int(round(h * 0.70)))
        return frame[:crop_h, :]

    @staticmethod
    def _storage_crop_description(camera: str) -> dict[str, Any] | None:
        if camera == "navigation":
            return {
                "mode": "top_fraction",
                "height_fraction": 0.70,
                "reason": "store the navigation workspace view as head_color.mp4",
            }
        return None

    def _write_merged_video(self) -> str | None:
        import cv2

        if self.episode_dir is None:
            return None
        head_path = self.video_paths.get("head")
        wrist_path = self.video_paths.get("wrist")
        if not head_path or not wrist_path:
            return None
        caps = {
            "head": cv2.VideoCapture(head_path),
            "wrist": cv2.VideoCapture(wrist_path),
        }
        try:
            if not all(cap.isOpened() for cap in caps.values()):
                return None
            frame_counts = [
                int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
                for cap in caps.values()
            ]
            total_frames = max(frame_counts) if frame_counts else 0
            if total_frames <= 0:
                return None
            merged_path = self.episode_dir / "videos" / "merged_color.mp4"
            writer = None
            last_frames: dict[str, np.ndarray | None] = {"head": None, "wrist": None}
            written = 0
            for _ in range(total_frames):
                tiles = []
                for name, cap in caps.items():
                    ok, frame = cap.read()
                    if ok:
                        last_frames[name] = frame
                    frame = last_frames[name]
                    if frame is None:
                        frame = np.zeros((MERGED_TILE_HEIGHT, MERGED_TILE_HEIGHT, 3), dtype=np.uint8)
                    tile = self._resize_to_height(frame, MERGED_TILE_HEIGHT)
                    tile = self._draw_tile_label(tile, name)
                    tiles.append(tile)
                merged = np.concatenate(tiles, axis=1)
                if writer is None:
                    h, w = merged.shape[:2]
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    writer = cv2.VideoWriter(str(merged_path), fourcc, self.record_fps, (w, h))
                    if not writer.isOpened():
                        return None
                writer.write(merged)
                written += 1
            if writer is not None:
                writer.release()
            if written <= 0:
                return None
            self.video_paths["merged"] = str(merged_path)
            self.frame_counts["merged"] = written
            return str(merged_path)
        finally:
            for cap in caps.values():
                cap.release()

    def _transcode_videos_for_vscode(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "enabled": self.h264_transcode,
            "ffmpeg": None,
            "converted": [],
            "failed": [],
            "skipped": [],
        }
        if not self.h264_transcode:
            return result
        ffmpeg = shutil.which("ffmpeg")
        result["ffmpeg"] = ffmpeg
        if ffmpeg is None:
            result["skipped"] = list(self.video_paths.keys())
            result["reason"] = "ffmpeg_not_found"
            return result
        for camera, video_path_text in list(self.video_paths.items()):
            video_path = Path(video_path_text)
            if not video_path.exists() or video_path.stat().st_size <= 0:
                result["skipped"].append(camera)
                continue
            tmp_path = video_path.with_name(video_path.stem + "_h264_tmp.mp4")
            if tmp_path.exists():
                tmp_path.unlink()
            cmd = [
                ffmpeg,
                "-y",
                "-loglevel",
                "error",
                "-i",
                str(video_path),
                "-vcodec",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "23",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(tmp_path),
            ]
            try:
                proc = subprocess.run(
                    cmd,
                    check=False,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    timeout=FFMPEG_TRANSCODE_TIMEOUT_SEC,
                )
            except Exception as exc:
                if tmp_path.exists():
                    tmp_path.unlink()
                result["failed"].append({
                    "camera": camera,
                    "error": f"{type(exc).__name__}: {exc}",
                })
                continue
            if proc.returncode == 0 and tmp_path.exists() and tmp_path.stat().st_size > 0:
                tmp_path.replace(video_path)
                result["converted"].append(camera)
            else:
                if tmp_path.exists():
                    tmp_path.unlink()
                result["failed"].append({
                    "camera": camera,
                    "returncode": proc.returncode,
                    "stderr": proc.stderr[-500:],
                })
        return result

    @staticmethod
    def _resize_to_height(frame: np.ndarray, target_height: int) -> np.ndarray:
        import cv2

        h, w = frame.shape[:2]
        if h == target_height:
            return frame
        target_width = max(1, int(round(w * target_height / max(h, 1))))
        return cv2.resize(frame, (target_width, target_height), interpolation=cv2.INTER_AREA)

    @staticmethod
    def _draw_tile_label(frame: np.ndarray, label: str) -> np.ndarray:
        import cv2

        out = frame.copy()
        cv2.putText(out, label, (14, 34), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 5, cv2.LINE_AA)
        cv2.putText(out, label, (14, 34), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
        return out


class GamepadTeleopRunner:
    """Run Stretch's existing GamePadTeleop in a background thread."""

    def __init__(self, *, dry_run: bool, collision_mgmt: bool):
        self.dry_run = dry_run
        self.collision_mgmt = collision_mgmt
        self.teleop = None
        self.thread: threading.Thread | None = None
        self.status = "disabled"

    def startup(self) -> None:
        if self.dry_run:
            self.status = "dry_run"
            return
        from stretch_body.gamepad_teleop import GamePadTeleop

        self.teleop = GamePadTeleop(collision_mgmt=self.collision_mgmt)
        self.teleop.startup()
        self.thread = threading.Thread(target=self.teleop.mainloop, daemon=True)
        self.thread.start()
        self.status = "running"

    def shutdown(self) -> None:
        if self.teleop is None:
            return
        for attr in ("shutdown_flag", "stop_event"):
            obj = getattr(self.teleop, attr, None)
            if hasattr(obj, "set"):
                try:
                    obj.set()
                except Exception:
                    pass
        for method in ("stop", "shutdown"):
            fn = getattr(self.teleop, method, None)
            if callable(fn):
                try:
                    fn()
                except Exception:
                    pass
        robot = getattr(self.teleop, "robot", None)
        if robot is not None and hasattr(robot, "stop"):
            try:
                robot.stop()
            except Exception:
                pass
        self.status = "stopped"


class StretchKeyboardController:
    def __init__(
        self,
        *,
        dry_run: bool,
        collision_mgmt: bool,
        base_linear_speed: float,
        base_angular_speed: float,
        lift_step: float,
        arm_step: float,
        wrist_yaw_step: float,
        gripper_step: float,
        base_key_timeout: float,
    ):
        self.dry_run = dry_run
        self.collision_mgmt = collision_mgmt
        self.base_linear_speed = base_linear_speed
        self.base_angular_speed = base_angular_speed
        self.lift_step = lift_step
        self.arm_step = arm_step
        self.wrist_yaw_step = wrist_yaw_step
        self.gripper_step = gripper_step
        self.base_key_timeout = base_key_timeout
        self.robot = None
        self.base_v = 0.0
        self.base_w = 0.0
        self.base_until = 0.0
        self.last_command = "idle"

    def startup(self) -> None:
        if self.dry_run:
            return
        import stretch_body.hello_utils as hu
        from stretch_body.robot import Robot

        hu.print_stretch_re_use()
        try:
            self.robot = Robot(collision_mgmt=self.collision_mgmt)
        except TypeError:
            self.robot = Robot()
        ok = self.robot.startup()
        if ok is False:
            raise RuntimeError("Stretch robot startup failed")

    def shutdown(self) -> None:
        self.stop_base()
        if self.robot is not None:
            try:
                self.robot.stop()
            except Exception:
                pass

    def tick(self) -> None:
        if time.time() > self.base_until:
            self.base_v = 0.0
            self.base_w = 0.0
        self._command_base(self.base_v, self.base_w)

    def handle_key(self, ch: str) -> str | None:
        if ch == "w":
            self._set_base(self.base_linear_speed, 0.0, "base_forward")
        elif ch == "s":
            self._set_base(-self.base_linear_speed, 0.0, "base_backward")
        elif ch == "a":
            self._set_base(0.0, self.base_angular_speed, "base_turn_left")
        elif ch == "d":
            self._set_base(0.0, -self.base_angular_speed, "base_turn_right")
        elif ch in (" ", "x"):
            self.stop_base()
            self.last_command = "stop"
        elif ch == "i":
            self._move_joint("lift", self.lift_step)
        elif ch == "k":
            self._move_joint("lift", -self.lift_step)
        elif ch == "l":
            self._move_joint("arm", self.arm_step)
        elif ch == "j":
            self._move_joint("arm", -self.arm_step)
        elif ch == "u":
            self._move_end_of_arm("wrist_yaw", self.wrist_yaw_step)
        elif ch == "o":
            self._move_end_of_arm("wrist_yaw", -self.wrist_yaw_step)
        elif ch == "[":
            self._move_end_of_arm("stretch_gripper", -self.gripper_step)
        elif ch == "]":
            self._move_end_of_arm("stretch_gripper", self.gripper_step)
        else:
            return None
        return self.last_command

    def stop_base(self) -> None:
        self.base_v = 0.0
        self.base_w = 0.0
        self.base_until = 0.0
        self._command_base(0.0, 0.0)

    def _set_base(self, v: float, w: float, command: str) -> None:
        self.base_v = v
        self.base_w = w
        self.base_until = time.time() + self.base_key_timeout
        self.last_command = command
        self._command_base(v, w)

    def _command_base(self, v: float, w: float) -> None:
        if self.dry_run:
            return
        if self.robot is None:
            return
        self.robot.base.set_velocity(v, w)
        self.robot.push_command()

    def _move_joint(self, joint_name: str, delta: float) -> None:
        self.last_command = f"{joint_name}_move_by_{delta:+.3f}"
        if self.dry_run or self.robot is None:
            return
        joint = getattr(self.robot, joint_name)
        joint.move_by(delta)
        self.robot.push_command()

    def _move_end_of_arm(self, joint_name: str, delta: float) -> None:
        self.last_command = f"{joint_name}_move_by_{delta:+.3f}"
        if self.dry_run or self.robot is None:
            return
        if not hasattr(self.robot, "end_of_arm"):
            return
        self.robot.end_of_arm.move_by(joint_name, delta)
        self.robot.push_command()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("~/data/user/stretch3_keyboard_record"),
    )
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--task-id", default="real_robot_task")
    parser.add_argument("--task-description", default="")
    parser.add_argument("--episode-type", default="unspecified")
    parser.add_argument(
        "--expected-verdict",
        default="auto",
        help="Use 'auto' to infer from episode type and type index.",
    )
    parser.add_argument(
        "--episode-type-order",
        default=None,
        help=(
            "Comma-separated type order for index assignment. If omitted, "
            "a task-specific default is used."
        ),
    )
    parser.add_argument("--episode-type-index", type=int, default=None)
    parser.add_argument(
        "--episode-id",
        type=parse_episode_id,
        default=None,
        help=(
            "Force one absolute episode id for replacing a bad row, e.g. "
            "13 or ep013. The manifest row with the same task_id and episode_index "
            "is replaced when recording stops."
        ),
    )
    parser.add_argument("--episodes-per-type", type=int, default=10)
    parser.add_argument("--allow-type-overflow", action="store_true")
    parser.add_argument("--operator", default=os.environ.get("USER"))
    parser.add_argument(
        "--cameras",
        nargs="*",
        default=["navigation", "d405"],
        choices=["d405", "d435i", "navigation", "usb"],
    )
    parser.add_argument("--usb-cam-port", default=None)
    parser.add_argument("--usb-cam-name", default=None)
    parser.add_argument("--no-cameras", action="store_true")
    parser.add_argument("--save-depth", action="store_true")
    parser.add_argument("--record-fps", type=float, default=15.0)
    parser.add_argument(
        "--no-h264-transcode",
        dest="h264_transcode",
        action="store_false",
        default=True,
        help=(
            "Disable ffmpeg H.264/yuv420p post-processing. By default, videos "
            "are transcoded when ffmpeg is available so VSCode/browser previews can play them."
        ),
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--control-mode",
        choices=["gamepad", "keyboard", "none"],
        default="gamepad",
        help="Robot control source. Default reuses Stretch's GamePadTeleop.",
    )
    parser.add_argument("--collision-mgmt", dest="collision_mgmt", action="store_true", default=True)
    parser.add_argument("--no-collision-mgmt", dest="collision_mgmt", action="store_false")
    parser.add_argument("--raw-camera-orientation", action="store_true")
    parser.add_argument("--base-linear-speed", type=float, default=0.08)
    parser.add_argument("--base-angular-speed", type=float, default=0.35)
    parser.add_argument("--lift-step", type=float, default=0.01)
    parser.add_argument("--arm-step", type=float, default=0.01)
    parser.add_argument("--wrist-yaw-step", type=float, default=0.08)
    parser.add_argument("--gripper-step", type=float, default=5.0)
    parser.add_argument("--base-key-timeout", type=float, default=0.25)
    parser.add_argument("--loop-hz", type=float, default=20.0)
    parser.add_argument(
        "episode_id_arg",
        nargs="?",
        type=parse_episode_id,
        help="Episode id to record or replace, placed at the end of the command, e.g. ep013 or 13.",
    )
    parser.add_argument(
        "--multi-episode",
        action="store_true",
        help="Legacy mode: keep running after one episode and allow auto numbering.",
    )
    args = parser.parse_args()
    if args.episode_id is not None and args.episode_id_arg is not None:
        if args.episode_id != args.episode_id_arg:
            parser.error("--episode-id and trailing episode id must match if both are provided")
    if args.episode_id is None:
        args.episode_id = args.episode_id_arg
    if args.episode_id is None and not args.multi_episode:
        parser.error("provide a trailing episode id, e.g. ep000; use --multi-episode only for legacy auto-numbering")
    return args


def key_to_char(key: int) -> str | None:
    if key < 0:
        return None
    if key in (10, 13):
        return "\n"
    try:
        return chr(key)
    except ValueError:
        return None


def safe_addstr(stdscr, row: int, col: int, text: str) -> None:
    h, w = stdscr.getmaxyx()
    if row < 0 or row >= h or col < 0 or col >= w:
        return
    max_width = max(0, w - col - 1)
    if max_width <= 0:
        return
    try:
        stdscr.addstr(row, col, str(text)[:max_width])
    except curses.error:
        pass


def prompt_text(
    stdscr,
    prompt: str,
    *,
    max_len: int = 64,
    restore_timeout_ms: int = 50,
) -> str:
    h, w = stdscr.getmaxyx()
    row = max(0, h - 2)
    stdscr.move(row, 0)
    stdscr.clrtoeol()
    safe_addstr(stdscr, row, 0, prompt)
    stdscr.refresh()
    curses.echo()
    stdscr.nodelay(False)
    try:
        input_col = min(len(prompt), max(0, w - 2))
        input_len = min(max_len, max(0, w - input_col - 1))
        if input_len <= 0:
            return ""
        value = stdscr.getstr(row, input_col, input_len)
    finally:
        curses.noecho()
        stdscr.timeout(restore_timeout_ms)
    return value.decode("utf-8", errors="ignore").strip()


def draw_status(stdscr, args, control_status: str, cameras, recorder, message: str) -> None:
    stdscr.erase()
    active = "ON" if recorder.active else "off"
    if recorder.forced_episode_index is None:
        next_type_count = recorder.existing_type_count + recorder.recorded_count
        next_episode_index = (
            recorder.episode_type_index * recorder.episodes_per_type
            + next_type_count
        )
    else:
        next_episode_index = recorder.forced_episode_index
        next_type_count = next_episode_index - recorder.episode_type_index * recorder.episodes_per_type
    safe_addstr(stdscr, 0, 0, "Stretch3 gamepad teleop + camera recorder")
    safe_addstr(stdscr, 2, 0, f"recording: {active}")
    safe_addstr(stdscr, 3, 0, f"episode_type: {args.episode_type}    expected: {args.expected_verdict}")
    safe_addstr(stdscr, 4, 0, f"manifest: {recorder.manifest_path}")
    safe_addstr(stdscr, 5, 0, f"control: {args.control_mode} ({control_status})")
    safe_addstr(
        stdscr,
        6,
        0,
        (
            f"type_index: {recorder.episode_type_index}  "
            f"next_type_count: {next_type_count}/"
            f"{recorder.episodes_per_type}  "
            f"next_episode_index: {next_episode_index}"
        ),
    )
    safe_addstr(stdscr, 7, 0, f"groundtruth_success: {recorder.groundtruth_success}")
    forced_ep = "auto" if recorder.forced_episode_index is None else f"ep{recorder.forced_episode_index:03d}"
    force_mode = "auto"
    if recorder.forced_episode_index_one_shot:
        force_mode = "one-shot"
    elif recorder.forced_episode_index is not None:
        force_mode = "cli"
    safe_addstr(stdscr, 8, 0, f"episodes written this run: {recorder.recorded_count}  next_episode_id: {forced_ep} ({force_mode})")
    safe_addstr(stdscr, 9, 0, f"message: {message[:100]}")
    stop_text = "t stop+quit" if not args.multi_episode else "t stop"
    safe_addstr(stdscr, 11, 0, f"record keys: r start, {stop_text}, e replace one ep, f finalize+quit, q quit")
    if args.control_mode == "keyboard":
        safe_addstr(stdscr, 12, 0, "teleop keys: w/s/a/d base, i/k lift, l/j arm, u/o wrist, [/]")
    else:
        safe_addstr(stdscr, 12, 0, "teleop: use the gamepad; keyboard only manages recording")
    safe_addstr(stdscr, 14, 0, f"cameras: {', '.join(cameras.latest.keys()) or 'none yet'}")
    if cameras.errors:
        safe_addstr(stdscr, 15, 0, "camera errors:")
        for i, err in enumerate(cameras.errors[-4:]):
            safe_addstr(stdscr, 16 + i, 2, err[:120])
    stdscr.refresh()


def run_curses(stdscr, args: argparse.Namespace) -> None:
    curses.curs_set(0)
    stdscr.nodelay(True)
    stdscr.timeout(max(1, int(1000.0 / args.loop_hz)))

    manifest = args.manifest or (args.output_root / "metadata" / "manifest.jsonl")
    episode_type_order = parse_type_order(args.task_id, args.episode_type_order)
    canonical_type = canonical_episode_type(args.episode_type)
    if args.episode_type_index is None:
        if canonical_type not in episode_type_order:
            raise ValueError(
                f"episode type {canonical_type!r} not in order {episode_type_order}. "
                "Pass --episode-type-order or --episode-type-index."
            )
        episode_type_index = episode_type_order.index(canonical_type)
    else:
        episode_type_index = args.episode_type_index
        if episode_type_index < 0:
            raise ValueError("--episode-type-index must be non-negative")
    existing_type_count = count_existing_type_rows(
        manifest,
        task_id=args.task_id,
        episode_type=canonical_type,
    )
    if args.expected_verdict == "auto":
        args.expected_verdict = infer_expected_verdict(canonical_type, episode_type_index)

    cameras = [] if args.no_cameras else args.cameras
    camera_manager = CameraStreamManager(
        cameras,
        usb_cam=args.usb_cam_port,
        usb_cam_name=args.usb_cam_name,
        rotate_for_display=not args.raw_camera_orientation,
    )
    recorder = EpisodeRecorder(
        args.output_root,
        manifest,
        task_id=args.task_id,
        task_description=args.task_description,
        episode_type=canonical_type,
        expected_verdict=args.expected_verdict,
        episode_type_order=episode_type_order,
        episode_type_index=episode_type_index,
        existing_type_count=existing_type_count,
        episodes_per_type=args.episodes_per_type,
        allow_type_overflow=args.allow_type_overflow,
        forced_episode_index=args.episode_id,
        operator=args.operator,
        record_fps=args.record_fps,
        save_depth=args.save_depth,
        h264_transcode=args.h264_transcode,
    )
    keyboard_controller = StretchKeyboardController(
        dry_run=args.dry_run,
        collision_mgmt=args.collision_mgmt,
        base_linear_speed=args.base_linear_speed,
        base_angular_speed=args.base_angular_speed,
        lift_step=args.lift_step,
        arm_step=args.arm_step,
        wrist_yaw_step=args.wrist_yaw_step,
        gripper_step=args.gripper_step,
        base_key_timeout=args.base_key_timeout,
    )
    gamepad_runner = GamepadTeleopRunner(
        dry_run=args.dry_run,
        collision_mgmt=args.collision_mgmt,
    )

    message = "starting"
    try:
        if args.control_mode == "keyboard":
            keyboard_controller.startup()
        elif args.control_mode == "gamepad":
            gamepad_runner.startup()
        camera_manager.start()
        message = "ready"
        while True:
            key = stdscr.getch()
            ch = key_to_char(key)
            if ch == "q":
                message = "quitting"
                break
            if ch == "f":
                if recorder.active:
                    recorder.stop()
                message = f"finalized {recorder.recorded_count} episode(s)"
                break
            if ch == "r":
                try:
                    episode_id = recorder.start()
                    message = f"recording started: {episode_id}"
                except RuntimeError as exc:
                    message = str(exc)
            elif ch == "t":
                row = recorder.stop()
                message = "recording stopped" if row else "not recording"
                if row and not args.multi_episode:
                    message = "recording stopped; finalized one episode"
                    break
            elif ch == "e":
                if recorder.active:
                    message = "stop current episode before choosing a replacement id"
                else:
                    value = prompt_text(
                        stdscr,
                        "replace next episode id (ep013 / 13, empty=auto): ",
                        restore_timeout_ms=max(1, int(1000.0 / args.loop_hz)),
                    )
                    if not value:
                        recorder.clear_one_shot_episode_index()
                        message = "replacement episode id cleared"
                    else:
                        try:
                            episode_index = parse_episode_id(value)
                            type_base = recorder.episode_type_index * recorder.episodes_per_type
                            type_count = episode_index - type_base
                            if (
                                not recorder.allow_type_overflow
                                and not (0 <= type_count < recorder.episodes_per_type)
                            ):
                                end_ep = type_base + recorder.episodes_per_type - 1
                                message = (
                                    f"ep{episode_index:03d} is outside this episode type; "
                                    f"expected ep{type_base:03d}-ep{end_ep:03d}"
                                )
                            else:
                                recorder.set_one_shot_episode_index(episode_index)
                                message = f"next recording will replace ep{episode_index:03d}"
                        except argparse.ArgumentTypeError as exc:
                            message = str(exc)
            elif ch and args.control_mode == "keyboard":
                command = keyboard_controller.handle_key(ch)
                if command:
                    recorder.log_keyboard_event("teleop_key", {"key": ch, "command": command})
                    message = command

            if args.control_mode == "keyboard":
                keyboard_controller.tick()
            recorder.sample(camera_manager.snapshot())
            if args.control_mode == "gamepad":
                control_status = gamepad_runner.status
            elif args.control_mode == "keyboard":
                control_status = keyboard_controller.last_command
            else:
                control_status = "record_only"
            draw_status(stdscr, args, control_status, camera_manager, recorder, message)
    finally:
        if recorder.active:
            recorder.stop()
        camera_manager.stop()
        gamepad_runner.shutdown()
        keyboard_controller.shutdown()


def main() -> None:
    args = parse_args()
    args.output_root = args.output_root.expanduser().resolve()
    if args.manifest is not None:
        args.manifest = args.manifest.expanduser().resolve()
    try:
        curses.wrapper(run_curses, args)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
