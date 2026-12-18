#!/usr/bin/env python3
"""Evaluate YOLO-World + visual refinement scene graphs for Stretch3 R1.

The task is ordered fruit placement:

    put the banana on the blue plate, then put the apple on the blue plate

The script reads the recorded episode folders, detects fruit/plate objects from
the head and wrist videos, refines boxes with image-space cues, derives
predicate scene graphs with spatial rules, and verifies the result against a
small ordered PlanSpec.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.real_robot import annotate_stretch3_r2_scene_graphs as r2
from vla_runtime.plan_spec_monitor import PlanSpecMonitor


TASK_ID = "r1_banana_then_apple_blue_plate"
OBJECT_LABELS = ("apple", "banana", "blue_plate", "onion")
VERIFY_OBJECTS = ("banana", "apple")
REFINE_ONLY_LABELS = {"apple", "banana", "blue_plate"}
FINAL_GOALS = {
    "empty(gripper)",
    "on(banana, blue_plate)",
    "on(apple, blue_plate)",
}

DEFAULT_DATA_ROOT = REPO_ROOT / "data" / "videos" / "real_robot"
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "outputs" / "real_robot_scene_graphs"
DEFAULT_VERIFY_OUTPUT = (
    REPO_ROOT
    / "outputs"
    / "real_robot_verification"
    / TASK_ID
    / "summary.json"
)
DEFAULT_MODEL = Path("yolov8x-world.pt")
DEFAULT_DAG_PLAN = REPO_ROOT / "semantic_eval_client" / "plan_specs" / "r1_banana_then_apple_blue_plate_plan_dag.json"
DEFAULT_LINEAR_PLAN = REPO_ROOT / "semantic_eval_client" / "plan_specs" / "r1_banana_then_apple_blue_plate_plan_linear.json"

YOLO_CLASSES = [
    "red toy apple",
    "yellow toy banana",
    "blue plastic plate",
    "pink toy onion",
    "apple",
    "banana",
    "blue plate",
    "plate",
]

PLATE_TRACK_MERGE_NUM = 2
PLATE_TRACK_MERGE_DEN = 3
PLATE_TRACK_REUSE_NUM = 6
PLATE_TRACK_REUSE_DEN = 7
PLATE_MAX_UNION_WIDTH_PX = 210
PLATE_MAX_UNION_HEIGHT_PX = 105
PLATE_MIN_AREA_PX = 3000
PLATE_MAX_WIDTH_RATIO_NUM = 2
PLATE_MAX_WIDTH_RATIO_DEN = 5
PLATE_MAX_HEIGHT_RATIO_NUM = 1
PLATE_MAX_HEIGHT_RATIO_DEN = 5
PLATE_REFINE_HUE_LOW = 88
PLATE_REFINE_HUE_HIGH = 112
PLATE_REFINE_S_MIN = 55
PLATE_REFINE_V_MIN = 60
PLATE_REFINE_ROI_TOP_NUM = 2
PLATE_REFINE_ROI_TOP_DEN = 5
PLATE_REFINE_PART_MIN_AREA_PX = 50
PLATE_REFINE_MIN_AREA_PX = 200
APPLE_PLATE_OVERLAP_MIN_PERCENT = 70
APPLE_PLATE_SUPPORT_OVERLAP_MIN_PERCENT = 40
APPLE_PLATE_CENTER_MIN_PERCENT = 20
APPLE_PLATE_CENTER_MAX_PERCENT = 90
BANANA_PLATE_OVERLAP_MIN_PERCENT = 30
BANANA_PLATE_CENTER_MARGIN_PX = 18
BANANA_PLATE_BOTTOM_MARGIN_PX = 22
FRUIT_GRIPPER_CLOSED_RATIO = 8
ONION_APPLE_HUE_RATIO_NUM = 3
ONION_APPLE_HUE_RATIO_DEN = 4
ONION_HUE_MIN_PERCENT = 20
REFINE_MIN_YOLO_AREA_PERCENT = 20
BANANA_MAX_BOX_HEIGHT_PERCENT = 90
DEFAULT_MAX_BOX_SIZE_PERCENT = 70


@dataclass
class Detection:
    label: str
    prompt: str
    conf: float
    bbox: tuple[float, float, float, float]
    view: str
    source: str
    refined: bool = False

    def entity(self) -> dict[str, Any]:
        x1, y1, x2, y2 = self.bbox
        category = "surface" if self.label == "blue_plate" else "object"
        return {
            "label": self.label,
            "category": category,
            "bbox": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
            "center": [round((x1 + x2) / 2.0, 2), round((y1 + y2) / 2.0, 2)],
            "area": round(max(0.0, x2 - x1) * max(0.0, y2 - y1), 2),
            "confidence": round(self.conf, 4),
            "view": self.view,
            "source": self.source,
            "refined": self.refined,
        }


class TemporalObjectRefiner:
    def __init__(self, *, max_gap_samples: int):
        self.max_gap_samples = max_gap_samples
        self.last: dict[str, tuple[Detection, int]] = {}

    def update(self, sample_idx: int, detections: dict[str, Detection], *, enabled: bool) -> dict[str, Detection]:
        out: dict[str, Detection] = {}
        for label in OBJECT_LABELS:
            det = detections.get(label)
            previous = self.last.get(label)
            if label == "blue_plate" and det is not None and previous is not None:
                prev_det, prev_sample = previous
                px1, py1, px2, py2 = prev_det.bbox
                dx1, dy1, dx2, dy2 = det.bbox
                pcx, pcy = (px1 + px2) / 2.0, (py1 + py2) / 2.0
                dcx, dcy = (dx1 + dx2) / 2.0, (dy1 + dy2) / 2.0
                prev_size = max(px2 - px1, py2 - py1, 1.0)
                det_size = max(dx2 - dx1, dy2 - dy1, 1.0)
                center_shift = ((pcx - dcx) ** 2 + (pcy - dcy) ** 2) ** 0.5
                max_size = max(prev_size, det_size)
                if center_shift * PLATE_TRACK_MERGE_DEN <= max_size * PLATE_TRACK_MERGE_NUM:
                    union_bbox = (
                        min(px1, dx1),
                        min(py1, dy1),
                        max(px2, dx2),
                        max(py2, dy2),
                    )
                    union_w = union_bbox[2] - union_bbox[0]
                    union_h = union_bbox[3] - union_bbox[1]
                    if union_w > PLATE_MAX_UNION_WIDTH_PX or union_h > PLATE_MAX_UNION_HEIGHT_PX:
                        union_bbox = det.bbox
                    det = Detection(
                        label=det.label,
                        prompt=det.prompt,
                        conf=max(det.conf, prev_det.conf),
                        bbox=union_bbox,
                        view=det.view,
                        source=det.source,
                        refined=True,
                    )
                elif (
                    center_shift * PLATE_TRACK_REUSE_DEN > prev_size * PLATE_TRACK_REUSE_NUM
                    and sample_idx - prev_sample <= self.max_gap_samples
                ):
                    out[label] = Detection(
                        label=prev_det.label,
                        prompt=prev_det.prompt,
                        conf=max(0.01, prev_det.conf * 0.90),
                        bbox=prev_det.bbox,
                        view=prev_det.view,
                        source=prev_det.source,
                        refined=True,
                    )
                    continue
            if det is not None:
                self.last[label] = (det, sample_idx)
                out[label] = det
                continue
            if not enabled:
                continue
            if previous is None:
                continue
            prev_det, prev_sample = previous
            if label == "blue_plate" or sample_idx - prev_sample <= self.max_gap_samples:
                out[label] = Detection(
                    label=prev_det.label,
                    prompt=prev_det.prompt,
                    conf=max(0.01, prev_det.conf * 0.70),
                    bbox=prev_det.bbox,
                    view=prev_det.view,
                    source=prev_det.source,
                    refined=True,
                )
        return out


class StableRelation:
    def __init__(self, *, on_samples: int, off_samples: int):
        self.on_samples = on_samples
        self.off_samples = off_samples
        self.true_count = 0
        self.false_count = 0
        self.active = False

    def update(self, observed: bool) -> bool:
        if observed:
            self.true_count += 1
            self.false_count = 0
            if self.true_count >= self.on_samples:
                self.active = True
        else:
            self.false_count += 1
            self.true_count = 0
            if self.false_count >= self.off_samples:
                self.active = False
        return self.active


@dataclass
class GraspPhaseTracker:
    """Track one physically continuous closed-gripper grasp phase."""

    observed_state: str | None = None
    active: bool = False
    blocked_until_open: bool = False
    grasped: str | None = None

    def observe(self, state: str) -> None:
        if state == "open":
            self.active = False
            self.blocked_until_open = False
            self.grasped = None
        self.observed_state = state

    def begin(self, grasped: str) -> None:
        self.active = True
        self.grasped = grasped

    def release(self) -> None:
        self.active = False
        self.blocked_until_open = self.observed_state == "closed"
        self.grasped = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--verify-output", type=Path, default=DEFAULT_VERIFY_OUTPUT)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--linear-plan", type=Path, default=DEFAULT_LINEAR_PLAN)
    parser.add_argument("--dag-plan", type=Path, default=DEFAULT_DAG_PLAN)
    parser.add_argument("--task-id", default=TASK_ID)
    parser.add_argument("--episode-glob", default="*")
    parser.add_argument("--sample-every-frames", type=int, default=20)
    parser.add_argument("--max-episodes", type=int, default=None)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--conf", type=float, default=0.035)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--max-track-gap-samples", type=int, default=8)
    parser.add_argument("--relation-on-samples", type=int, default=2)
    parser.add_argument("--relation-off-samples", type=int, default=4)
    parser.add_argument(
        "--terminal-window-samples",
        type=int,
        default=10,
        help="Number of final scene-graph samples used by the terminal-only checker.",
    )
    parser.add_argument(
        "--terminal-only-mode",
        choices=["final_window", "ever"],
        default="ever",
        help=(
            "terminal-only baseline semantics. 'final_window' checks whether terminal goals "
            "appear in the final sample window. 'ever' checks whether terminal goals appear "
            "at any point in the episode."
        ),
    )
    parser.add_argument("--no-temporal-refinement", action="store_true")
    parser.add_argument("--use-wrist", action="store_true", help="Also run detection and refinement on wrist video.")
    parser.add_argument("--refresh-yolo-cache", action="store_true", help="Ignore saved YOLO raw detections and recompute them.")
    parser.add_argument("--write-overlays", action="store_true")
    return parser.parse_args()


def canonical_label(prompt: str) -> str | None:
    low = prompt.lower()
    if "banana" in low:
        return "banana"
    if "apple" in low:
        return "apple"
    if "onion" in low:
        return "onion"
    if "plate" in low:
        return "blue_plate"
    return None


def color_mask(frame: np.ndarray, label: str) -> np.ndarray:
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    valid = (s > 35) & (v > 35)
    if label == "apple":
        return (((h < 10) | (h > 165)) & (s > 55) & (v > 45)).astype(np.uint8) * 255
    if label == "banana":
        return ((h > 15) & (h < 45) & (s > 45) & (v > 45)).astype(np.uint8) * 255
    if label == "blue_plate":
        return (
            (h >= PLATE_REFINE_HUE_LOW)
            & (h <= PLATE_REFINE_HUE_HIGH)
            & (s >= PLATE_REFINE_S_MIN)
            & (v >= PLATE_REFINE_V_MIN)
        ).astype(np.uint8) * 255
    if label == "onion":
        return ((h > 135) & (h < 178) & (s > 35) & (v > 45)).astype(np.uint8) * 255
    return np.zeros(frame.shape[:2], dtype=np.uint8)


def hue_score(image: np.ndarray, label: str) -> float:
    if image.size == 0:
        return 0.0
    return float((color_mask(image, label) > 0).mean())


def color_refine_detections(frame: np.ndarray, *, view: str) -> dict[str, Detection]:
    detections: dict[str, Detection] = {}
    min_area = {
        "apple": 120.0,
        "banana": 140.0,
        "blue_plate": 450.0,
        "onion": 100.0,
    }
    h, w = frame.shape[:2]
    kernel = np.ones((5, 5), dtype=np.uint8)
    for label in OBJECT_LABELS:
        mask = color_mask(frame, label)
        if label == "blue_plate":
            mask[: h * PLATE_REFINE_ROI_TOP_NUM // PLATE_REFINE_ROI_TOP_DEN, :] = 0
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if label == "blue_plate":
            parts: list[tuple[float, tuple[float, float, float, float]]] = []
            for contour in contours:
                area = float(cv2.contourArea(contour))
                if area < PLATE_REFINE_PART_MIN_AREA_PX:
                    continue
                x, y, bw, bh = cv2.boundingRect(contour)
                if bw < 6 or bh < 6:
                    continue
                candidate = (float(x), float(y), float(x + bw), float(y + bh))
                parts.append((area, candidate))
            parts.sort(reverse=True, key=lambda item: item[0])
            union_bbox: tuple[float, float, float, float] | None = None
            total_area = 0.0
            for area, bbox in parts:
                if union_bbox is None:
                    trial = bbox
                else:
                    trial = (
                        min(union_bbox[0], bbox[0]),
                        min(union_bbox[1], bbox[1]),
                        max(union_bbox[2], bbox[2]),
                        max(union_bbox[3], bbox[3]),
                    )
                union_w = trial[2] - trial[0]
                union_h = trial[3] - trial[1]
                if union_w > PLATE_MAX_UNION_WIDTH_PX or union_h > PLATE_MAX_UNION_HEIGHT_PX:
                    continue
                union_bbox = trial
                total_area += area
            if union_bbox is not None and total_area >= PLATE_REFINE_MIN_AREA_PX:
                detections[label] = Detection(
                    label=label,
                    prompt=f"{label} visual refine",
                    conf=0.45,
                    bbox=union_bbox,
                    view=view,
                    source=f"{view}_visual_refine",
                    refined=True,
                )
            continue
        best: tuple[float, tuple[float, float, float, float]] | None = None
        for contour in contours:
            area = float(cv2.contourArea(contour))
            if area < min_area[label]:
                continue
            x, y, bw, bh = cv2.boundingRect(contour)
            if bw < 10 or bh < 10:
                continue
            if label == "blue_plate" and area < PLATE_MIN_AREA_PX:
                continue
            if label == "blue_plate" and (
                bw * PLATE_MAX_WIDTH_RATIO_DEN > w * PLATE_MAX_WIDTH_RATIO_NUM
                or bh * PLATE_MAX_HEIGHT_RATIO_DEN > h * PLATE_MAX_HEIGHT_RATIO_NUM
            ):
                continue
            if bw > w * 0.65 or bh > h * 0.65:
                continue
            if label != "blue_plate" and (bw > w * 0.45 or bh > h * 0.45):
                continue
            score = area
            if best is None or score > best[0]:
                best = (score, (float(x), float(y), float(x + bw), float(y + bh)))
        if best is None:
            continue
        detections[label] = Detection(
            label=label,
            prompt=f"{label} visual refine",
            conf=0.45,
            bbox=best[1],
            view=view,
            source=f"{view}_visual_refine",
            refined=True,
        )
    return detections


def predict_yolo_rows(model: Any, frame: np.ndarray, *, conf: float, imgsz: int) -> list[dict[str, Any]]:
    result = model.predict(frame, conf=conf, iou=0.45, imgsz=imgsz, verbose=False)[0]
    rows: list[dict[str, Any]] = []
    for box in result.boxes:
        cls_idx = int(box.cls[0])
        rows.append({
            "class_index": cls_idx,
            "prompt": YOLO_CLASSES[cls_idx],
            "conf": float(box.conf[0]),
            "bbox": [float(v) for v in box.xyxy[0].tolist()],
        })
    return rows


def detections_from_yolo_rows(rows: list[dict[str, Any]], frame: np.ndarray, *, view: str) -> dict[str, Detection]:
    candidates: list[Detection] = []
    h, w = frame.shape[:2]
    for row in rows:
        prompt = str(row["prompt"])
        label = canonical_label(prompt)
        if label is None:
            continue
        bbox = tuple(float(v) for v in row["bbox"])
        x1, y1, x2, y2 = bbox
        bw, bh = x2 - x1, y2 - y1
        if bw < 12 or bh < 12:
            continue
        if label == "blue_plate" and bw * bh < PLATE_MIN_AREA_PX:
            continue
        if label == "blue_plate" and (
            bw * PLATE_MAX_WIDTH_RATIO_DEN > w * PLATE_MAX_WIDTH_RATIO_NUM
            or bh * PLATE_MAX_HEIGHT_RATIO_DEN > h * PLATE_MAX_HEIGHT_RATIO_NUM
        ):
            continue
        max_height_percent = (
            BANANA_MAX_BOX_HEIGHT_PERCENT
            if label == "banana"
            else DEFAULT_MAX_BOX_SIZE_PERCENT
        )
        if (
            bw * 100 > w * DEFAULT_MAX_BOX_SIZE_PERCENT
            or bh * 100 > h * max_height_percent
        ):
            continue
        crop = frame[max(0, int(y1)):max(0, int(y2)), max(0, int(x1)):max(0, int(x2))]
        score = hue_score(crop, label)
        conf = float(row["conf"])
        if label == "blue_plate":
            ok = score >= 0.015 or conf >= 0.18
        else:
            ok = score >= 0.018 or conf >= 0.20
        if not ok:
            continue
        candidates.append(Detection(
            label=label,
            prompt=prompt,
            conf=conf,
            bbox=bbox,
            view=view,
            source=f"{view}_yoloworld",
        ))
    best: dict[str, Detection] = {}
    for det in candidates:
        prev = best.get(det.label)
        if prev is None or det.conf > prev.conf:
            best[det.label] = det
    return best


def detect_objects(model: Any, frame: np.ndarray, *, conf: float, imgsz: int, view: str) -> dict[str, Detection]:
    return detections_from_yolo_rows(
        predict_yolo_rows(model, frame, conf=conf, imgsz=imgsz),
        frame,
        view=view,
    )


def read_yolo_cache(path: Path) -> dict[tuple[int, str], list[dict[str, Any]]]:
    if not path.exists():
        return {}
    cache: dict[tuple[int, str], list[dict[str, Any]]] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            cache[(int(row["frame_idx"]), str(row["view"]))] = list(row.get("detections", []))
    return cache


def write_yolo_cache(path: Path, cache: dict[tuple[int, str], list[dict[str, Any]]]) -> None:
    rows = [
        {
            "frame_idx": frame_idx,
            "view": view,
            "detections": detections,
        }
        for (frame_idx, view), detections in sorted(cache.items())
    ]
    r2.write_jsonl(path, rows)


def bbox_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    denom = area_a + area_b - inter
    return 0.0 if denom <= 0 else inter / denom


def center_distance(a: Detection, b: Detection) -> float:
    ax1, ay1, ax2, ay2 = a.bbox
    bx1, by1, bx2, by2 = b.bbox
    return float((((ax1 + ax2 - bx1 - bx2) / 2.0) ** 2 + ((ay1 + ay2 - by1 - by2) / 2.0) ** 2) ** 0.5)


def fuse_detections(yolo: dict[str, Detection], refine: dict[str, Detection], *, view: str) -> dict[str, Detection]:
    fused: dict[str, Detection] = {}
    for label in OBJECT_LABELS:
        ydet = yolo.get(label)
        rdet = refine.get(label)
        if ydet is not None and rdet is not None:
            box_w = max(ydet.bbox[2] - ydet.bbox[0], ydet.bbox[3] - ydet.bbox[1], 1.0)
            yolo_area = max(
                1.0,
                (ydet.bbox[2] - ydet.bbox[0])
                * (ydet.bbox[3] - ydet.bbox[1]),
            )
            refine_area = max(
                0.0,
                (rdet.bbox[2] - rdet.bbox[0])
                * (rdet.bbox[3] - rdet.bbox[1]),
            )
            area_consistent = (
                refine_area * 100
                >= yolo_area * REFINE_MIN_YOLO_AREA_PERCENT
            )
            geometrically_consistent = (
                bbox_iou(ydet.bbox, rdet.bbox) >= 0.02
                or center_distance(ydet, rdet) <= 1.25 * box_w
            )
            if area_consistent and geometrically_consistent:
                fused[label] = Detection(
                    label=label,
                    prompt=ydet.prompt,
                    conf=max(ydet.conf, rdet.conf),
                    bbox=rdet.bbox,
                    view=view,
                    source=f"{view}_yoloworld_plus_visual_refine",
                    refined=True,
                )
                continue
        if ydet is not None:
            fused[label] = ydet
        elif rdet is not None and label in REFINE_ONLY_LABELS:
            fused[label] = rdet
    return fused


def expanded_box_px(box: tuple[float, float, float, float], margin_px: int) -> tuple[float, float, float, float]:
    x1, y1, x2, y2 = box
    return (x1 - margin_px, y1 - margin_px, x2 + margin_px, y2 + margin_px)


def point_in_box(point: tuple[float, float], box: tuple[float, float, float, float]) -> bool:
    x, y = point
    x1, y1, x2, y2 = box
    return x1 <= x <= x2 and y1 <= y <= y2


def overlap_ratio(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(1.0, (ax2 - ax1) * (ay2 - ay1))
    return inter / area_a


def infer_on_plate(
    obj: Detection | None,
    plate: Detection | None,
    *,
    previously_active: bool = False,
) -> bool:
    if obj is None or plate is None:
        return False
    if obj.view != plate.view:
        return False
    ox1, oy1, ox2, oy2 = obj.bbox
    px1, py1, px2, py2 = plate.bbox
    cx = (ox1 + ox2) / 2.0
    cy = (oy1 + oy2) / 2.0
    if obj.label == "apple":
        overlap_percent = int(round(overlap_ratio(obj.bbox, plate.bbox) * 100.0))
        center_percent = int(round(100.0 * (cx - px1) / max(px2 - px1, 1.0)))
        bottom_center_supported = point_in_box((cx, oy2), plate.bbox)
        return (
            APPLE_PLATE_CENTER_MIN_PERCENT <= center_percent <= APPLE_PLATE_CENTER_MAX_PERCENT
            and (
                overlap_percent >= APPLE_PLATE_OVERLAP_MIN_PERCENT
                or (
                    overlap_percent >= APPLE_PLATE_SUPPORT_OVERLAP_MIN_PERCENT
                    and bottom_center_supported
                )
            )
        )
    bottom_center = (cx, oy2)
    center_margin = BANANA_PLATE_CENTER_MARGIN_PX if obj.label == "banana" else 10
    bottom_margin = BANANA_PLATE_BOTTOM_MARGIN_PX if obj.label == "banana" else 12
    plate_box = expanded_box_px(plate.bbox, center_margin)
    spatially_supported = (
        point_in_box((cx, cy), plate_box)
        or point_in_box(bottom_center, expanded_box_px(plate.bbox, bottom_margin))
    )
    if obj.label != "banana":
        return spatially_supported
    if previously_active:
        return spatially_supported
    overlap_percent = int(round(overlap_ratio(obj.bbox, plate.bbox) * 100.0))
    return spatially_supported and overlap_percent >= BANANA_PLATE_OVERLAP_MIN_PERCENT


def table_entity(frame: np.ndarray, view: str) -> dict[str, Any]:
    h, w = frame.shape[:2]
    y1 = int(round(h * (0.60 if view == "head" else 0.55)))
    return {
        "label": "table",
        "category": "surface",
        "bbox": [0, y1, w, h],
        "center": [round(w / 2.0, 2), round((y1 + h) / 2.0, 2)],
        "area": float(max(0, h - y1) * w),
        "confidence": 0.8,
        "view": view,
        "source": f"{view}_workspace_floor",
    }


def relation(relation_type: str, subject: str, obj: str) -> dict[str, Any]:
    return {
        "relation_type": relation_type,
        "subject_label": subject,
        "object_label": obj,
        "object_label_1": None,
        "object_label_2": None,
        "object_value": None,
    }


def relations_to_predicates(relations: list[dict[str, Any]]) -> list[str]:
    return sorted(r2.predicate_from_relation(rel) for rel in r2.dedupe_relations(relations))


def sample_from_detections(
    episode_id: str,
    frame_idx: int,
    time_sec: float | None,
    detections_by_view: dict[str, dict[str, Detection]],
    active_relations: set[str],
    views: dict[str, np.ndarray],
) -> dict[str, Any]:
    entities: list[dict[str, Any]] = [table_entity(views["head"], "head")]
    for view in ("head", "wrist"):
        for det in detections_by_view.get(view, {}).values():
            ent = det.entity()
            ent["source_view"] = view
            entities.append(ent)

    relations: list[dict[str, Any]] = []
    if any(det.label == "blue_plate" for dets in detections_by_view.values() for det in dets.values()):
        relations.append(relation("on", "blue_plate", "table"))
    for label in VERIFY_OBJECTS:
        if f"on({label}, blue_plate)" in active_relations:
            relations.append(relation("on", label, "blue_plate"))
        elif any(label in dets for dets in detections_by_view.values()):
            relations.append(relation("on", label, "table"))
    for label in ("onion",):
        if f"on({label}, blue_plate)" in active_relations:
            relations.append(relation("on", label, "blue_plate"))
        elif any(label in dets for dets in detections_by_view.values()):
            relations.append(relation("on", label, "table"))

    predicates = relations_to_predicates(relations)
    return {
        "episode_id": episode_id,
        "frame_idx": frame_idx,
        "time_sec": time_sec,
        "views": {
            view: {
                "entities": [det.entity() for det in detections_by_view.get(view, {}).values()],
                "raw_on_plate": sorted(
                    f"on({label}, blue_plate)"
                    for label in ("apple", "banana", "onion")
                    if f"on({label}, blue_plate)" in active_relations
                ),
            }
            for view in ("head", "wrist")
        },
        "entities": entities,
        "relations": r2.dedupe_relations(relations),
        "predicates": predicates,
        "debug": {
            "detector": "yoloworld_visual_temporal_refine",
            "active_plate_relations": sorted(active_relations),
        },
    }


def add_wrist_gripper_semantics(
    sample: dict[str, Any],
    wrist_frame: np.ndarray,
    wrist_detections: dict[str, Detection],
    *,
    previous_state: str,
    grasp_phase: GraspPhaseTracker,
) -> str:
    markers = r2.detect_gripper_markers(wrist_frame)
    has_both_markers = all(
        marker_id in markers for marker_id in r2.GRIPPER_MARKER_IDS
    )
    if has_both_markers:
        distance, ratio = r2.gripper_aperture(markers)
        observed_state = (
            "closed"
            if ratio is not None and ratio <= FRUIT_GRIPPER_CLOSED_RATIO
            else "open"
        )
        gripper_debug = {"aperture_px": distance, "aperture_ratio": ratio}
    else:
        observed_state = previous_state
        distance, ratio = r2.gripper_aperture(markers)
        gripper_debug = {"aperture_px": distance, "aperture_ratio": ratio}

    gripper = r2.build_gripper_entity(markers, wrist_frame.shape)
    if gripper is not None:
        sample["entities"] = [
            entity for entity in sample["entities"]
            if entity.get("label") != "gripper"
        ]
        sample["entities"].append(gripper)

    grasp_phase.observe(observed_state)
    grasped = grasp_phase.grasped
    candidates: list[tuple[float, str]] = []
    if (
        observed_state == "closed"
        and has_both_markers
        and not grasp_phase.blocked_until_open
    ):
        for label in ("banana", "apple", "onion"):
            detection = wrist_detections.get(label)
            if detection is None or "yoloworld" not in detection.source:
                continue
            if f"on({label}, blue_plate)" in sample["predicates"]:
                continue
            score = r2.block_between_gripper_fingers(detection.entity(), markers)
            if score is not None:
                candidates.append((score, label))
    if grasped is None and candidates:
        candidates.sort()
        grasped = candidates[0][1]

    identity_refined = False
    if (
        grasp_phase.grasped is None
        and grasped == "apple"
        and "apple" in wrist_detections
    ):
        x1, y1, x2, y2 = (
            int(value) for value in wrist_detections["apple"].bbox
        )
        crop = wrist_frame[
            max(0, y1):max(0, y2),
            max(0, x1):max(0, x2),
        ]
        apple_hue_percent = int(round(100 * hue_score(crop, "apple")))
        onion_hue_percent = int(round(100 * hue_score(crop, "onion")))
        if (
            onion_hue_percent >= ONION_HUE_MIN_PERCENT
            and onion_hue_percent * ONION_APPLE_HUE_RATIO_DEN
            >= apple_hue_percent * ONION_APPLE_HUE_RATIO_NUM
        ):
            grasped = "onion"
            identity_refined = True
    if grasped is not None and grasp_phase.grasped is None:
        grasp_phase.begin(grasped)

    # A stable support relation is stronger release evidence than residual
    # image-space proximity between the fruit and the gripper fingers.
    if grasped is not None and f"on({grasped}, blue_plate)" in sample["predicates"]:
        semantic_state = "open"
        grasp_phase.release()
        grasped = None
    else:
        semantic_state = observed_state

    r2.add_relation_if_missing(
        sample,
        r2.relation("state", "gripper", value=semantic_state),
    )

    if grasped is not None:
        r2.add_relation_if_missing(
            sample,
            r2.relation("grasped", "gripper", grasped),
        )
        r2.add_relation_if_missing(
            sample,
            r2.relation("contact", "gripper", grasped),
        )
        r2.remove_relations(
            sample,
            predicates={
                f"on({grasped}, table)",
                f"on({grasped}, blue_plate)",
            },
        )
    else:
        r2.add_relation_if_missing(sample, r2.relation("empty", "gripper"))

    sample["debug"]["gripper"] = {
        "state": semantic_state,
        "observed_state": observed_state,
        "grasped": grasped,
        "grasp_phase_active": grasp_phase.active,
        "grasp_blocked_until_open": grasp_phase.blocked_until_open,
        "identity_refined": identity_refined,
        "marker_ids": sorted(markers),
        "candidates": [
            {"score": round(score, 4), "label": label}
            for score, label in sorted(candidates)
        ],
        **gripper_debug,
    }
    return observed_state


def draw_overlay(frame: np.ndarray, sample: dict[str, Any], title: str) -> np.ndarray:
    out = frame.copy()
    colors = {
        "apple": (0, 0, 255),
        "banana": (0, 220, 255),
        "blue_plate": (255, 180, 0),
        "onion": (255, 0, 255),
    }
    for ent in sample.get("entities", []):
        label = str(ent.get("label"))
        if label not in colors:
            continue
        x1, y1, x2, y2 = [int(round(v)) for v in ent["bbox"]]
        color = colors[label]
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        cv2.putText(out, label, (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
    lines = [
        title,
        f"{sample['episode_id']} frame={sample['frame_idx']}",
        "relations: " + ", ".join(pred for pred in sample["predicates"] if pred.startswith("on("))[:150],
    ]
    cv2.rectangle(out, (8, 24), (850, 118), (20, 20, 20), -1)
    for i, line in enumerate(lines):
        cv2.putText(out, line, (18, 52 + 28 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2)
    return out


def load_metadata(episode_dir: Path) -> dict[str, Any]:
    metadata_path = episode_dir / "metadata" / "metadata.json"
    if metadata_path.exists():
        return json.loads(metadata_path.read_text(encoding="utf-8"))
    return {"episode_id": episode_dir.name, "task_id": TASK_ID}


def annotate_episode(
    episode_dir: Path,
    output_root: Path,
    model: Any,
    args: argparse.Namespace,
) -> tuple[dict[str, Any], dict[str, Any]]:
    metadata = load_metadata(episode_dir)
    episode_id = str(metadata.get("episode_id") or episode_dir.name)
    videos_dir = episode_dir / "videos"
    head_video = videos_dir / "head_color.mp4"
    wrist_video = videos_dir / "wrist_color.mp4"
    merged_video = videos_dir / "merged_color.mp4"
    if not head_video.exists():
        raise FileNotFoundError(f"missing head video under {videos_dir}")
    if args.use_wrist and not wrist_video.exists():
        raise FileNotFoundError(f"missing wrist video under {videos_dir}")

    head_cap = cv2.VideoCapture(str(head_video))
    wrist_cap = cv2.VideoCapture(str(wrist_video)) if args.use_wrist else None
    if not head_cap.isOpened():
        raise FileNotFoundError(head_video)
    if wrist_cap is not None and not wrist_cap.isOpened():
        raise FileNotFoundError(wrist_video)
    fps = float(head_cap.get(cv2.CAP_PROP_FPS) or 0.0)
    total_frames = int(head_cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    episode_out = output_root / TASK_ID / episode_id
    yolo_cache_path = episode_out / "yoloworld_raw_detections.jsonl"
    yolo_cache: dict[tuple[int, str], list[dict[str, Any]]] = (
        {} if args.refresh_yolo_cache else read_yolo_cache(yolo_cache_path)
    )
    yolo_cache_dirty = False

    refine_enabled = not args.no_temporal_refinement
    trackers = {
        "head": TemporalObjectRefiner(max_gap_samples=args.max_track_gap_samples),
        "wrist": TemporalObjectRefiner(max_gap_samples=args.max_track_gap_samples),
    }
    relation_trackers = {
        f"on({label}, blue_plate)": StableRelation(
            on_samples=args.relation_on_samples,
            off_samples=args.relation_off_samples,
        )
        for label in ("apple", "banana", "onion")
    }

    sample_rows: list[dict[str, Any]] = []
    sample_idx = 0
    frame_idx = -1
    last_gripper_state = "open"
    grasp_phase = GraspPhaseTracker()
    try:
        while True:
            ok, head_frame = head_cap.read()
            if not ok:
                break
            frame_idx += 1
            if frame_idx % max(1, args.sample_every_frames) != 0:
                continue
            if args.max_samples is not None and sample_idx >= args.max_samples:
                break

            views = {"head": head_frame}
            if wrist_cap is not None:
                wrist_cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                wrist_ok, wrist_frame = wrist_cap.read()
                if wrist_ok:
                    views["wrist"] = wrist_frame

            detections_by_view: dict[str, dict[str, Detection]] = {}
            for view, frame in views.items():
                cache_key = (frame_idx, view)
                yolo_rows = yolo_cache.get(cache_key)
                if yolo_rows is None:
                    yolo_rows = predict_yolo_rows(model, frame, conf=args.conf, imgsz=args.imgsz)
                    yolo_cache[cache_key] = yolo_rows
                    yolo_cache_dirty = True
                yolo = detections_from_yolo_rows(yolo_rows, frame, view=view)
                refined = color_refine_detections(frame, view=view)
                raw = fuse_detections(yolo, refined, view=view)
                detections_by_view[view] = trackers[view].update(sample_idx, raw, enabled=refine_enabled)

            raw_relations: set[str] = set()
            for label in ("apple", "banana", "onion"):
                relation_name = f"on({label}, blue_plate)"
                for view in views:
                    dets = detections_by_view[view]
                    if infer_on_plate(
                        dets.get(label),
                        dets.get("blue_plate"),
                        previously_active=relation_trackers[relation_name].active,
                    ):
                        raw_relations.add(relation_name)
                        break
            active_relations = {
                rel
                for rel, tracker in relation_trackers.items()
                if tracker.update(rel in raw_relations)
            }

            sample = sample_from_detections(
                episode_id,
                frame_idx,
                None if fps <= 0 else frame_idx / fps,
                detections_by_view,
                active_relations,
                views,
            )
            if "wrist" in views:
                last_gripper_state = add_wrist_gripper_semantics(
                    sample,
                    views["wrist"],
                    detections_by_view.get("wrist", {}),
                    previous_state=last_gripper_state,
                    grasp_phase=grasp_phase,
                )
            sample["source_video_paths"] = {
                "head": str(head_video),
                "wrist": str(wrist_video) if args.use_wrist else None,
                "merged": str(merged_video) if merged_video.exists() else None,
            }
            sample["refinement_enabled"] = refine_enabled
            sample["raw_plate_relations"] = sorted(raw_relations)
            sample_rows.append(sample)
            sample_idx += 1
    finally:
        head_cap.release()
        if wrist_cap is not None:
            wrist_cap.release()
    if yolo_cache_dirty:
        write_yolo_cache(yolo_cache_path, yolo_cache)

    event_rows = r2.event_rows_from_samples(sample_rows)
    samples_path = episode_out / "scene_graph_samples.jsonl"
    events_path = episode_out / "scene_graph_events.jsonl"
    summary_path = episode_out / "summary.json"
    r2.write_jsonl(samples_path, sample_rows)
    r2.write_jsonl(events_path, event_rows)

    if args.write_overlays and sample_rows:
        overlay_dir = episode_out / "overlays"
        overlay_dir.mkdir(parents=True, exist_ok=True)
        for idx in sorted({0, len(sample_rows) // 2, len(sample_rows) - 1}):
            row = sample_rows[idx]
            cap = cv2.VideoCapture(str(head_video))
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(row["frame_idx"]))
            ok, frame = cap.read()
            cap.release()
            if ok:
                cv2.imwrite(str(overlay_dir / f"head_{int(row['frame_idx']):06d}.jpg"), draw_overlay(frame, row, "YOLO-World + refine"))

    warnings: list[str] = []
    final_preds = stable_final_predicates(sample_rows)
    missing_final = sorted(FINAL_GOALS - final_preds)
    if missing_final:
        warnings.append("missing final goals: " + ", ".join(missing_final))
    episode_summary = {
        "episode_id": episode_id,
        "task_id": TASK_ID,
        "episode_index": int(metadata.get("episode_index", episode_index_from_id(episode_id))),
        "episode_type": str(metadata.get("episode_type", episode_type_from_id(episode_id))),
        "episode_dir": str(episode_dir),
        "sampled_frames": len(sample_rows),
        "event_rows": len(event_rows),
        "check_passed": not warnings,
        "warnings": warnings,
        "final_predicates": sorted(final_preds),
        "source_videos": {
            "head": str(head_video),
            "wrist": str(wrist_video) if args.use_wrist else None,
            "merged": str(merged_video) if merged_video.exists() else None,
        },
        "video_info": {
            "fps": fps,
            "total_frames": total_frames,
            "sample_every_frames": args.sample_every_frames,
        },
        "scene_graph_samples_path": str(samples_path),
        "scene_graph_events_path": str(events_path),
        "yoloworld_raw_detections_path": str(yolo_cache_path),
        "summary_path": str(summary_path),
        "detector": "yoloworld_visual_temporal_refine" if refine_enabled else "yoloworld_visual_refine",
    }
    r2.write_json(summary_path, episode_summary)

    manifest_row = dict(metadata)
    manifest_row.update({
        "episode_dir": str(episode_dir),
        "scene_graph_path": str(events_path),
        "scene_graph_samples_path": str(samples_path),
        "scene_graph_summary_path": str(summary_path),
        "yoloworld_raw_detections_path": str(yolo_cache_path),
        "scene_graph_detector": episode_summary["detector"],
        "scene_graph_final_predicates": episode_summary["final_predicates"],
        "scene_graph_warnings": warnings,
    })
    return manifest_row, episode_summary


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def episode_index_from_id(episode_id: str) -> int:
    marker = "_ep"
    tail = episode_id.split(marker, 1)[1]
    digits = []
    for ch in tail:
        if not ch.isdigit():
            break
        digits.append(ch)
    return int("".join(digits))


def episode_type_from_id(episode_id: str) -> str:
    tail = episode_id.split("_ep", 1)[-1]
    parts = tail.split("_", 1)
    return parts[1] if len(parts) == 2 else ""


def stable_final_predicates(samples: list[dict[str, Any]], window: int = 1) -> set[str]:
    final_rows = samples[-window:]
    if not final_rows:
        return set()
    counts: dict[str, int] = {}
    for row in final_rows:
        for pred in row.get("predicates", []):
            counts[str(pred)] = counts.get(str(pred), 0) + 1
    threshold = len(final_rows) // 2 + 1
    return {pred for pred, count in counts.items() if count >= threshold}


def final_window_predicates(samples: list[dict[str, Any]], window: int) -> set[str]:
    final_rows = samples[-max(1, window):]
    predicates: set[str] = set()
    for row in final_rows:
        predicates.update(str(pred) for pred in row.get("predicates", []))
    return predicates


def ever_predicates(samples: list[dict[str, Any]]) -> set[str]:
    predicates: set[str] = set()
    for row in samples:
        predicates.update(str(pred) for pred in row.get("predicates", []))
    return predicates


def terminal_goal_predicates(plan_path: Path) -> set[str]:
    data = json.loads(plan_path.read_text(encoding="utf-8"))
    goals = data.get("terminal_goal") or data.get("terminal_goals") or data.get("goal")
    if goals:
        return {str(pred) for pred in goals}
    out: set[str] = set()
    for step in data.get("steps", []):
        out.update(str(pred) for pred in step.get("postcondition", []))
    return out


def verify_episode(plan_path: Path, episode_dir: Path) -> dict[str, Any]:
    samples = read_jsonl(episode_dir / "scene_graph_samples.jsonl")
    if not samples:
        raise ValueError(f"empty scene graph samples: {episode_dir}")
    monitor = PlanSpecMonitor.from_spec(plan_path)
    violations: list[dict[str, Any]] = []
    first_detect_frame: int | None = None
    previous_predicates = samples[0].get("predicates", [])
    monitor.step(int(samples[0].get("frame_idx", 0)), previous_predicates, previous_predicates)
    banana_milestone_seen = "on(banana, blue_plate)" in previous_predicates
    monitor_halted = False
    order_violation = False

    for row in samples[1:]:
        frame_idx = int(row.get("frame_idx", 0))
        current_predicates = row.get("predicates", [])
        current_predicate_set = set(str(pred) for pred in current_predicates)

        if (
            "on(apple, blue_plate)" in current_predicate_set
            and not banana_milestone_seen
        ):
            violations.append({
                "type": "dependency_order_violation",
                "description": (
                    "apple reached blue_plate before the ordered "
                    "banana-on-blue_plate milestone"
                ),
                "step_id": 3,
                "step_name": "place_apple_on_blue_plate",
                "predicate": "+on(apple, blue_plate)",
                "frame_idx": frame_idx,
            })
            first_detect_frame = frame_idx
            monitor_halted = True
            order_violation = True
            break

        report = monitor.step(frame_idx, current_predicates, previous_predicates)
        if report.violations and first_detect_frame is None:
            first_detect_frame = frame_idx
        for violation in report.to_dict()["violations"]:
            item = dict(violation)
            item["frame_idx"] = frame_idx
            violations.append(item)
            if item.get("type") == "dependency_order_violation":
                order_violation = True
        if report.violations:
            monitor_halted = True
            break
        banana_milestone_seen = (
            banana_milestone_seen
            or "on(banana, blue_plate)" in current_predicate_set
        )
        previous_predicates = current_predicates

    terminal_frame = int(samples[-1].get("frame_idx", len(samples))) + 1
    terminal_report = None
    if not monitor_halted:
        terminal_report = monitor.step(
            terminal_frame,
            previous_predicates,
            previous_predicates,
        )
        for violation in terminal_report.to_dict()["violations"]:
            item = dict(violation)
            item["frame_idx"] = terminal_frame
            violations.append(item)
        if terminal_report.violations and first_detect_frame is None:
            first_detect_frame = terminal_frame

    final_predicates = stable_final_predicates(samples)
    goals = terminal_goal_predicates(plan_path)
    terminal_goal_satisfied = goals <= final_predicates
    plan_completed = (
        not monitor_halted
        and terminal_report is not None
        and (terminal_report.done or monitor._current_step() is None)
    )
    first_relation_frame: dict[str, int] = {}
    for row in samples:
        predicates = set(str(pred) for pred in row.get("predicates", []))
        for pred in ("on(banana, blue_plate)", "on(apple, blue_plate)"):
            if pred in predicates and pred not in first_relation_frame:
                first_relation_frame[pred] = int(row.get("frame_idx", 0))
    online_detected = bool(violations)
    terminal_plan_incomplete = (not plan_completed) or (not terminal_goal_satisfied)
    detected_failure = online_detected or terminal_plan_incomplete
    if terminal_plan_incomplete and first_detect_frame is None:
        first_detect_frame = terminal_frame

    episode_id = str(samples[0].get("episode_id") or episode_dir.name)
    episode_index = episode_index_from_id(episode_id)
    expected_success = episode_index < 10
    predicted_success = not detected_failure
    return {
        "episode_id": episode_id,
        "episode_index": episode_index,
        "episode_type": episode_type_from_id(episode_id),
        "groundtruth_success": expected_success,
        "plan_completed": plan_completed,
        "terminal_goal_satisfied": terminal_goal_satisfied,
        "online_detected": online_detected,
        "terminal_plan_incomplete": terminal_plan_incomplete,
        "detected_failure": detected_failure,
        "predicted_success": predicted_success,
        "correct": predicted_success == expected_success,
        "first_detect_frame": first_detect_frame,
        "completed_step_ids": sorted(monitor.completed_step_ids),
        "violations": violations,
        "terminal_pending_postconditions": [
            f"terminal_goal:{pred}" for pred in sorted(goals - final_predicates)
        ],
        "first_relation_frame": first_relation_frame,
        "order_violation": order_violation,
        "final_predicates": sorted(final_predicates),
    }


def confusion_counts(results: list[dict[str, Any]]) -> dict[str, int]:
    counts = {"tp": 0, "tn": 0, "fp": 0, "fn": 0}
    for result in results:
        is_error = not result["groundtruth_success"]
        detected = result["detected_failure"]
        if is_error and detected:
            counts["tp"] += 1
        elif not is_error and not detected:
            counts["tn"] += 1
        elif not is_error and detected:
            counts["fp"] += 1
        else:
            counts["fn"] += 1
    return counts


def summarize_plan(plan_name: str, plan_path: Path, scene_graph_root: Path) -> dict[str, Any]:
    episode_dirs = sorted(
        path for path in scene_graph_root.iterdir()
        if path.is_dir() and (path / "scene_graph_samples.jsonl").exists()
    )
    results = [verify_episode(plan_path, path) for path in episode_dirs]
    counts = confusion_counts(results)
    by_type: dict[str, dict[str, int]] = {}
    for result in results:
        bucket = by_type.setdefault(result["episode_type"], {"total": 0, "correct": 0, "detected": 0})
        bucket["total"] += 1
        bucket["correct"] += int(result["correct"])
        bucket["detected"] += int(result["detected_failure"])
    total = len(results)
    correct = sum(int(result["correct"]) for result in results)
    return {
        "plan_name": plan_name,
        "plan_path": str(plan_path),
        "scene_graph_root": str(scene_graph_root),
        "total": total,
        "correct": correct,
        "accuracy": correct / total if total else 0.0,
        **counts,
        "by_type": by_type,
        "failures": [result for result in results if not result["correct"]],
        "results": results,
    }


def summarize_terminal_only(
    scene_graph_root: Path,
    *,
    output_path: Path,
    terminal_window_samples: int,
    terminal_only_mode: str,
) -> dict[str, Any]:
    results: list[dict[str, Any]] = []
    for episode_dir in sorted(path for path in scene_graph_root.iterdir() if path.is_dir()):
        samples_path = episode_dir / "scene_graph_samples.jsonl"
        if not samples_path.exists():
            continue
        samples = read_jsonl(samples_path)
        if terminal_only_mode == "ever":
            final_predicates = ever_predicates(samples)
        else:
            final_predicates = final_window_predicates(samples, terminal_window_samples)
        episode_id = str(samples[0].get("episode_id") or episode_dir.name)
        episode_index = episode_index_from_id(episode_id)
        terminal_goal_satisfied = FINAL_GOALS <= final_predicates
        detected_failure = not terminal_goal_satisfied
        expected_success = episode_index < 10
        results.append({
            "episode_id": episode_id,
            "episode_index": episode_index,
            "episode_type": episode_type_from_id(episode_id),
            "groundtruth_success": expected_success,
            "terminal_goal_satisfied": terminal_goal_satisfied,
            "detected_failure": detected_failure,
            "predicted_success": not detected_failure,
            "correct": (not detected_failure) == expected_success,
            "terminal_predicates": sorted(final_predicates),
            "missing_terminal_goals": sorted(FINAL_GOALS - final_predicates),
        })
    counts = confusion_counts(results)
    by_type: dict[str, dict[str, int]] = {}
    for result in results:
        bucket = by_type.setdefault(result["episode_type"], {"total": 0, "correct": 0, "detected": 0})
        bucket["total"] += 1
        bucket["correct"] += int(result["correct"])
        bucket["detected"] += int(result["detected_failure"])
    total = len(results)
    correct = sum(int(result["correct"]) for result in results)
    summary = {
        "plan_name": (
            "terminal_only_ever_achieved"
            if terminal_only_mode == "ever"
            else f"terminal_only_final_{terminal_window_samples}_sample_window"
        ),
        "scene_graph_root": str(scene_graph_root),
        "terminal_window_samples": terminal_window_samples,
        "terminal_only_mode": terminal_only_mode,
        "terminal_window_mode": "any_in_window" if terminal_only_mode == "final_window" else None,
        "total": total,
        "correct": correct,
        "accuracy": correct / total if total else 0.0,
        **counts,
        "by_type": by_type,
        "failures": [result for result in results if not result["correct"]],
        "results": results,
    }
    r2.write_json(output_path, summary)
    return summary


def print_plan_summary(summary: dict[str, Any]) -> None:
    print(
        f"[{summary['plan_name']}] correct={summary['correct']}/{summary['total']} "
        f"tp={summary['tp']} tn={summary['tn']} fp={summary['fp']} fn={summary['fn']}"
    )
    for episode_type, bucket in sorted(summary["by_type"].items()):
        print(
            f"  {episode_type:24s} correct={bucket['correct']:2d}/{bucket['total']:2d} "
            f"detected={bucket['detected']:2d}/{bucket['total']:2d}"
        )
    if summary["failures"]:
        print("  failures:")
        for failure in summary["failures"][:20]:
            print(
                f"    {failure['episode_id']} gt={failure['groundtruth_success']} "
                f"pred={failure['predicted_success']}"
            )


def main() -> None:
    args = parse_args()
    if args.task_id != TASK_ID:
        raise SystemExit(f"this script supports only {TASK_ID!r}")
    os.environ.setdefault("YOLO_CONFIG_DIR", str(REPO_ROOT / ".cache" / "ultralytics"))
    os.environ.setdefault("MPLCONFIGDIR", str(REPO_ROOT / ".cache" / "matplotlib"))
    os.environ.setdefault("XDG_CACHE_HOME", str(REPO_ROOT / ".cache"))

    from ultralytics import YOLO

    model = YOLO(str(args.model))
    model.set_classes(YOLO_CLASSES)

    task_dir = args.data_root / TASK_ID
    episode_dirs = [
        path for path in sorted(task_dir.iterdir())
        if path.is_dir()
        and path.match(args.episode_glob)
        and (path / "videos" / "head_color.mp4").exists()
        and (path / "videos" / "wrist_color.mp4").exists()
    ]
    if args.max_episodes is not None:
        episode_dirs = episode_dirs[:args.max_episodes]
    if not episode_dirs:
        raise SystemExit(f"no source videos found under {task_dir}")

    manifest_rows: list[dict[str, Any]] = []
    episode_summaries: list[dict[str, Any]] = []
    for episode_dir in episode_dirs:
        manifest_row, summary = annotate_episode(episode_dir, args.output_root, model, args)
        manifest_rows.append(manifest_row)
        episode_summaries.append(summary)
        status = "ok" if summary["check_passed"] else "warn"
        print(f"[{status}] {summary['episode_id']} samples={summary['sampled_frames']} events={summary['event_rows']}")
        for warning in summary["warnings"]:
            print(f"  - {warning}")

    manifest_path = args.output_root / "manifest_with_scene_graphs.jsonl"
    summary_path = args.output_root / "summary.json"
    r2.write_jsonl(manifest_path, manifest_rows)
    by_type: dict[str, dict[str, int]] = {}
    for summary in episode_summaries:
        bucket = by_type.setdefault(summary["episode_type"], {"total": 0, "passed_final_goals": 0})
        bucket["total"] += 1
        bucket["passed_final_goals"] += int(summary["check_passed"])
    overall = {
        "task_id": TASK_ID,
        "data_root": str(args.data_root),
        "output_root": str(args.output_root),
        "episodes": len(episode_summaries),
        "refinement_enabled": not args.no_temporal_refinement,
        "manifest_with_scene_graphs": str(manifest_path),
        "by_type": by_type,
        "episode_summaries": episode_summaries,
    }
    r2.write_json(summary_path, overall)
    print(f"[manifest] {manifest_path}")
    print(f"[summary] {summary_path}")

    scene_root = args.output_root / TASK_ID
    verify_output = {
        "groundtruth_rule": "episode_index < 10 is success; episode_index >= 10 is failure",
        "scene_graph_root": str(scene_root),
        "detector": "yoloworld_visual_temporal_refine" if not args.no_temporal_refinement else "yoloworld_visual_refine",
        "plans": [
            summarize_plan("linear", args.linear_plan, scene_root),
            summarize_plan("dag", args.dag_plan, scene_root),
        ],
    }
    args.verify_output.parent.mkdir(parents=True, exist_ok=True)
    args.verify_output.write_text(json.dumps(verify_output, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[verify] {args.verify_output}")
    for plan in verify_output["plans"]:
        print_plan_summary(plan)

    terminal_summary_path = args.verify_output.parent / "terminal_only_final_window_summary.json"
    terminal_summary = summarize_terminal_only(
        scene_root,
        output_path=terminal_summary_path,
        terminal_window_samples=args.terminal_window_samples,
        terminal_only_mode=args.terminal_only_mode,
    )
    print(f"[terminal-only] {terminal_summary_path}")
    print_plan_summary(terminal_summary)


if __name__ == "__main__":
    main()
