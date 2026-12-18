#!/usr/bin/env python3
"""Evaluate merged-video YOLO-World + temporal refinement for Stretch3 R2.

The script reads each episode's merged_color.mp4, splits it into head and wrist
views, obtains YOLO-World block proposals, refines short-term detections over
time, derives predicate scene graphs with spatial reasoning, and runs the
existing R2 PlanSpec verifier.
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
from scripts.real_robot.verify_stretch3_r2_plans import summarize_plan
from vla_runtime.real_robot_scene_graph import RealRobotBlockSceneGraphExtractor


DEFAULT_DATA_ROOT = REPO_ROOT / "data" / "videos" / "real_robot"
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "outputs" / "real_robot_scene_graphs"
DEFAULT_VERIFY_OUTPUT = (
    REPO_ROOT
    / "outputs"
    / "real_robot_verification"
    / "r2_red_on_yellow"
    / "summary.json"
)
DEFAULT_MODEL = Path("yolov8x-world.pt")
DEFAULT_DAG_PLAN = REPO_ROOT / "semantic_eval_client" / "plan_specs" / "r2_red_on_yellow_plan_dag.json"
DEFAULT_LINEAR_PLAN = REPO_ROOT / "semantic_eval_client" / "plan_specs" / "r2_red_on_yellow_plan_linear.json"

YOLO_CLASSES = [
    "red toy cube",
    "yellow toy cube",
    "blue toy cube",
    "toy cube",
]
BLOCK_LABELS = ("red_block", "yellow_block", "blue_block")


@dataclass
class Detection:
    label: str
    prompt: str
    conf: float
    bbox: tuple[float, float, float, float]
    source: str
    refined: bool = False

    def entity(self) -> dict[str, Any]:
        x1, y1, x2, y2 = self.bbox
        return {
            "label": self.label,
            "category": "block",
            "bbox": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
            "center": [round((x1 + x2) / 2.0, 2), round((y1 + y2) / 2.0, 2)],
            "area": round(max(0.0, x2 - x1) * max(0.0, y2 - y1), 2),
            "confidence": round(self.conf, 4),
            "source": self.source,
            "refined": self.refined,
        }


class TemporalRefiner:
    def __init__(self, *, max_gap_samples: int):
        self.max_gap_samples = max_gap_samples
        self.last: dict[str, tuple[Detection, int]] = {}

    def update(self, frame_idx: int, detections: dict[str, Detection], *, enabled: bool) -> dict[str, Detection]:
        out: dict[str, Detection] = {}
        for label in BLOCK_LABELS:
            det = detections.get(label)
            if det is not None:
                self.last[label] = (det, frame_idx)
                out[label] = det
                continue
            if not enabled:
                continue
            previous = self.last.get(label)
            if previous is None:
                continue
            prev_det, prev_frame = previous
            if frame_idx - prev_frame <= self.max_gap_samples:
                out[label] = Detection(
                    label=prev_det.label,
                    prompt=prev_det.prompt,
                    conf=max(0.01, prev_det.conf * 0.75),
                    bbox=prev_det.bbox,
                    source=prev_det.source,
                    refined=True,
                )
        return out


class StackRefiner:
    def __init__(self, *, stable_samples: int, persist_samples: int):
        self.stable_samples = stable_samples
        self.persist_samples = persist_samples
        self.recent: list[str | None] = []
        self.active: str | None = None
        self.active_frame: int | None = None

    def update(self, frame_idx: int, observed: str | None, *, enabled: bool) -> str | None:
        self.recent.append(observed)
        self.recent = self.recent[-max(1, self.stable_samples):]
        for candidate in ("on(red_block, yellow_block)", "on(yellow_block, red_block)"):
            if self.recent.count(candidate) >= self.stable_samples:
                self.active = candidate
                self.active_frame = frame_idx
                return candidate
        if observed is not None:
            return observed
        if enabled and self.active is not None and self.active_frame is not None:
            if frame_idx - self.active_frame <= self.persist_samples:
                return self.active
        if not enabled:
            return observed
        return None


@dataclass
class VisualRefineResult:
    detections: dict[str, Detection]
    stack_relation: str | None


class VisualBlockRefiner:
    """Provide image-space refinement candidates for YOLO-World proposals."""

    def __init__(self) -> None:
        self.extractors = {
            "head": RealRobotBlockSceneGraphExtractor(
                detect_colors=("red", "yellow", "blue"),
                detect_gripper=False,
                min_block_area=350,
                min_final_block_area=600,
                min_block_confidence=0.42,
                block_y_max_ratio=0.96,
                table_dark_v_max=160,
                table_s_max=145,
                contact_tolerance_px=28,
                horizontal_overlap_min=0.18,
                max_block_width_ratio=0.18,
                max_block_height_ratio=0.22,
            ),
            "wrist": RealRobotBlockSceneGraphExtractor(
                detect_colors=("red", "yellow", "blue"),
                detect_gripper=False,
                min_block_area=250,
                min_final_block_area=450,
                min_block_confidence=0.35,
                block_y_max_ratio=0.98,
                table_dark_v_max=170,
                table_s_max=170,
                contact_tolerance_px=28,
                horizontal_overlap_min=0.15,
                max_block_width_ratio=0.36,
                max_block_height_ratio=0.48,
            ),
        }

    def annotate(self, frame: np.ndarray, *, view: str) -> VisualRefineResult:
        result = self.extractors[view].annotate_bgr(frame)
        detections: dict[str, Detection] = {}
        for entity in result.entities:
            label = str(entity.get("label"))
            if label not in BLOCK_LABELS or entity.get("category") != "block":
                continue
            bbox = tuple(float(v) for v in entity["bbox"])
            detections[label] = Detection(
                label=label,
                prompt=f"{label.replace('_', ' ')} visual refine",
                conf=float(entity.get("confidence") or 0.5),
                bbox=bbox,
                source=f"{view}_yoloworld_visual_refine",
                refined=True,
            )
        stack_relation = None
        for pred in result.predicates:
            if pred in {"on(red_block, yellow_block)", "on(yellow_block, red_block)"}:
                stack_relation = pred
                break
        return VisualRefineResult(detections=detections, stack_relation=stack_relation)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--verify-output", type=Path, default=DEFAULT_VERIFY_OUTPUT)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--linear-plan", type=Path, default=DEFAULT_LINEAR_PLAN)
    parser.add_argument("--dag-plan", type=Path, default=DEFAULT_DAG_PLAN)
    parser.add_argument("--task-id", default=r2.TASK_ID)
    parser.add_argument("--episode-glob", default="*", help="Filter episode directory names.")
    parser.add_argument("--sample-every-frames", type=int, default=10)
    parser.add_argument("--max-episodes", type=int, default=None)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--conf", type=float, default=0.03)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--max-track-gap-samples", type=int, default=12)
    parser.add_argument("--stack-stable-samples", type=int, default=5)
    parser.add_argument("--stack-persist-samples", type=int, default=1)
    parser.add_argument(
        "--input-views",
        choices=["source", "merged"],
        default="source",
        help="Use original head/wrist videos by default; use merged to reproduce merged-video diagnostics.",
    )
    parser.add_argument("--no-temporal-refinement", action="store_true")
    parser.add_argument("--write-overlays", action="store_true")
    return parser.parse_args()


def split_views(frame: np.ndarray) -> dict[str, np.ndarray]:
    # The merged recorder concatenates a resized head tile with a 640px wrist
    # tile. The tiles are not necessarily equal width.
    mid = frame.shape[1] - 640 if frame.shape[1] > 800 else frame.shape[1] // 2
    return {
        "head": frame[:, :mid].copy(),
        "wrist": frame[:, mid:].copy(),
    }


def source_views_available(episode_dir: Path) -> bool:
    videos_dir = episode_dir / "videos"
    return (videos_dir / "head_color.mp4").exists() and (videos_dir / "wrist_color.mp4").exists()


def hue_score(image: np.ndarray, label: str) -> float:
    if image.size == 0:
        return 0.0
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    valid = (s > 45) & (v > 45)
    if label == "red_block":
        mask = ((h < 12) | (h > 165)) & valid
    elif label == "yellow_block":
        mask = (h > 15) & (h < 48) & valid
    elif label == "blue_block":
        mask = (h > 82) & (h < 128) & valid
    else:
        return 0.0
    return float(mask.mean())


def canonical_from_prompt_or_crop(frame: np.ndarray, bbox: tuple[float, float, float, float], prompt: str) -> str | None:
    low = prompt.lower()
    if "red" in low:
        return "red_block"
    if "yellow" in low:
        return "yellow_block"
    if "blue" in low:
        return "blue_block"
    x1, y1, x2, y2 = [int(round(v)) for v in bbox]
    crop = frame[max(0, y1):max(0, y2), max(0, x1):max(0, x2)]
    scores = {label: hue_score(crop, label) for label in BLOCK_LABELS}
    label, score = max(scores.items(), key=lambda item: item[1])
    return label if score >= 0.04 else None


def detect_blocks(model: Any, frame: np.ndarray, *, conf: float, imgsz: int, view: str) -> dict[str, Detection]:
    result = model.predict(frame, conf=conf, iou=0.4, imgsz=imgsz, verbose=False)[0]
    candidates: list[Detection] = []
    height, width = frame.shape[:2]
    for box in result.boxes:
        cls = int(box.cls[0])
        prompt = YOLO_CLASSES[cls]
        bbox = tuple(float(v) for v in box.xyxy[0].tolist())
        x1, y1, x2, y2 = bbox
        bw, bh = x2 - x1, y2 - y1
        if bw < 14 or bh < 14:
            continue
        if bw > width * 0.38 or bh > height * 0.45:
            continue
        label = canonical_from_prompt_or_crop(frame, bbox, prompt)
        if label is None:
            continue
        candidates.append(Detection(
            label=label,
            prompt=prompt,
            conf=float(box.conf[0]),
            bbox=bbox,
            source=view,
        ))
    best: dict[str, Detection] = {}
    for det in candidates:
        prev = best.get(det.label)
        if prev is None or det.conf > prev.conf:
            best[det.label] = det
    return best


def bbox_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    a_area = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    b_area = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    denom = a_area + b_area - inter
    return 0.0 if denom <= 0.0 else inter / denom


def center_distance(a: Detection, b: Detection) -> float:
    ax1, ay1, ax2, ay2 = a.bbox
    bx1, by1, bx2, by2 = b.bbox
    return float((((ax1 + ax2 - bx1 - bx2) / 2.0) ** 2 + ((ay1 + ay2 - by1 - by2) / 2.0) ** 2) ** 0.5)


def fuse_block_detections(
    yolo: dict[str, Detection],
    refine: dict[str, Detection],
    *,
    view: str,
) -> dict[str, Detection]:
    """Fuse YOLO-World proposals with visual refinement candidates.

    YOLO-World supplies category-level object proposals; the refinement pass
    stabilizes colored block identity and box geometry. When both are present,
    we prefer the refined geometry but keep the source explicit for provenance.
    """

    fused: dict[str, Detection] = {}
    for label in BLOCK_LABELS:
        ydet = yolo.get(label)
        rdet = refine.get(label)
        if rdet is not None and ydet is not None:
            agreement = bbox_iou(ydet.bbox, rdet.bbox)
            # Use the refined box when it agrees with YOLO or when YOLO is a
            # broad proposal. This handles cube faces that are partially
            # covered by the gripper or another cube.
            if agreement >= 0.03 or center_distance(ydet, rdet) <= max(ydet.bbox[2] - ydet.bbox[0], ydet.bbox[3] - ydet.bbox[1]) * 1.15:
                fused[label] = Detection(
                    label=label,
                    prompt=ydet.prompt,
                    conf=max(ydet.conf, rdet.conf),
                    bbox=rdet.bbox,
                    source=f"{view}_yoloworld_plus_visual_refine",
                    refined=True,
                )
                continue
        if rdet is not None:
            fused[label] = rdet
        elif ydet is not None:
            fused[label] = ydet
    return fused


def table_entity(frame: np.ndarray, view: str) -> dict[str, Any]:
    h, w = frame.shape[:2]
    y1 = int(round(h * (0.64 if view == "head" else 0.58)))
    return {
        "label": "table",
        "category": "surface",
        "bbox": [0, y1, w, h],
        "center": [round(w / 2.0, 2), round((y1 + h) / 2.0, 2)],
        "area": float(max(0, h - y1) * w),
        "confidence": 0.8,
        "source": f"{view}_spatial_floor",
    }


def x_overlap(a: dict[str, Any], b: dict[str, Any]) -> float:
    ax1, _, ax2, _ = [float(v) for v in a["bbox"]]
    bx1, _, bx2, _ = [float(v) for v in b["bbox"]]
    inter = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    return inter / max(1.0, min(ax2 - ax1, bx2 - bx1))


def infer_stack_relation(
    entities: dict[str, dict[str, Any]],
    *,
    preferred_top: str | None = None,
) -> str | None:
    def is_on(top_label: str, bottom_label: str) -> bool:
        top = entities.get(top_label)
        bottom = entities.get(bottom_label)
        if top is None or bottom is None:
            return False
        tx1, ty1, tx2, ty2 = [float(v) for v in top["bbox"]]
        bx1, by1, bx2, by2 = [float(v) for v in bottom["bbox"]]
        tw, bw = tx2 - tx1, bx2 - bx1
        tcx, bcx = (tx1 + tx2) / 2.0, (bx1 + bx2) / 2.0
        top_cy = (ty1 + ty2) / 2.0
        bottom_cy = (by1 + by2) / 2.0
        x_ok = x_overlap(top, bottom) > 0.16 or abs(tcx - bcx) <= 1.15 * max(tw, bw)
        vertical_ok = top_cy + 3 < bottom_cy or ty2 <= by2 + 8
        contact_ok = abs(ty2 - by1) < max(38.0, 0.65 * (by2 - by1)) or ty2 > by1
        return x_ok and vertical_ok and contact_ok

    red_on_yellow = is_on("red_block", "yellow_block")
    yellow_on_red = is_on("yellow_block", "red_block")
    if red_on_yellow and yellow_on_red:
        if preferred_top == "red_block":
            return "on(red_block, yellow_block)"
        if preferred_top == "yellow_block":
            return "on(yellow_block, red_block)"
        return None
    if red_on_yellow:
        return "on(red_block, yellow_block)"
    if yellow_on_red:
        return "on(yellow_block, red_block)"
    return None


def filter_stack_relation_by_top(relation: str | None, preferred_top: str | None) -> str | None:
    if relation is None or preferred_top is None:
        return relation
    if relation == "on(red_block, yellow_block)" and preferred_top != "red_block":
        return None
    if relation == "on(yellow_block, red_block)" and preferred_top != "yellow_block":
        return None
    return relation


def add_refined_grasp_relation(sample: dict[str, Any]) -> str | None:
    if "state(gripper, closed)" not in sample.get("predicates", []):
        return None
    if any(pred.startswith("grasped(gripper,") for pred in sample.get("predicates", [])):
        for pred in sample["predicates"]:
            if pred.startswith("grasped(gripper,"):
                return pred.removeprefix("grasped(gripper, ").removesuffix(")")
        return None
    entities = {str(ent.get("label")): ent for ent in sample.get("entities", [])}
    gripper = entities.get("gripper")
    if gripper is None:
        return None
    gx1, gy1, gx2, gy2 = [float(v) for v in gripper["bbox"]]
    gcx, gcy = float(gripper["center"][0]), float(gripper["center"][1])
    gw, gh = max(1.0, gx2 - gx1), max(1.0, gy2 - gy1)
    candidates: list[tuple[float, str]] = []
    for label in BLOCK_LABELS:
        block = entities.get(label)
        if block is None:
            continue
        bx, by = float(block["center"][0]), float(block["center"][1])
        dx = abs(bx - gcx) / gw
        dy = abs(by - gcy) / gh
        if dx <= 0.58 and 0.15 <= dy <= 1.25 and by <= gcy + 0.15 * gh:
            candidates.append((dx + 0.35 * dy, label))
    if not candidates:
        return None
    candidates.sort()
    label = candidates[0][1]
    r2.add_relation_if_missing(sample, r2.relation("grasped", "gripper", label))
    r2.add_relation_if_missing(sample, r2.relation("contact", "gripper", label))
    return label


def apply_gripper_release_semantics(sample: dict[str, Any]) -> None:
    """Expose empty-gripper state and suppress held-object stack relations."""
    r2.remove_relations(sample, predicates={"empty(gripper)"})
    predicates = set(sample.get("predicates", []))
    grasped = {pred for pred in predicates if pred.startswith("grasped(gripper,")}
    if "state(gripper, open)" in predicates and not grasped:
        r2.add_relation_if_missing(sample, r2.relation("empty", "gripper"))

    predicates = set(sample.get("predicates", []))
    if "empty(gripper)" in predicates:
        return
    r2.remove_relations(
        sample,
        predicates={
            "on(red_block, yellow_block)",
            "on(yellow_block, red_block)",
        },
    )


def relations_from_entities(
    entities: list[dict[str, Any]],
    *,
    stack_relation: str | None,
    include_spatial: bool,
) -> list[dict[str, Any]]:
    relations: list[dict[str, Any]] = []
    stacked_top: set[str] = set()
    if stack_relation == "on(red_block, yellow_block)":
        relations.append(r2.relation("on", "red_block", "yellow_block"))
        stacked_top.add("red_block")
    elif stack_relation == "on(yellow_block, red_block)":
        relations.append(r2.relation("on", "yellow_block", "red_block"))
        stacked_top.add("yellow_block")

    for ent in entities:
        label = str(ent.get("label"))
        if ent.get("category") == "block" and label not in stacked_top:
            relations.append(r2.relation("on", label, "table"))
    if include_spatial:
        r2.add_pairwise_spatial_relations(relations, entities)
    return r2.dedupe_relations(relations)


def frame_annotation_from_view(
    frame_idx: int,
    time_sec: float | None,
    view: str,
    frame: np.ndarray,
    detections: dict[str, Detection],
    stack_relation: str | None,
) -> r2.FrameAnnotation:
    entities = [table_entity(frame, view)] + [det.entity() for det in detections.values()]
    relations = relations_from_entities(
        entities,
        stack_relation=stack_relation if view == "head" else None,
        include_spatial=view == "head",
    )
    extra_debug: dict[str, Any] = {
        "detector": "yoloworld_temporal_refine",
        "num_blocks": len(detections),
        "refined_blocks": sorted(label for label, det in detections.items() if det.refined),
        "stack_relation": stack_relation if view == "head" else None,
    }
    if view == "wrist":
        raw = {"entities": entities, "relations": relations, "debug": extra_debug}
        entities, wrist_relations, wrist_debug = r2.normalize_wrist_annotation(frame, raw)
        relations = wrist_relations
        extra_debug.update(wrist_debug)
    predicates = sorted(r2.predicate_from_relation(rel) for rel in relations)
    return r2.FrameAnnotation(
        frame_idx=frame_idx,
        time_sec=time_sec,
        view=view,
        entities=entities,
        relations=relations,
        predicates=predicates,
        debug=extra_debug,
        overlay_frame=None,
    )


def draw_overlay(frame: np.ndarray, sample: dict[str, Any], verdict_hint: str) -> np.ndarray:
    out = frame.copy()
    mid = out.shape[1] // 2
    for ent in sample["entities"]:
        if ent.get("category") != "block":
            continue
        x1, y1, x2, y2 = [int(round(v)) for v in ent["bbox"]]
        color = {
            "red_block": (0, 0, 255),
            "yellow_block": (0, 220, 255),
            "blue_block": (255, 180, 0),
        }.get(str(ent["label"]), (255, 255, 255))
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        cv2.rectangle(out, (x1 + mid, y1), (x2 + mid, y2), color, 2)
        cv2.putText(out, str(ent["label"]), (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
    lines = [
        f"{sample['episode_id']} frame={sample['frame_idx']}",
        "relations: " + ", ".join(p for p in sample["predicates"] if p.startswith("on("))[:150],
        verdict_hint,
    ]
    cv2.rectangle(out, (8, 24), (820, 118), (20, 20, 20), -1)
    for i, line in enumerate(lines):
        cv2.putText(out, line, (18, 52 + i * 28), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2)
    return out


def annotate_episode(
    episode_dir: Path,
    output_root: Path,
    model: Any,
    args: argparse.Namespace,
) -> tuple[dict[str, Any], dict[str, Any]]:
    metadata = r2.load_metadata(episode_dir)
    episode_id = str(metadata["episode_id"])
    videos_dir = episode_dir / "videos"
    merged_video = episode_dir / "videos" / "merged_color.mp4"
    head_video = videos_dir / "head_color.mp4"
    wrist_video = videos_dir / "wrist_color.mp4"
    use_source_views = args.input_views == "source" and source_views_available(episode_dir)
    if not use_source_views and not merged_video.exists():
        raise FileNotFoundError(merged_video)

    cap = cv2.VideoCapture(str(merged_video)) if not use_source_views else None
    head_cap = cv2.VideoCapture(str(head_video)) if use_source_views else None
    wrist_cap = cv2.VideoCapture(str(wrist_video)) if use_source_views else None
    if use_source_views:
        assert head_cap is not None and wrist_cap is not None
        if not head_cap.isOpened():
            raise FileNotFoundError(head_video)
        if not wrist_cap.isOpened():
            raise FileNotFoundError(wrist_video)
        fps = float(head_cap.get(cv2.CAP_PROP_FPS) or 0.0)
        total_frames = int(head_cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    else:
        assert cap is not None
        if not cap.isOpened():
            raise FileNotFoundError(merged_video)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    refine_enabled = not args.no_temporal_refinement
    refiners = {
        "head": TemporalRefiner(max_gap_samples=args.max_track_gap_samples * args.sample_every_frames),
        "wrist": TemporalRefiner(max_gap_samples=args.max_track_gap_samples * args.sample_every_frames),
    }
    visual_refiner = VisualBlockRefiner()
    stack_refiner = StackRefiner(
        stable_samples=args.stack_stable_samples,
        persist_samples=args.stack_persist_samples * args.sample_every_frames,
    )
    sample_rows: list[dict[str, Any]] = []
    overlay_frames: list[np.ndarray] = []
    last_grasped: str | None = None

    frame_idx = -1
    sampled = 0
    try:
        while True:
            if use_source_views:
                assert head_cap is not None and wrist_cap is not None
                ok, head_frame = head_cap.read()
                if not ok:
                    break
                frame = None
            else:
                assert cap is not None
                ok, frame = cap.read()
                if not ok:
                    break
            frame_idx += 1
            if frame_idx % max(1, args.sample_every_frames) != 0:
                continue
            if args.max_samples is not None and sampled >= args.max_samples:
                break

            if use_source_views:
                assert wrist_cap is not None
                wrist_cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                wrist_ok, wrist_frame = wrist_cap.read()
                if not wrist_ok:
                    wrist_frame = head_frame
                views = {"head": head_frame, "wrist": wrist_frame}
            else:
                assert frame is not None
                views = split_views(frame)
            detections_by_view: dict[str, dict[str, Detection]] = {}
            refine_stack_by_view: dict[str, str | None] = {}
            for view, view_img in views.items():
                yolo_raw = detect_blocks(model, view_img, conf=args.conf, imgsz=args.imgsz, view=view)
                visual = visual_refiner.annotate(view_img, view=view)
                raw = fuse_block_detections(yolo_raw, visual.detections, view=view)
                detections_by_view[view] = refiners[view].update(frame_idx, raw, enabled=refine_enabled)
                refine_stack_by_view[view] = visual.stack_relation

            head_entities = {label: det.entity() for label, det in detections_by_view["head"].items()}
            refined_head_stack = filter_stack_relation_by_top(refine_stack_by_view.get("head"), last_grasped)
            observed_stack = refined_head_stack
            observed_stack = filter_stack_relation_by_top(observed_stack, last_grasped)
            refined_stack = stack_refiner.update(frame_idx, observed_stack, enabled=refine_enabled)

            head_ann = frame_annotation_from_view(
                frame_idx,
                None if fps <= 0 else frame_idx / fps,
                "head",
                views["head"],
                detections_by_view["head"],
                refined_stack,
            )
            wrist_ann = frame_annotation_from_view(
                frame_idx,
                None if fps <= 0 else frame_idx / fps,
                "wrist",
                views["wrist"],
                detections_by_view["wrist"],
                None,
            )
            sample = r2.combine_annotations(episode_id, frame_idx, head_ann, wrist_ann)
            sample["merged_video_path"] = str(merged_video) if merged_video.exists() else None
            sample["input_views"] = "source" if use_source_views else "merged"
            sample["refinement_enabled"] = refine_enabled
            if refine_enabled:
                refined_grasp = add_refined_grasp_relation(sample)
                if refined_grasp is not None:
                    last_grasped = refined_grasp
            apply_gripper_release_semantics(sample)
            sample_rows.append(sample)
            if args.write_overlays and not use_source_views and sampled in {0, 1}:
                assert frame is not None
                overlay_frames.append(draw_overlay(frame, sample, "merged YOLO-World + refinement"))
            sampled += 1
    finally:
        if cap is not None:
            cap.release()
        if head_cap is not None:
            head_cap.release()
        if wrist_cap is not None:
            wrist_cap.release()

    event_rows = r2.event_rows_from_samples(sample_rows)
    episode_out = output_root / r2.TASK_ID / episode_id
    samples_path = episode_out / "scene_graph_samples.jsonl"
    events_path = episode_out / "scene_graph_events.jsonl"
    summary_path = episode_out / "summary.json"
    r2.write_jsonl(samples_path, sample_rows)
    r2.write_jsonl(events_path, event_rows)

    if args.write_overlays and sample_rows and merged_video.exists():
        overlay_dir = episode_out / "overlays"
        overlay_dir.mkdir(parents=True, exist_ok=True)
        for idx in sorted({0, len(sample_rows) // 2, len(sample_rows) - 1}):
            frame_no = int(sample_rows[idx]["frame_idx"])
            cap = cv2.VideoCapture(str(merged_video))
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_no)
            ok, frame = cap.read()
            cap.release()
            if ok:
                cv2.imwrite(str(overlay_dir / f"merged_{frame_no:06d}.jpg"), draw_overlay(frame, sample_rows[idx], "merged YOLO-World + refinement"))

    episode_summary = r2.summarize_episode(
        metadata,
        sample_rows,
        event_rows,
        {
            "merged": {
                "video_path": str(merged_video),
                "fps": fps,
                "total_frames": total_frames,
                "sample_every_frames": args.sample_every_frames,
                "sampled_frames": sampled,
                "input_views": "source" if use_source_views else "merged",
                "head_video_path": str(head_video) if use_source_views else None,
                "wrist_video_path": str(wrist_video) if use_source_views else None,
                "detector": "yoloworld_visual_temporal_refine" if refine_enabled else "yoloworld_visual_refine",
            }
        },
    )
    episode_summary.update({
        "episode_dir": str(episode_dir),
        "scene_graph_samples_path": str(samples_path),
        "scene_graph_events_path": str(events_path),
        "summary_path": str(summary_path),
        "refinement_enabled": refine_enabled,
    })
    r2.write_json(summary_path, episode_summary)

    manifest_row = dict(metadata)
    manifest_row.update({
        "episode_dir": str(episode_dir),
        "video_path": str(merged_video),
        "video_paths": {"merged": str(merged_video)},
        "scene_graph_path": str(events_path),
        "scene_graph_samples_path": str(samples_path),
        "scene_graph_summary_path": str(summary_path),
        "scene_graph_check_passed": episode_summary["check_passed"],
        "scene_graph_warnings": episode_summary["warnings"],
        "scene_graph_detector": "yoloworld_visual_temporal_refine" if refine_enabled else "yoloworld_visual_refine",
    })
    return manifest_row, episode_summary


def main() -> None:
    args = parse_args()
    if args.task_id != r2.TASK_ID:
        raise SystemExit(f"this script currently supports only {r2.TASK_ID!r}")
    os.environ.setdefault("YOLO_CONFIG_DIR", str(REPO_ROOT / ".cache" / "ultralytics"))
    os.environ.setdefault("MPLCONFIGDIR", str(REPO_ROOT / ".cache" / "matplotlib"))
    os.environ.setdefault("XDG_CACHE_HOME", str(REPO_ROOT / ".cache"))

    from ultralytics import YOLO

    model = YOLO(str(args.model))
    model.set_classes(YOLO_CLASSES)

    task_dir = args.data_root / r2.TASK_ID
    episode_dirs = [
        path for path in sorted(task_dir.iterdir())
        if path.is_dir()
        and path.match(args.episode_glob)
        and (path / "videos" / "merged_color.mp4").exists()
    ]
    if args.max_episodes is not None:
        episode_dirs = episode_dirs[:args.max_episodes]
    if not episode_dirs:
        raise SystemExit(f"no merged videos found under {task_dir}")

    manifest_rows: list[dict[str, Any]] = []
    episode_summaries: list[dict[str, Any]] = []
    failures = 0
    for episode_dir in episode_dirs:
        manifest_row, summary = annotate_episode(episode_dir, args.output_root, model, args)
        manifest_rows.append(manifest_row)
        episode_summaries.append(summary)
        failures += int(not summary["check_passed"])
        status = "ok" if summary["check_passed"] else "warn"
        print(f"[{status}] {summary['episode_id']} samples={summary['sampled_frames']} events={summary['event_rows']}")
        for warning in summary["warnings"]:
            print(f"  - {warning}")

    manifest_path = args.output_root / "manifest_with_scene_graphs.jsonl"
    summary_path = args.output_root / "summary.json"
    r2.write_jsonl(manifest_path, manifest_rows)
    by_type: dict[str, dict[str, int]] = {}
    for summary in episode_summaries:
        episode_type = str(summary["episode_type"])
        stats = by_type.setdefault(episode_type, {"total": 0, "passed": 0})
        stats["total"] += 1
        stats["passed"] += int(bool(summary["check_passed"]))
    overall = {
        "task_id": r2.TASK_ID,
        "data_root": str(args.data_root),
        "output_root": str(args.output_root),
        "episodes": len(episode_summaries),
        "refinement_enabled": not args.no_temporal_refinement,
        "failed_checks": failures,
        "by_type": by_type,
        "manifest_with_scene_graphs": str(manifest_path),
        "episode_summaries": episode_summaries,
    }
    r2.write_json(summary_path, overall)
    print(f"[manifest] {manifest_path}")
    print(f"[summary] {summary_path}")
    print(f"[checks] {len(episode_summaries) - failures}/{len(episode_summaries)} passed")

    scene_root = args.output_root / r2.TASK_ID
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
        print(
            f"[{plan['plan_name']}] correct={plan['correct']}/{plan['total']} "
            f"tp={plan['tp']} tn={plan['tn']} fp={plan['fp']} fn={plan['fn']}"
        )


if __name__ == "__main__":
    main()
