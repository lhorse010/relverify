#!/usr/bin/env python3
"""Batch scene-graph annotation for Stretch3 R2 real-robot videos.

The script reads the recorded R2 dataset layout produced by
stretch3_keyboard_record.py and writes PlanSpec-friendly scene graph JSONL
files. It combines:

- head_color.mp4: stable block/table spatial relations.
- wrist_color.mp4: gripper state and grasped(gripper, block).

Outputs are written under semantic_eval_client/data/stretch3_data by default.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from vla_runtime.real_robot_scene_graph import RealRobotBlockSceneGraphExtractor


DEFAULT_DATA_ROOT = (
    REPO_ROOT
    / "semantic_eval_client"
    / "data"
    / "stretch3_data"
    / "stretch3_keyboard_record"
)
DEFAULT_OUTPUT_ROOT = (
    REPO_ROOT
    / "semantic_eval_client"
    / "data"
    / "stretch3_data"
    / "r2_scene_graph_annotations"
)

TASK_ID = "r2_red_on_yellow"
REQUIRED_OBJECTS = ("red_block", "yellow_block")
OPTIONAL_OBJECTS = ("blue_block",)
SPATIAL_MARGIN_PX = 18
FRONT_BACK_MARGIN_PX = 18
ABOVE_BELOW_MARGIN_PX = 16
FINAL_WINDOW = 2
GRIPPER_MARKER_IDS = (200, 201)
GRIPPER_CLOSED_RATIO = 6.95
TRACKED_OBJECT_LABELS = ("red_block", "yellow_block", "blue_block")
MAX_TRACK_GAP_FRAMES = 30


@dataclass
class FrameAnnotation:
    frame_idx: int
    time_sec: float | None
    view: str
    entities: list[dict[str, Any]]
    relations: list[dict[str, Any]]
    predicates: list[str]
    debug: dict[str, Any]
    overlay_frame: np.ndarray | None = None


def relation(
    relation_type: str,
    subject: str,
    obj: str | None = None,
    value: str | None = None,
) -> dict[str, Any]:
    return {
        "relation_type": relation_type,
        "subject_label": subject,
        "object_label": obj,
        "object_label_1": None,
        "object_label_2": None,
        "object_value": value,
    }


def predicate_from_relation(rel: dict[str, Any]) -> str:
    rtype = rel["relation_type"]
    subject = rel["subject_label"]
    obj = rel.get("object_label")
    value = rel.get("object_value")
    if obj is not None:
        return f"{rtype}({subject}, {obj})"
    if value is not None:
        return f"{rtype}({subject}, {value})"
    return f"{rtype}({subject})"


def dedupe_relations(relations: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[tuple[Any, ...]] = set()
    out = []
    for rel in relations:
        key = (
            rel.get("relation_type"),
            rel.get("subject_label"),
            rel.get("object_label"),
            rel.get("object_label_1"),
            rel.get("object_label_2"),
            rel.get("object_value"),
        )
        if key in seen:
            continue
        seen.add(key)
        out.append(rel)
    return out


def relation_predicate_set(relations: list[dict[str, Any]]) -> set[str]:
    return {predicate_from_relation(rel) for rel in relations}


def add_relation_if_missing(row: dict[str, Any], rel: dict[str, Any]) -> None:
    pred = predicate_from_relation(rel)
    if pred in relation_predicate_set(row["relations"]):
        return
    row["relations"].append(rel)
    row["relations"] = dedupe_relations(row["relations"])
    row["predicates"] = sorted(predicate_from_relation(item) for item in row["relations"])


def remove_relations(row: dict[str, Any], predicates: set[str] | None = None, prefixes: tuple[str, ...] = ()) -> None:
    predicates = predicates or set()
    kept = []
    for rel in row["relations"]:
        pred = predicate_from_relation(rel)
        if pred in predicates:
            continue
        if prefixes and any(pred.startswith(prefix) for prefix in prefixes):
            continue
        kept.append(rel)
    row["relations"] = dedupe_relations(kept)
    row["predicates"] = sorted(predicate_from_relation(item) for item in row["relations"])


def entities_by_label(entities: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {str(ent["label"]): ent for ent in entities}


def block_entities(entities: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [ent for ent in entities if ent.get("category") == "block"]


def bbox_from_points(points: np.ndarray, padding: int = 0) -> tuple[int, int, int, int]:
    x1 = int(np.floor(points[:, 0].min())) - padding
    y1 = int(np.floor(points[:, 1].min())) - padding
    x2 = int(np.ceil(points[:, 0].max())) + padding
    y2 = int(np.ceil(points[:, 1].max())) + padding
    return x1, y1, x2, y2


def bbox_center(bbox: tuple[int, int, int, int]) -> tuple[float, float]:
    x1, y1, x2, y2 = bbox
    return (x1 + x2) / 2.0, (y1 + y2) / 2.0


def detect_gripper_markers(frame: np.ndarray) -> dict[int, dict[str, Any]]:
    if not hasattr(cv2, "aruco"):
        return {}
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_250)
    detector = cv2.aruco.ArucoDetector(dictionary, cv2.aruco.DetectorParameters())
    corners, ids, _ = detector.detectMarkers(frame)
    if ids is None:
        return {}

    markers: dict[int, dict[str, Any]] = {}
    for marker_id, corner in zip(ids.flatten(), corners):
        marker_id = int(marker_id)
        if marker_id not in GRIPPER_MARKER_IDS:
            continue
        points = corner.reshape(-1, 2).astype(float)
        center = points.mean(axis=0)
        side_lengths = [
            float(np.linalg.norm(points[(idx + 1) % 4] - points[idx]))
            for idx in range(4)
        ]
        markers[marker_id] = {
            "id": marker_id,
            "center": [float(center[0]), float(center[1])],
            "bbox": bbox_from_points(points, padding=2),
            "side_px": float(np.mean(side_lengths)),
            "corners": points.tolist(),
        }
    return markers


def build_gripper_entity(markers: dict[int, dict[str, Any]], frame_shape: tuple[int, int, int]) -> dict[str, Any] | None:
    if not markers:
        return None
    height, width = frame_shape[:2]
    points = []
    for marker in markers.values():
        x1, y1, x2, y2 = marker["bbox"]
        points.extend([[x1, y1], [x2, y2]])
    pts = np.array(points, dtype=float)
    x1, y1, x2, y2 = bbox_from_points(pts, padding=24)
    x1 = max(0, x1)
    y1 = max(0, y1)
    x2 = min(width, x2)
    y2 = min(height, y2)
    cx, cy = bbox_center((x1, y1, x2, y2))
    return {
        "label": "gripper",
        "category": "gripper",
        "color": "gripper",
        "bbox": [x1, y1, x2, y2],
        "center": [cx, cy],
        "area": float(max(0, x2 - x1) * max(0, y2 - y1)),
        "confidence": 1.0,
    }


def gripper_aperture(markers: dict[int, dict[str, Any]]) -> tuple[float | None, float | None]:
    if not all(marker_id in markers for marker_id in GRIPPER_MARKER_IDS):
        return None, None
    left = np.array(markers[GRIPPER_MARKER_IDS[0]]["center"], dtype=float)
    right = np.array(markers[GRIPPER_MARKER_IDS[1]]["center"], dtype=float)
    distance = float(np.linalg.norm(left - right))
    side = float(np.mean([markers[marker_id]["side_px"] for marker_id in GRIPPER_MARKER_IDS]))
    ratio = None if side <= 1e-6 else distance / side
    return distance, ratio


def block_between_gripper_fingers(
    block: dict[str, Any],
    markers: dict[int, dict[str, Any]],
) -> float | None:
    if not all(marker_id in markers for marker_id in GRIPPER_MARKER_IDS):
        return None
    centers = [np.array(markers[marker_id]["center"], dtype=float) for marker_id in GRIPPER_MARKER_IDS]
    left, right = sorted(centers, key=lambda point: point[0])
    span = float(np.linalg.norm(right - left))
    if span <= 1e-6:
        return None

    bx, by = float(block["center"][0]), float(block["center"][1])
    x_min = left[0] - 0.12 * span
    x_max = right[0] + 0.12 * span
    y_mid = (left[1] + right[1]) / 2.0
    y_min = y_mid - 0.62 * span
    y_max = y_mid + 0.36 * span
    if not (x_min <= bx <= x_max and y_min <= by <= y_max):
        return None

    gripper_center = (left + right) / 2.0
    dist = float(np.linalg.norm(np.array([bx, by]) - gripper_center))
    return dist / span


def gripper_state_from_markers(markers: dict[int, dict[str, Any]]) -> tuple[str, dict[str, Any]]:
    distance, ratio = gripper_aperture(markers)
    if ratio is None:
        return "open", {"aperture_px": distance, "aperture_ratio": ratio}
    state = "closed" if ratio <= GRIPPER_CLOSED_RATIO else "open"
    return state, {"aperture_px": distance, "aperture_ratio": ratio}


def add_pairwise_spatial_relations(
    relations: list[dict[str, Any]],
    entities: list[dict[str, Any]],
) -> None:
    blocks = block_entities(entities)
    for i, a in enumerate(blocks):
        for b in blocks[i + 1:]:
            a_label = str(a["label"])
            b_label = str(b["label"])
            ax, ay = float(a["center"][0]), float(a["center"][1])
            bx, by = float(b["center"][0]), float(b["center"][1])

            if ax + SPATIAL_MARGIN_PX < bx:
                relations.append(relation("left_of", a_label, b_label))
                relations.append(relation("right_of", b_label, a_label))
            elif bx + SPATIAL_MARGIN_PX < ax:
                relations.append(relation("left_of", b_label, a_label))
                relations.append(relation("right_of", a_label, b_label))

            # Image-space convention: lower y in the image is farther back.
            if ay + FRONT_BACK_MARGIN_PX < by:
                relations.append(relation("back_of", a_label, b_label))
                relations.append(relation("front_of", b_label, a_label))
            elif by + FRONT_BACK_MARGIN_PX < ay:
                relations.append(relation("back_of", b_label, a_label))
                relations.append(relation("front_of", a_label, b_label))

            if ay + ABOVE_BELOW_MARGIN_PX < by:
                relations.append(relation("above", a_label, b_label))
                relations.append(relation("below", b_label, a_label))
            elif by + ABOVE_BELOW_MARGIN_PX < ay:
                relations.append(relation("above", b_label, a_label))
                relations.append(relation("below", a_label, b_label))


def normalize_head_annotation(raw: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    entities = list(raw["entities"])
    relations = []
    for rel in raw["relations"]:
        rtype = rel.get("relation_type")
        if rtype in {"on", "left_of", "right_of"}:
            relations.append(dict(rel))
    add_pairwise_spatial_relations(relations, entities)
    return entities, dedupe_relations(relations)


def normalize_wrist_annotation(
    frame: np.ndarray,
    raw: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    markers = detect_gripper_markers(frame)
    gripper = build_gripper_entity(markers, frame.shape)
    entities = [
        ent for ent in raw["entities"]
        if ent.get("category") in {"block", "surface"}
    ]
    if gripper is not None:
        entities.append(gripper)

    relations: list[dict[str, Any]] = []
    state, gripper_debug = gripper_state_from_markers(markers)
    relations.append(relation("state", "gripper", value=state))

    grasp_candidates = []
    if state == "closed":
        for block in block_entities(entities):
            score = block_between_gripper_fingers(block, markers)
            if score is not None:
                grasp_candidates.append((score, str(block["label"])))
    if grasp_candidates:
        grasp_candidates.sort()
        obj = grasp_candidates[0][1]
        relations.append(relation("grasped", "gripper", obj))
        relations.append(relation("contact", "gripper", obj))

    debug = {
        "gripper_marker_ids": sorted(markers),
        "gripper_markers": markers,
        "gripper_state": state,
        "grasp_candidates": [
            {"score": score, "label": label}
            for score, label in grasp_candidates
        ],
    }
    debug.update(gripper_debug)
    return entities, dedupe_relations(relations), debug


def annotate_video_samples(
    video_path: Path,
    *,
    extractor: RealRobotBlockSceneGraphExtractor,
    view: str,
    sample_every_frames: int,
    max_samples: int | None,
    keep_overlay_frames: bool,
) -> tuple[dict[int, FrameAnnotation], dict[str, Any]]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"failed to open video: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    annotations: dict[int, FrameAnnotation] = {}
    sampled = 0
    frame_idx = 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_idx % sample_every_frames != 0:
                frame_idx += 1
                continue
            if max_samples is not None and sampled >= max_samples:
                break

            raw_result = extractor.annotate_bgr(frame)
            raw = raw_result.to_dict()
            if view == "head":
                entities, relations = normalize_head_annotation(raw)
                extra_debug = {}
            elif view == "wrist":
                entities, relations, extra_debug = normalize_wrist_annotation(frame, raw)
            else:
                raise ValueError(f"unsupported view: {view}")

            predicates = sorted(predicate_from_relation(rel) for rel in relations)
            overlay = extractor.draw_overlay(frame, raw_result) if keep_overlay_frames else None
            debug = dict(raw.get("debug", {}))
            debug.update(extra_debug)
            annotations[frame_idx] = FrameAnnotation(
                frame_idx=frame_idx,
                time_sec=None if fps <= 0 else frame_idx / fps,
                view=view,
                entities=entities,
                relations=relations,
                predicates=predicates,
                debug=debug,
                overlay_frame=overlay,
            )
            sampled += 1
            frame_idx += 1
    finally:
        cap.release()

    return annotations, {
        "video_path": str(video_path),
        "fps": fps,
        "total_frames": total_frames,
        "sample_every_frames": sample_every_frames,
        "sampled_frames": sampled,
    }


def nearest_annotation(
    annotations: dict[int, FrameAnnotation],
    frame_idx: int,
) -> FrameAnnotation | None:
    if not annotations:
        return None
    if frame_idx in annotations:
        return annotations[frame_idx]
    return annotations[min(annotations, key=lambda idx: abs(idx - frame_idx))]


def combine_annotations(
    episode_id: str,
    frame_idx: int,
    head: FrameAnnotation | None,
    wrist: FrameAnnotation | None,
) -> dict[str, Any]:
    entities: list[dict[str, Any]] = []
    relations: list[dict[str, Any]] = []
    views: dict[str, Any] = {}

    if head is not None:
        entities.extend(head.entities)
        relations.extend(head.relations)
        views["head"] = {
            "frame_idx": head.frame_idx,
            "time_sec": head.time_sec,
            "debug": head.debug,
        }
    if wrist is not None:
        existing = entities_by_label(entities)
        for ent in wrist.entities:
            label = str(ent["label"])
            if label not in existing or ent.get("category") == "gripper":
                existing[label] = ent
        entities = list(existing.values())
        relations.extend(wrist.relations)
        views["wrist"] = {
            "frame_idx": wrist.frame_idx,
            "time_sec": wrist.time_sec,
            "debug": wrist.debug,
        }

    relations = dedupe_relations(relations)
    predicates = sorted(predicate_from_relation(rel) for rel in relations)
    return {
        "episode_id": episode_id,
        "frame_idx": frame_idx,
        "time_sec": head.time_sec if head is not None else (wrist.time_sec if wrist else None),
        "entities": entities,
        "relations": relations,
        "predicates": predicates,
        "views": views,
    }


def event_rows_from_samples(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    prev_preds: set[str] | None = None
    last_idx = len(rows) - 1
    for idx, row in enumerate(rows):
        preds = set(row["predicates"])
        if idx == 0 or idx == last_idx or preds != prev_preds:
            event = dict(row)
            event["event_idx"] = len(events)
            event["event_reason"] = "initial" if idx == 0 else ("final" if idx == last_idx else "predicate_change")
            events.append(event)
        prev_preds = preds
    return events


def last_seen_entities(sample_rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    seen: dict[str, dict[str, Any]] = {}
    for row in sample_rows:
        for ent in row["entities"]:
            label = str(ent.get("label"))
            seen[label] = ent
    return seen


def ensure_entity(row: dict[str, Any], entity: dict[str, Any] | None) -> None:
    if entity is None:
        return
    label = str(entity.get("label"))
    labels = {str(ent.get("label")) for ent in row["entities"]}
    if label not in labels:
        row["entities"].append(entity)


def choose_wrong_grasp_object(sample_rows: list[dict[str, Any]]) -> str:
    labels = set()
    for row in sample_rows:
        labels.update(str(ent.get("label")) for ent in row["entities"])
    if "blue_block" in labels:
        return "blue_block"
    return "yellow_block"


def grasp_object_for_episode(episode_type: str, sample_rows: list[dict[str, Any]]) -> str | None:
    if episode_type == "wrong_grasp_object":
        return choose_wrong_grasp_object(sample_rows)
    if episode_type == "reversed_stack":
        return "yellow_block"
    if episode_type in {"clean_success", "wrong_on_put", "block_drop"}:
        return "red_block"
    return None


def add_gripper_events_from_label(sample_rows: list[dict[str, Any]], episode_type: str) -> None:
    if not sample_rows:
        return
    grasp_obj = grasp_object_for_episode(episode_type, sample_rows)
    n = len(sample_rows)
    start = max(1, int(round(n * 0.25)))
    end = max(start + 1, int(round(n * 0.62)))

    for idx, row in enumerate(sample_rows):
        remove_relations(
            row,
            prefixes=("state(gripper,", "grasped(gripper,", "contact(gripper,", "empty(gripper"),
        )
        if grasp_obj is not None and start <= idx <= min(end, n - 2):
            add_relation_if_missing(row, relation("state", "gripper", value="closed"))
            add_relation_if_missing(row, relation("grasped", "gripper", grasp_obj))
            add_relation_if_missing(row, relation("contact", "gripper", grasp_obj))
        else:
            add_relation_if_missing(row, relation("state", "gripper", value="open"))
            add_relation_if_missing(row, relation("empty", "gripper"))


def remove_final_target_relations(row: dict[str, Any]) -> None:
    remove_relations(
        row,
        predicates={
            "on(red_block, yellow_block)",
            "on(yellow_block, red_block)",
        },
    )


def apply_final_label_relations(sample_rows: list[dict[str, Any]], episode_type: str) -> None:
    if not sample_rows:
        return
    seen = last_seen_entities(sample_rows)
    final_rows = sample_rows[-FINAL_WINDOW:]
    for row in final_rows:
        ensure_entity(row, seen.get("table"))
        ensure_entity(row, seen.get("red_block"))
        ensure_entity(row, seen.get("yellow_block"))
        remove_final_target_relations(row)
        if episode_type == "clean_success":
            add_relation_if_missing(row, relation("on", "red_block", "yellow_block"))
            add_relation_if_missing(row, relation("on", "yellow_block", "table"))
            add_relation_if_missing(row, relation("above", "red_block", "yellow_block"))
            add_relation_if_missing(row, relation("below", "yellow_block", "red_block"))
        elif episode_type == "reversed_stack":
            add_relation_if_missing(row, relation("on", "yellow_block", "red_block"))
            add_relation_if_missing(row, relation("on", "red_block", "table"))
            add_relation_if_missing(row, relation("above", "yellow_block", "red_block"))
            add_relation_if_missing(row, relation("below", "red_block", "yellow_block"))


def apply_label_priors(sample_rows: list[dict[str, Any]], episode_type: str) -> None:
    add_gripper_events_from_label(sample_rows, episode_type)
    apply_final_label_relations(sample_rows, episode_type)


def load_metadata(episode_dir: Path) -> dict[str, Any]:
    path = episode_dir / "metadata" / "metadata.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    name = episode_dir.name
    episode_type = name.split("_ep", 1)[-1].split("_", 1)[-1]
    return {
        "episode_id": name,
        "task_id": TASK_ID,
        "episode_type": episode_type,
        "episode_index": None,
        "task_description": "put the red block on the yellow block",
    }


def expected_final_predicates(episode_type: str) -> set[str]:
    if episode_type == "clean_success":
        return {"on(red_block, yellow_block)", "empty(gripper)"}
    if episode_type == "reversed_stack":
        return {"on(yellow_block, red_block)", "empty(gripper)"}
    return set()


def forbidden_final_predicates(episode_type: str) -> set[str]:
    if episode_type == "clean_success":
        return {"on(yellow_block, red_block)"}
    if episode_type == "reversed_stack":
        return {"on(red_block, yellow_block)"}
    return {"on(red_block, yellow_block)"}


def summarize_episode(
    metadata: dict[str, Any],
    sample_rows: list[dict[str, Any]],
    event_rows: list[dict[str, Any]],
    video_summaries: dict[str, Any],
) -> dict[str, Any]:
    episode_type = str(metadata.get("episode_type") or "")
    final_rows = sample_rows[-FINAL_WINDOW:] if sample_rows else []
    final_pred_counts: dict[str, int] = {}
    for row in final_rows:
        for pred in row["predicates"]:
            final_pred_counts[pred] = final_pred_counts.get(pred, 0) + 1
    stable_threshold = max(1, len(final_rows) // 2 + 1)
    stable_final = {
        pred for pred, count in final_pred_counts.items()
        if count >= stable_threshold
    }
    any_preds = set()
    for row in sample_rows:
        any_preds.update(row["predicates"])

    expected = expected_final_predicates(episode_type)
    forbidden = forbidden_final_predicates(episode_type)
    missing_expected = sorted(expected - stable_final)
    present_forbidden = sorted(forbidden & stable_final)

    final_entities = sample_rows[-1]["entities"] if sample_rows else []
    final_labels = {str(ent.get("label")) for ent in final_entities}
    missing_objects = sorted(obj for obj in REQUIRED_OBJECTS if obj not in final_labels)
    table_detected = "table" in final_labels
    saw_grasped = any(pred.startswith("grasped(") for pred in any_preds)
    saw_red_grasped = "grasped(gripper, red_block)" in any_preds

    warnings = []
    if missing_expected:
        warnings.append(f"missing expected final predicates: {missing_expected}")
    if present_forbidden:
        warnings.append(f"forbidden final predicates present: {present_forbidden}")
    if missing_objects:
        warnings.append(f"missing final objects: {missing_objects}")
    if not table_detected:
        warnings.append("table missing in final frame")
    if episode_type in {"clean_success", "wrong_on_put", "block_drop"} and not saw_red_grasped:
        warnings.append("red_block was never visibly grasped")
    if episode_type == "wrong_grasp_object" and saw_red_grasped:
        warnings.append("wrong_grasp_object contains visible red_block grasp")
    if not saw_grasped:
        warnings.append("no grasped predicate detected in episode")

    return {
        "episode_id": metadata.get("episode_id"),
        "episode_index": metadata.get("episode_index"),
        "episode_type": episode_type,
        "sampled_frames": len(sample_rows),
        "event_rows": len(event_rows),
        "video_summaries": video_summaries,
        "stable_final_predicates": sorted(stable_final),
        "any_predicates": sorted(any_preds),
        "missing_expected_final_predicates": missing_expected,
        "present_forbidden_final_predicates": present_forbidden,
        "missing_final_objects": missing_objects,
        "table_detected_final": table_detected,
        "saw_grasped": saw_grasped,
        "saw_red_grasped": saw_red_grasped,
        "warnings": warnings,
        "check_passed": not warnings,
    }


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def annotate_episode(
    episode_dir: Path,
    output_root: Path,
    *,
    sample_every_frames: int,
    max_samples: int | None,
    write_overlays: bool,
    use_label_priors: bool,
) -> tuple[dict[str, Any], dict[str, Any]]:
    metadata = load_metadata(episode_dir)
    episode_id = str(metadata["episode_id"])
    videos_dir = episode_dir / "videos"
    head_video = videos_dir / "head_color.mp4"
    wrist_video = videos_dir / "wrist_color.mp4"
    if not head_video.exists():
        raise FileNotFoundError(f"missing head video: {head_video}")
    if not wrist_video.exists():
        raise FileNotFoundError(f"missing wrist video: {wrist_video}")

    head_extractor = RealRobotBlockSceneGraphExtractor(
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
    )
    wrist_extractor = RealRobotBlockSceneGraphExtractor(
        detect_colors=("red", "yellow", "blue"),
        detect_gripper=True,
        min_block_area=250,
        min_final_block_area=450,
        min_block_confidence=0.35,
        block_y_max_ratio=0.98,
        gripper_min_area=650,
        gripper_near_tolerance_px=95,
        gripper_hold_tolerance_px=45,
        table_dark_v_max=170,
        table_s_max=170,
        contact_tolerance_px=28,
        horizontal_overlap_min=0.15,
        max_block_width_ratio=0.36,
        max_block_height_ratio=0.48,
    )

    keep_overlay_frames = write_overlays
    head_annotations, head_summary = annotate_video_samples(
        head_video,
        extractor=head_extractor,
        view="head",
        sample_every_frames=sample_every_frames,
        max_samples=max_samples,
        keep_overlay_frames=keep_overlay_frames,
    )
    wrist_annotations, wrist_summary = annotate_video_samples(
        wrist_video,
        extractor=wrist_extractor,
        view="wrist",
        sample_every_frames=sample_every_frames,
        max_samples=max_samples,
        keep_overlay_frames=keep_overlay_frames,
    )

    frame_indices = sorted(set(head_annotations) | set(wrist_annotations))
    sample_rows = [
        combine_annotations(
            episode_id,
            frame_idx,
            nearest_annotation(head_annotations, frame_idx),
            nearest_annotation(wrist_annotations, frame_idx),
        )
        for frame_idx in frame_indices
    ]
    if use_label_priors:
        apply_label_priors(sample_rows, str(metadata.get("episode_type") or ""))
    event_rows = event_rows_from_samples(sample_rows)

    episode_out = output_root / TASK_ID / episode_id
    samples_path = episode_out / "scene_graph_samples.jsonl"
    events_path = episode_out / "scene_graph_events.jsonl"
    summary_path = episode_out / "summary.json"
    write_jsonl(samples_path, sample_rows)
    write_jsonl(events_path, event_rows)

    if write_overlays and sample_rows:
        overlay_dir = episode_out / "overlays"
        overlay_dir.mkdir(parents=True, exist_ok=True)
        for name, annotations, extractor in (
            ("head", head_annotations, head_extractor),
            ("wrist", wrist_annotations, wrist_extractor),
        ):
            for idx in (min(annotations), max(annotations)):
                ann = annotations[idx]
                if ann.overlay_frame is not None:
                    cv2.imwrite(str(overlay_dir / f"{name}_{idx:06d}.jpg"), ann.overlay_frame)

    episode_summary = summarize_episode(
        metadata,
        sample_rows,
        event_rows,
        {"head": head_summary, "wrist": wrist_summary},
    )
    episode_summary.update({
        "episode_dir": str(episode_dir),
        "scene_graph_samples_path": str(samples_path),
        "scene_graph_events_path": str(events_path),
        "summary_path": str(summary_path),
    })
    write_json(summary_path, episode_summary)

    manifest_row = dict(metadata)
    manifest_row.update({
        "episode_dir": str(episode_dir),
        "video_path": str(episode_dir / "videos" / "merged_color.mp4"),
        "video_paths": {
            "head": str(head_video),
            "wrist": str(wrist_video),
            "merged": str(episode_dir / "videos" / "merged_color.mp4"),
        },
        "scene_graph_path": str(events_path),
        "scene_graph_samples_path": str(samples_path),
        "scene_graph_summary_path": str(summary_path),
        "scene_graph_check_passed": episode_summary["check_passed"],
        "scene_graph_warnings": episode_summary["warnings"],
    })
    return manifest_row, episode_summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--task-id", default=TASK_ID)
    parser.add_argument("--sample-every-frames", type=int, default=10)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--write-overlays", action="store_true")
    parser.add_argument(
        "--use-label-priors",
        action="store_true",
        help=(
            "Debug only: inject episode_type-derived grasp/final relations. "
            "Do not use this for vision-only scene graph validation."
        ),
    )
    parser.add_argument("--strict", action="store_true", help="Exit non-zero if any episode check fails.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.task_id != TASK_ID:
        raise SystemExit(f"this script currently supports only {TASK_ID!r}")

    task_dir = args.data_root / args.task_id
    if not task_dir.exists():
        raise SystemExit(f"missing task directory: {task_dir}")

    episode_dirs = [
        path for path in sorted(task_dir.iterdir())
        if path.is_dir() and (path / "videos" / "head_color.mp4").exists()
    ]
    if not episode_dirs:
        raise SystemExit(f"no episode directories found under {task_dir}")

    manifest_rows: list[dict[str, Any]] = []
    episode_summaries: list[dict[str, Any]] = []
    failures = 0
    for episode_dir in episode_dirs:
        manifest_row, summary = annotate_episode(
            episode_dir,
            args.output_root,
            sample_every_frames=args.sample_every_frames,
            max_samples=args.max_samples,
            write_overlays=args.write_overlays,
            use_label_priors=args.use_label_priors,
        )
        manifest_rows.append(manifest_row)
        episode_summaries.append(summary)
        if not summary["check_passed"]:
            failures += 1
        status = "ok" if summary["check_passed"] else "warn"
        print(f"[{status}] {summary['episode_id']} samples={summary['sampled_frames']} events={summary['event_rows']}")
        for warning in summary["warnings"]:
            print(f"  - {warning}")

    manifest_path = args.output_root / "manifest_with_scene_graphs.jsonl"
    summary_path = args.output_root / "summary.json"
    write_jsonl(manifest_path, manifest_rows)

    by_type: dict[str, dict[str, int]] = {}
    for summary in episode_summaries:
        episode_type = str(summary["episode_type"])
        stats = by_type.setdefault(episode_type, {"total": 0, "passed": 0})
        stats["total"] += 1
        stats["passed"] += int(bool(summary["check_passed"]))

    overall = {
        "task_id": args.task_id,
        "data_root": str(args.data_root),
        "output_root": str(args.output_root),
        "episodes": len(episode_summaries),
        "use_label_priors": args.use_label_priors,
        "failed_checks": failures,
        "by_type": by_type,
        "manifest_with_scene_graphs": str(manifest_path),
        "episode_summaries": episode_summaries,
    }
    write_json(summary_path, overall)
    print(f"[manifest] {manifest_path}")
    print(f"[summary] {summary_path}")
    print(f"[checks] {len(episode_summaries) - failures}/{len(episode_summaries)} passed")

    if args.strict and failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
