"""Image-based scene graph extraction for simple real-robot tabletop tasks.

This module is intentionally lightweight. It uses OpenCV color segmentation and
geometry rules to detect colored blocks and the tabletop, then emits predicates
that match the PlanSpec monitor's relation schema.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
import json

import cv2
import numpy as np


RELATION_KEYS = (
    "relation_type",
    "subject_label",
    "object_label",
    "object_label_1",
    "object_label_2",
    "object_value",
)


@dataclass
class Detection:
    label: str
    category: str
    color: str | None
    bbox: tuple[int, int, int, int]
    center: tuple[float, float]
    area: float
    confidence: float

    @property
    def x1(self) -> int:
        return self.bbox[0]

    @property
    def y1(self) -> int:
        return self.bbox[1]

    @property
    def x2(self) -> int:
        return self.bbox[2]

    @property
    def y2(self) -> int:
        return self.bbox[3]

    @property
    def width(self) -> int:
        return self.x2 - self.x1

    @property
    def height(self) -> int:
        return self.y2 - self.y1


@dataclass
class SceneGraphResult:
    image_size: tuple[int, int]
    entities: list[dict[str, Any]]
    relations: list[dict[str, Any]]
    predicates: list[str]
    debug: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _relation(relation_type: str, subject: str, obj: str | None = None,
              value: str | None = None) -> dict[str, Any]:
    return {
        "relation_type": relation_type,
        "subject_label": subject,
        "object_label": obj,
        "object_label_1": None,
        "object_label_2": None,
        "object_value": value,
    }


def _predicate(rel: dict[str, Any]) -> str:
    rtype = rel["relation_type"]
    subject = rel["subject_label"]
    obj = rel.get("object_label")
    value = rel.get("object_value")
    if obj is not None:
        return f"{rtype}({subject}, {obj})"
    if value is not None:
        return f"{rtype}({subject}, {value})"
    return f"{rtype}({subject})"


class RealRobotBlockSceneGraphExtractor:
    """Extract block/table scene graphs from RGB tabletop images.

    The current version assumes a fixed camera, a dark tabletop, and brightly
    colored foam or wooden cubes. Thresholds are deliberately exposed through
    constructor arguments so they can be tuned with a few real images.
    """

    COLOR_RANGES = {
        "red": [
            ((0, 55, 70), (12, 255, 255)),
            ((165, 45, 70), (179, 255, 255)),
        ],
        "yellow": [
            ((16, 45, 80), (42, 255, 255)),
        ],
        "green": [
            ((38, 35, 55), (88, 255, 255)),
        ],
        # The real blue cube is pale under the global camera. Keep saturation
        # bounded so dark tabletop reflections do not merge into one giant
        # blue component.
        "blue": [
            ((82, 25, 70), (125, 180, 255)),
        ],
        "purple": [
            ((132, 35, 45), (164, 255, 255)),
        ],
    }

    DRAW_COLORS = {
        "red": (0, 0, 255),
        "yellow": (0, 220, 255),
        "green": (0, 220, 0),
        "blue": (255, 80, 0),
        "purple": (200, 0, 200),
        "table": (180, 180, 180),
        "gripper": (255, 255, 0),
        "black": (255, 255, 0),
    }

    def __init__(
        self,
        *,
        detect_colors: tuple[str, ...] | None = None,
        detect_gripper: bool = True,
        min_block_area: int = 500,
        min_final_block_area: int = 800,
        min_block_confidence: float = 0.50,
        block_y_max_ratio: float = 0.74,
        gripper_min_area: int = 1200,
        gripper_near_tolerance_px: int = 70,
        gripper_hold_tolerance_px: int = 28,
        table_min_area_ratio: float = 0.08,
        table_dark_v_max: int = 145,
        table_s_max: int = 145,
        table_y_min_ratio: float = 0.25,
        table_row_coverage_min: float = 0.55,
        table_min_height_ratio: float = 0.10,
        contact_tolerance_px: int = 18,
        horizontal_overlap_min: float = 0.25,
        relation_x_margin_px: int = 18,
        max_block_width_ratio: float = 0.18,
        max_block_height_ratio: float = 0.22,
    ):
        self.detect_colors = detect_colors or ("red", "yellow", "blue")
        self.detect_gripper = detect_gripper
        self.min_block_area = min_block_area
        self.min_final_block_area = min_final_block_area
        self.min_block_confidence = min_block_confidence
        self.block_y_max_ratio = block_y_max_ratio
        self.gripper_min_area = gripper_min_area
        self.gripper_near_tolerance_px = gripper_near_tolerance_px
        self.gripper_hold_tolerance_px = gripper_hold_tolerance_px
        self.table_min_area_ratio = table_min_area_ratio
        self.table_dark_v_max = table_dark_v_max
        self.table_s_max = table_s_max
        self.table_y_min_ratio = table_y_min_ratio
        self.table_row_coverage_min = table_row_coverage_min
        self.table_min_height_ratio = table_min_height_ratio
        self.contact_tolerance_px = contact_tolerance_px
        self.horizontal_overlap_min = horizontal_overlap_min
        self.relation_x_margin_px = relation_x_margin_px
        self.max_block_width_ratio = max_block_width_ratio
        self.max_block_height_ratio = max_block_height_ratio

    def annotate_path(self, image_path: str | Path) -> SceneGraphResult:
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"failed to read image: {image_path}")
        return self.annotate_bgr(image)

    def annotate_bgr(self, image_bgr: np.ndarray) -> SceneGraphResult:
        if image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
            raise ValueError("expected a BGR image with shape HxWx3")

        height, width = image_bgr.shape[:2]
        hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)

        table = self._detect_table(hsv, image_bgr.shape[:2])
        blocks = self._detect_blocks(hsv, table, image_bgr.shape[:2])
        gripper = self._detect_gripper(hsv, table, image_bgr.shape[:2])
        relations = self._build_relations(blocks, table, gripper, image_bgr.shape[:2])

        entities: list[dict[str, Any]] = []
        if table is not None:
            entities.append(asdict(table))
        if gripper is not None:
            entities.append(asdict(gripper))
        entities.extend(asdict(det) for det in blocks)

        predicates = [_predicate(rel) for rel in relations]
        debug = {
            "num_blocks": len(blocks),
            "gripper_detected": gripper is not None,
            "table_detected": table is not None,
            "table_top_y": table.y1 if table is not None else None,
            "color_thresholds": list(self.detect_colors),
            "min_block_area": self.min_block_area,
            "min_final_block_area": self.min_final_block_area,
            "min_block_confidence": self.min_block_confidence,
            "block_y_max_ratio": self.block_y_max_ratio,
        }
        return SceneGraphResult(
            image_size=(width, height),
            entities=entities,
            relations=relations,
            predicates=predicates,
            debug=debug,
        )

    def _detect_table(
        self,
        hsv: np.ndarray,
        image_shape: tuple[int, int],
    ) -> Detection | None:
        height, width = image_shape
        s = hsv[:, :, 1]
        v = hsv[:, :, 2]
        y_grid = np.arange(height, dtype=np.int32)[:, None]
        y_mask = y_grid >= int(height * self.table_y_min_ratio)
        neutral_dark = (v <= self.table_dark_v_max) & (s <= self.table_s_max)
        mask = (neutral_dark & y_mask).astype(np.uint8) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((17, 17), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))

        row_coverage = mask.mean(axis=1) / 255.0
        rows = np.where(row_coverage >= self.table_row_coverage_min)[0]
        min_height = int(height * self.table_min_height_ratio)
        best_interval: tuple[int, int] | None = None
        if rows.size:
            start = prev = int(rows[0])
            intervals: list[tuple[int, int]] = []
            for row in rows[1:]:
                row = int(row)
                if row == prev + 1:
                    prev = row
                    continue
                if prev - start + 1 >= min_height:
                    intervals.append((start, prev))
                start = prev = row
            if prev - start + 1 >= min_height:
                intervals.append((start, prev))

            if intervals:
                min_start = int(height * 0.37)
                lower_intervals = [item for item in intervals if item[0] >= min_start]
                if lower_intervals:
                    intervals = lower_intervals
                # Prefer the first broad tabletop band below the backdrop.
                intervals.sort(key=lambda item: (item[0], -(item[1] - item[0])))
                best_interval = intervals[0]

        if best_interval is not None:
            y1, y2 = best_interval
            band = mask[y1:y2 + 1, :]
            col_coverage = band.mean(axis=0) / 255.0
            cols = np.where(col_coverage >= 0.12)[0]
            if cols.size:
                x1 = int(cols[0])
                x2 = int(cols[-1]) + 1
            else:
                x1, x2 = 0, width
            area = float(cv2.countNonZero(mask[y1:y2 + 1, x1:x2]))
            return Detection(
                label="table",
                category="surface",
                color="dark",
                bbox=(x1, y1, x2, y2 + 1),
                center=((x1 + x2) / 2.0, (y1 + y2 + 1) / 2.0),
                area=area,
                confidence=min(1.0, area / max(float((y2 - y1 + 1) * max(1, x2 - x1)), 1.0)),
            )

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        min_area = float(height * width) * self.table_min_area_ratio
        best: tuple[float, tuple[int, int, int, int]] | None = None
        for contour in contours:
            area = float(cv2.contourArea(contour))
            if area < min_area:
                continue
            x, y, w, h = cv2.boundingRect(contour)
            if w < width * 0.35:
                continue
            if best is None or area > best[0]:
                best = (area, (x, y, x + w, y + h))

        if best is None:
            return None
        area, bbox = best
        x1, y1, x2, y2 = bbox
        return Detection(
            label="table",
            category="surface",
            color="dark",
            bbox=bbox,
            center=((x1 + x2) / 2.0, (y1 + y2) / 2.0),
            area=area,
            confidence=min(1.0, area / max(min_area, 1.0)),
        )

    def _detect_blocks(
        self,
        hsv: np.ndarray,
        table: Detection | None,
        image_shape: tuple[int, int],
    ) -> list[Detection]:
        height, width = image_shape
        detections: list[Detection] = []

        for color in self.detect_colors:
            ranges = self.COLOR_RANGES.get(color)
            if ranges is None:
                raise ValueError(f"unknown detect color: {color}")
            min_y = 0
            max_y = height
            min_x = 0
            max_x = width
            if table is not None:
                # Green is disabled by default because the real setup has a
                # green backdrop. If enabled for diagnostics, only search for
                # it on/under the table so the backdrop does not dominate.
                if color == "green":
                    min_y = table.y1
                else:
                    min_y = max(0, table.y1 - int(0.15 * height))
                    max_y = min(height, table.y2 + int(0.05 * height))
                    min_x = max(0, table.x1 - int(0.04 * width))
                    max_x = min(width, table.x2 + int(0.04 * width))
            roi_mask = np.zeros((height, width), dtype=np.uint8)
            roi_mask[min_y:max_y, min_x:max_x] = 255

            mask = np.zeros((height, width), dtype=np.uint8)
            for lower, upper in ranges:
                lower_arr = np.array(lower, dtype=np.uint8)
                upper_arr = np.array(upper, dtype=np.uint8)
                mask = cv2.bitwise_or(mask, cv2.inRange(hsv, lower_arr, upper_arr))
            mask = cv2.bitwise_and(mask, roi_mask)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))

            color_dets = self._contours_to_blocks(mask, color, image_shape, table)
            detections.extend(color_dets)

        detections = self._merge_same_color_fragments(detections)
        detections = self._deduplicate_blocks(detections)
        detections = [det for det in detections if det.area >= self.min_final_block_area]
        detections = self._select_best_per_color(detections)
        detections.sort(key=lambda det: (det.center[0], det.center[1]))

        color_counts: dict[str, int] = {}
        for det in detections:
            color = det.color or "object"
            color_counts[color] = color_counts.get(color, 0) + 1
            suffix = "" if color_counts[color] == 1 else f"_{color_counts[color]}"
            det.label = f"{color}_block{suffix}"

        return detections

    def _merge_same_color_fragments(self, detections: list[Detection]) -> list[Detection]:
        remaining = sorted(detections, key=lambda det: (det.color or "", det.x1, det.y1))
        merged: list[Detection] = []

        while remaining:
            base = remaining.pop(0)
            group = [base]
            changed = True
            while changed:
                changed = False
                keep: list[Detection] = []
                for det in remaining:
                    if det.color != base.color:
                        keep.append(det)
                        continue
                    if any(self._should_merge_color_fragments(det, prev) for prev in group):
                        group.append(det)
                        changed = True
                    else:
                        keep.append(det)
                remaining = keep

            if len(group) == 1:
                merged.append(base)
                continue

            x1 = min(det.x1 for det in group)
            y1 = min(det.y1 for det in group)
            x2 = max(det.x2 for det in group)
            y2 = max(det.y2 for det in group)
            area = sum(det.area for det in group)
            merged.append(Detection(
                label=f"{base.color}_block",
                category=base.category,
                color=base.color,
                bbox=(x1, y1, x2, y2),
                center=((x1 + x2) / 2.0, (y1 + y2) / 2.0),
                area=area,
                confidence=max(det.confidence for det in group),
            ))

        return merged

    def _should_merge_color_fragments(self, a: Detection, b: Detection) -> bool:
        overlap = self._horizontal_overlap(a.bbox, b.bbox)
        vertical_gap = self._vertical_gap(a.bbox, b.bbox)
        if overlap >= 0.25 and vertical_gap <= max(a.height, b.height) * 1.35:
            return True
        return self._bbox_gap(a.bbox, b.bbox) <= max(a.width, a.height, b.width, b.height) * 0.35

    def _detect_gripper(
        self,
        hsv: np.ndarray,
        table: Detection | None,
        image_shape: tuple[int, int],
    ) -> Detection | None:
        if not self.detect_gripper:
            return None

        height, width = image_shape
        s = hsv[:, :, 1]
        v = hsv[:, :, 2]
        y_grid = np.arange(height, dtype=np.int32)[:, None]

        if table is not None:
            y_min = max(0, table.y1 - int(0.16 * height))
        else:
            y_min = int(0.12 * height)
        y_max = int(0.92 * height)

        neutral_dark = (s <= 115) & (v <= 150) & (v >= 12)
        roi = (y_grid >= y_min) & (y_grid <= y_max)
        mask = (neutral_dark & roi).astype(np.uint8) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8))

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        candidates: list[tuple[float, Detection]] = []
        table_top = table.y1 if table is not None else int(0.35 * height)

        for contour in contours:
            area = float(cv2.contourArea(contour))
            if area < self.gripper_min_area:
                continue
            x, y, w, h = cv2.boundingRect(contour)
            if w <= 0 or h <= 0:
                continue
            if w > width * 0.75 or h > height * 0.65:
                continue
            if y > table_top + int(0.22 * height):
                continue

            bbox = (x, y, x + w, y + h)
            center = (x + w / 2.0, y + h / 2.0)
            det = Detection(
                label="gripper",
                category="gripper",
                color="gripper",
                bbox=bbox,
                center=center,
                area=area,
                confidence=min(1.0, area / max(float(w * h), 1.0)),
            )
            # Prefer compact components that start above the tabletop. This
            # suppresses the large dark tabletop/floor regions.
            above_table_bonus = max(0.0, float(table_top - y))
            compactness = area / max(float(w * h), 1.0)
            score = area + 4.0 * above_table_bonus + 600.0 * compactness
            candidates.append((score, det))

        if not candidates:
            return None
        candidates.sort(key=lambda item: item[0], reverse=True)
        return candidates[0][1]

    def _contours_to_blocks(
        self,
        mask: np.ndarray,
        color: str,
        image_shape: tuple[int, int],
        table: Detection | None,
    ) -> list[Detection]:
        height, width = image_shape
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        detections: list[Detection] = []
        max_block_width = max(24, int(width * self.max_block_width_ratio))
        max_block_height = max(24, int(height * self.max_block_height_ratio))
        for contour in contours:
            area = float(cv2.contourArea(contour))
            if area < self.min_block_area:
                continue
            x, y, w, h = cv2.boundingRect(contour)
            if w <= 0 or h <= 0:
                continue
            aspect = w / float(h)
            if aspect < 0.35 or aspect > 2.45:
                continue
            if w > max_block_width or h > max_block_height:
                continue
            if y + h > height * self.block_y_max_ratio:
                continue
            if table is not None:
                if x + w < table.x1 or x > table.x2:
                    continue
                if y + h > table.y2 + int(0.06 * height):
                    continue
                if y < table.y1 - int(0.22 * height):
                    continue
            confidence = min(1.0, area / max(float(w * h), 1.0))
            if confidence < self.min_block_confidence:
                continue
            bbox = (x, y, x + w, y + h)
            detections.append(Detection(
                label=f"{color}_block",
                category="block",
                color=color,
                bbox=bbox,
                center=(x + w / 2.0, y + h / 2.0),
                area=area,
                confidence=confidence,
            ))
        return detections

    def _deduplicate_blocks(self, detections: list[Detection]) -> list[Detection]:
        detections = sorted(detections, key=lambda det: det.area, reverse=True)
        kept: list[Detection] = []
        for det in detections:
            if any(self._bbox_iou(det.bbox, prev.bbox) > 0.45 for prev in kept):
                continue
            kept.append(det)
        return kept

    def _select_best_per_color(self, detections: list[Detection]) -> list[Detection]:
        by_color: dict[str, list[Detection]] = {}
        for det in detections:
            by_color.setdefault(det.color or "object", []).append(det)

        selected: list[Detection] = []
        for items in by_color.values():
            items.sort(key=self._block_candidate_score, reverse=True)
            selected.append(items[0])
        return selected

    @staticmethod
    def _block_candidate_score(det: Detection) -> float:
        aspect = det.width / max(float(det.height), 1.0)
        square_score = 1.0 / (1.0 + abs(np.log(max(aspect, 1e-3))))
        fill_score = det.confidence
        size_score = min(1.0, det.area / 1800.0)
        return 2.0 * square_score + 1.5 * fill_score + size_score

    def _build_relations(
        self,
        blocks: list[Detection],
        table: Detection | None,
        gripper: Detection | None,
        image_shape: tuple[int, int],
    ) -> list[dict[str, Any]]:
        relations: list[dict[str, Any]] = []
        supported_by_block: set[str] = set()

        for upper in blocks:
            for lower in blocks:
                if upper.label == lower.label:
                    continue
                if self._is_on(upper, lower):
                    relations.append(_relation("on", upper.label, lower.label))
                    supported_by_block.add(upper.label)

        if table is not None:
            for block in blocks:
                if block.label in supported_by_block:
                    continue
                if self._is_on_table(block, table):
                    relations.append(_relation("on", block.label, "table"))

        sorted_blocks = sorted(blocks, key=lambda det: det.center[0])
        for idx, left in enumerate(sorted_blocks):
            for right in sorted_blocks[idx + 1:]:
                if right.center[0] - left.center[0] < self.relation_x_margin_px:
                    continue
                relations.append(_relation("left_of", left.label, right.label))
                relations.append(_relation("right_of", right.label, left.label))
                if abs(left.center[1] - right.center[1]) <= max(left.height, right.height) * 0.55:
                    relations.append(_relation("same_row", left.label, right.label))

        if gripper is not None:
            for block in blocks:
                gap = self._bbox_gap(gripper.bbox, block.bbox)
                overlap = self._horizontal_overlap(gripper.bbox, block.bbox)
                vertical_gap = self._vertical_gap(gripper.bbox, block.bbox)
                if (
                    overlap >= 0.18
                    and vertical_gap <= self.gripper_hold_tolerance_px
                    and gap <= self.gripper_near_tolerance_px
                ):
                    relations.append(_relation("held_by_gripper", block.label))

        return relations

    def _is_on(self, upper: Detection, lower: Detection) -> bool:
        if upper.center[1] >= lower.center[1]:
            return False
        overlap = self._horizontal_overlap(upper.bbox, lower.bbox)
        if overlap >= self.horizontal_overlap_min and abs(upper.y2 - lower.y1) <= self.contact_tolerance_px:
            return True

        # When the top cube partially occludes the front face of the lower
        # cube, its visible bbox can extend below the lower bbox top. Use a
        # conservative center-based fallback for stacked blocks.
        center_gap = abs(upper.center[0] - lower.center[0])
        max_center_gap = max(upper.width, lower.width) * 0.70
        if center_gap > max_center_gap:
            return False
        if upper.y1 >= lower.y1:
            return False
        if upper.y2 > lower.center[1] + self.contact_tolerance_px:
            return False
        return True

    def _is_on_table(self, block: Detection, table: Detection) -> bool:
        center_x = block.center[0]
        if center_x < table.x1 or center_x > table.x2:
            return False
        # In perspective images, the cube bottom is well below the front edge of
        # the table region; requiring exact contact with table.y1 is too strict.
        return block.y2 >= table.y1 - self.contact_tolerance_px

    @staticmethod
    def _horizontal_overlap(a: tuple[int, int, int, int],
                            b: tuple[int, int, int, int]) -> float:
        ax1, _, ax2, _ = a
        bx1, _, bx2, _ = b
        inter = max(0, min(ax2, bx2) - max(ax1, bx1))
        denom = max(1, min(ax2 - ax1, bx2 - bx1))
        return inter / float(denom)

    @staticmethod
    def _vertical_gap(a: tuple[int, int, int, int],
                      b: tuple[int, int, int, int]) -> int:
        _, ay1, _, ay2 = a
        _, by1, _, by2 = b
        if ay2 < by1:
            return by1 - ay2
        if by2 < ay1:
            return ay1 - by2
        return 0

    @staticmethod
    def _bbox_gap(a: tuple[int, int, int, int],
                  b: tuple[int, int, int, int]) -> float:
        ax1, ay1, ax2, ay2 = a
        bx1, by1, bx2, by2 = b
        dx = max(bx1 - ax2, ax1 - bx2, 0)
        dy = max(by1 - ay2, ay1 - by2, 0)
        return float((dx * dx + dy * dy) ** 0.5)

    @staticmethod
    def _bbox_iou(a: tuple[int, int, int, int],
                  b: tuple[int, int, int, int]) -> float:
        ax1, ay1, ax2, ay2 = a
        bx1, by1, bx2, by2 = b
        ix1, iy1 = max(ax1, bx1), max(ay1, by1)
        ix2, iy2 = min(ax2, bx2), min(ay2, by2)
        inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
        a_area = max(0, ax2 - ax1) * max(0, ay2 - ay1)
        b_area = max(0, bx2 - bx1) * max(0, by2 - by1)
        denom = a_area + b_area - inter
        return 0.0 if denom <= 0 else inter / float(denom)

    def draw_overlay(self, image_bgr: np.ndarray, result: SceneGraphResult) -> np.ndarray:
        overlay = image_bgr.copy()
        for entity in result.entities:
            bbox = entity["bbox"]
            x1, y1, x2, y2 = [int(v) for v in bbox]
            color_name = entity.get("color") or "table"
            color = self.DRAW_COLORS.get(color_name, (255, 255, 255))
            label = entity["label"]
            cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 3)
            cv2.circle(overlay, (int(entity["center"][0]), int(entity["center"][1])), 4, color, -1)
            cv2.putText(
                overlay,
                label,
                (x1, max(20, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                color,
                2,
                cv2.LINE_AA,
            )

        predicates = [
            p for p in result.predicates
            if p.startswith("on(") or p.startswith("held_by_gripper(")
        ]
        for idx, pred in enumerate(predicates[:8]):
            cv2.putText(
                overlay,
                pred,
                (20, 30 + 28 * idx),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
        return overlay


def annotate_image_file(
    image_path: str | Path,
    output_json: str | Path | None = None,
    output_overlay: str | Path | None = None,
    *,
    extractor: RealRobotBlockSceneGraphExtractor | None = None,
) -> SceneGraphResult:
    extractor = extractor or RealRobotBlockSceneGraphExtractor()
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"failed to read image: {image_path}")
    result = extractor.annotate_bgr(image)

    if output_json is not None:
        out = Path(output_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result.to_dict(), indent=2, ensure_ascii=False))

    if output_overlay is not None:
        out = Path(output_overlay)
        out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out), extractor.draw_overlay(image, result))

    return result


def annotate_video_file(
    video_path: str | Path,
    output_jsonl: str | Path | None = None,
    output_overlay_dir: str | Path | None = None,
    *,
    extractor: RealRobotBlockSceneGraphExtractor | None = None,
    sample_every_frames: int = 15,
    max_frames: int | None = None,
) -> dict[str, Any]:
    extractor = extractor or RealRobotBlockSceneGraphExtractor()
    video_path = Path(video_path)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"failed to open video: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    sample_every_frames = max(1, int(sample_every_frames))

    jsonl_path = Path(output_jsonl) if output_jsonl is not None else None
    if jsonl_path is not None:
        jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        jsonl_path.write_text("", encoding="utf-8")

    overlay_dir = Path(output_overlay_dir) if output_overlay_dir is not None else None
    if overlay_dir is not None:
        overlay_dir.mkdir(parents=True, exist_ok=True)

    sampled = 0
    held_frames = 0
    frame_idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if max_frames is not None and frame_idx >= max_frames:
                break
            if frame_idx % sample_every_frames != 0:
                frame_idx += 1
                continue

            result = extractor.annotate_bgr(frame)
            predicates = result.predicates
            if any(pred.startswith("held_by_gripper(") for pred in predicates):
                held_frames += 1

            row = {
                "video_path": str(video_path),
                "frame_idx": frame_idx,
                "time_sec": None if fps <= 0 else frame_idx / fps,
                "scene_graph": result.to_dict(),
            }
            if jsonl_path is not None:
                with jsonl_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
            if overlay_dir is not None:
                overlay_path = overlay_dir / f"frame_{frame_idx:06d}.jpg"
                cv2.imwrite(str(overlay_path), extractor.draw_overlay(frame, result))

            sampled += 1
            frame_idx += 1
    finally:
        cap.release()

    return {
        "video_path": str(video_path),
        "fps": fps,
        "total_frames": total_frames,
        "sample_every_frames": sample_every_frames,
        "sampled_frames": sampled,
        "held_frames": held_frames,
        "output_jsonl": None if jsonl_path is None else str(jsonl_path),
        "output_overlay_dir": None if overlay_dir is None else str(overlay_dir),
    }
