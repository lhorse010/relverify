from __future__ import annotations

import numpy as np

from vla_runtime.scene_graph_annotator import SceneGraphAnnotator


RIGHT_OF_Y_THRESH = 0.06
RIGHT_OF_X_TOL = 0.12
PLATE_LEFT_REGION_SITE = "plate_left_region"
PLATE_RIGHT_REGION_SITE = "plate_right_region"
REGION_MARGIN = np.array([0.02, 0.02, 0.10], dtype=float)
RIGHT_REGION_XY_MARGIN = np.array([0.01, 0.01], dtype=float)
TABLE_XY_MARGIN = np.array([0.02, 0.02], dtype=float)
RIGHT_REGION_Z_MIN = -0.02
RIGHT_REGION_Z_MAX = 0.05


class Task06SceneGraphAnnotator(SceneGraphAnnotator):
    """Region-first annotator for the mug-and-pudding right-of task.

    This mirrors the task04 robust placement policy: target region predicates
    are treated as stronger task-level evidence than transient gripper contact
    or support flicker near the end of a successful rollout.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._plate_region_site_id = self._resolve_site_id(PLATE_LEFT_REGION_SITE)
        self._right_region_site_id = self._resolve_site_id(PLATE_RIGHT_REGION_SITE)

    def _resolve_site_id(self, suffix: str) -> int | None:
        for site_id in range(self.model.nsite):
            name = self.model.site_id2name(site_id) or ""
            if name.endswith(suffix):
                return site_id
        return None

    def _site_local(self, obj_name: str, site_id: int | None) -> np.ndarray | None:
        if site_id is None:
            return None
        obj_bid = self._object_body_ids.get(obj_name)
        if obj_bid is None:
            return None
        site_pos = np.array(self.data.site_xpos[site_id], dtype=float)
        site_rot = np.array(self.data.site_xmat[site_id], dtype=float).reshape(3, 3)
        return site_rot.T @ (self._body_pos(obj_bid) - site_pos)

    def _footprint_half_extents(self, obj_name: str) -> np.ndarray | None:
        obj_bid = self._object_body_ids.get(obj_name)
        if obj_bid is None:
            return None
        aabb = self._primitive_xy_aabb(obj_bid)
        if aabb is None:
            return None
        xmin, xmax, ymin, ymax = aabb
        return np.array([(xmax - xmin) / 2.0, (ymax - ymin) / 2.0], dtype=float)

    def _footprint_overlaps_site_xy(self, obj_name: str, site_id: int | None) -> bool:
        local = self._site_local(obj_name, site_id)
        if local is None or site_id is None:
            return False
        half_extents = self._footprint_half_extents(obj_name)
        if half_extents is None:
            return False
        site_size = np.array(self.model.site_size[site_id], dtype=float)
        limits = site_size[:2] + half_extents + RIGHT_REGION_XY_MARGIN
        return bool(np.all(np.abs(local[:2]) <= limits))

    def _footprint_overlaps_body_xy(self, obj_name: str, support_name: str) -> bool:
        obj_bid = self._object_body_ids.get(obj_name)
        support_bid = self._object_body_ids.get(support_name)
        if obj_bid is None or support_bid is None:
            return False
        obj_aabb = self._primitive_xy_aabb(obj_bid)
        support_aabb = self._primitive_xy_aabb(support_bid)
        if obj_aabb is None or support_aabb is None:
            return False
        oxmin, oxmax, oymin, oymax = obj_aabb
        sxmin, sxmax, symin, symax = support_aabb
        return not (
            oxmax < sxmin - TABLE_XY_MARGIN[0]
            or oxmin > sxmax + TABLE_XY_MARGIN[0]
            or oymax < symin - TABLE_XY_MARGIN[1]
            or oymin > symax + TABLE_XY_MARGIN[1]
        )

    def _site_supported(self, obj_name: str, site_id: int | None) -> bool:
        obj_bid = self._object_body_ids.get(obj_name)
        if obj_bid is None or site_id is None:
            return False
        site_z = float(self.data.site_xpos[site_id][2])
        dz = self._bottom_z(obj_bid) - site_z
        return RIGHT_REGION_Z_MIN <= dz <= RIGHT_REGION_Z_MAX

    def _on_living_room_table(self, obj_name: str) -> bool:
        return (
            self._footprint_overlaps_body_xy(obj_name, "living_room_table")
            and self._site_supported(obj_name, self._right_region_site_id)
        )

    def _is_right_of(self, obj_name: str, plate_name: str) -> bool:
        obj_bid = self._object_body_ids.get(obj_name)
        plate_bid = self._object_body_ids.get(plate_name)
        if obj_bid is None or plate_bid is None:
            return False
        apos = self._body_pos(obj_bid)
        bpos = self._body_pos(plate_bid)
        if float(apos[1]) - float(bpos[1]) <= RIGHT_OF_Y_THRESH:
            return False
        if abs(float(apos[0]) - float(bpos[0])) >= RIGHT_OF_X_TOL:
            return False
        if not self._footprint_overlaps_site_xy(obj_name, self._right_region_site_id):
            return False
        return True

    def _site_contains_body_center(
        self,
        obj_name: str,
        site_id: int | None,
        margin: np.ndarray | None = None,
    ) -> bool:
        if site_id is None:
            return False
        obj_bid = self._object_body_ids.get(obj_name)
        if obj_bid is None:
            return False
        site_pos = np.array(self.data.site_xpos[site_id], dtype=float)
        site_rot = np.array(self.data.site_xmat[site_id], dtype=float).reshape(3, 3)
        site_size = np.array(self.model.site_size[site_id], dtype=float)
        use_margin = REGION_MARGIN if margin is None else margin
        local = site_rot.T @ (self._body_pos(obj_bid) - site_pos)
        return bool(np.all(np.abs(local) <= site_size + use_margin))

    @staticmethod
    def _is_target_on_relation(rel: dict) -> bool:
        if rel["relation_type"] != "on":
            return False
        return (
            rel["subject_label"] == "porcelain_mug_1"
            and rel["object_label"] in {"plate_1", "plate_1_main"}
        ) or (
            rel["subject_label"] == "chocolate_pudding_1"
            and rel["object_label"] in {"living_room_table", "living_room_table_tabletop"}
        )

    @staticmethod
    def _is_grasped_relation(rel: dict, obj_name: str) -> bool:
        return (
            rel["relation_type"] == "grasped"
            and rel["subject_label"] == "gripper"
            and rel["object_label"] == obj_name
        )

    @staticmethod
    def _relation(kind: str, subject: str, obj: str) -> dict:
        return {
            "relation_type": kind,
            "subject_label": subject,
            "object_label": obj,
            "object_label_1": None,
            "object_label_2": None,
            "object_value": None,
        }

    def annotate(self):
        relations = [
            rel for rel in super().annotate()
            if not self._is_target_on_relation(rel)
        ]
        obj_bids = self._object_body_ids
        contact_idx = self._build_contact_index()

        porcelain_bid = obj_bids.get("porcelain_mug_1")
        plate_bid = obj_bids.get("plate_1")
        if porcelain_bid is not None:
            placed_by_region = self._site_contains_body_center("porcelain_mug_1", self._plate_region_site_id)
            grasped = self._is_grasped(porcelain_bid, contact_idx)
            placed = placed_by_region
            if not placed and not grasped and plate_bid is not None:
                placed = (
                    self._is_near(porcelain_bid, plate_bid)
                    and float(self._body_pos(porcelain_bid)[2]) > float(self._body_pos(plate_bid)[2])
                )
            if placed:
                if placed_by_region:
                    relations = [
                        rel for rel in relations
                        if not self._is_grasped_relation(rel, "porcelain_mug_1")
                    ]
                relations.append(self._relation("on", "porcelain_mug_1", "plate_1"))

        pudding_bid = obj_bids.get("chocolate_pudding_1")
        if pudding_bid is not None and plate_bid is not None:
            right_of = self._is_right_of("chocolate_pudding_1", "plate_1")
            on_table = self._on_living_room_table("chocolate_pudding_1")
            if right_of:
                relations = [
                    rel for rel in relations
                    if not self._is_grasped_relation(rel, "chocolate_pudding_1")
                ]
                relations.append(self._relation("right_of", "chocolate_pudding_1", "plate_1"))
            if right_of or on_table:
                relations.append(self._relation("on", "chocolate_pudding_1", "living_room_table"))
        return relations
