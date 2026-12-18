from __future__ import annotations

import numpy as np

from vla_runtime.scene_graph_annotator import SceneGraphAnnotator


PLATE_LEFT_REGION_SITE = "plate_left_region"
PLATE_RIGHT_REGION_SITE = "plate_right_region"
REGION_MARGIN = np.array([0.012, 0.012, 0.10], dtype=float)


class Task04SceneGraphAnnotator(SceneGraphAnnotator):
    """Region-first plate placement annotator for the two-mug task.

    The base gripper contact heuristic can keep reporting grasped for a few
    frames after LIBERO already considers a mug placed. For task-level
    verification, the target plate region is stronger evidence than lingering
    gripper contact.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._left_region_site_id = self._resolve_site_id(PLATE_LEFT_REGION_SITE)
        self._right_region_site_id = self._resolve_site_id(PLATE_RIGHT_REGION_SITE)

    def _resolve_site_id(self, suffix: str) -> int | None:
        for site_id in range(self.model.nsite):
            name = self.model.site_id2name(site_id) or ""
            if name.endswith(suffix):
                return site_id
        return None

    def _site_contains_body_center(self, obj_name: str, site_id: int | None) -> bool:
        if site_id is None:
            return False
        obj_bid = self._object_body_ids.get(obj_name)
        if obj_bid is None:
            return False
        site_pos = np.array(self.data.site_xpos[site_id], dtype=float)
        site_rot = np.array(self.data.site_xmat[site_id], dtype=float).reshape(3, 3)
        site_size = np.array(self.model.site_size[site_id], dtype=float)
        local = site_rot.T @ (self._body_pos(obj_bid) - site_pos)
        return bool(np.all(np.abs(local) <= site_size + REGION_MARGIN))

    @staticmethod
    def _is_target_on_relation(rel: dict) -> bool:
        if rel["relation_type"] != "on":
            return False
        return (
            rel["subject_label"] == "porcelain_mug_1"
            and rel["object_label"] in {"plate_1", "plate_1_main"}
        ) or (
            rel["subject_label"] == "white_yellow_mug_1"
            and rel["object_label"] in {"plate_2", "plate_2_main"}
        )

    @staticmethod
    def _is_grasped_relation(rel: dict, obj_name: str) -> bool:
        return (
            rel["relation_type"] == "grasped"
            and rel["subject_label"] == "gripper"
            and rel["object_label"] == obj_name
        )

    @staticmethod
    def _on_relation(obj_name: str, plate_name: str) -> dict:
        return {
            "relation_type": "on",
            "subject_label": obj_name,
            "object_label": plate_name,
            "object_label_1": None,
            "object_label_2": None,
            "object_value": None,
        }

    def annotate(self):
        relations = [
            rel for rel in super().annotate()
            if not self._is_target_on_relation(rel)
        ]
        contact_idx = self._build_contact_index()
        for obj_name, plate_name, site_id in (
            ("porcelain_mug_1", "plate_1", self._left_region_site_id),
            ("white_yellow_mug_1", "plate_2", self._right_region_site_id),
        ):
            obj_bid = self._object_body_ids.get(obj_name)
            plate_bid = self._object_body_ids.get(plate_name)
            if obj_bid is None:
                continue

            placed_by_region = self._site_contains_body_center(obj_name, site_id)
            grasped = self._is_grasped(obj_bid, contact_idx)
            placed = placed_by_region
            if not placed and not grasped and plate_bid is not None:
                placed = (
                    self._is_near(obj_bid, plate_bid)
                    and float(self._body_pos(obj_bid)[2]) > float(self._body_pos(plate_bid)[2])
                )
            if placed:
                if placed_by_region:
                    relations = [
                        rel for rel in relations
                        if not self._is_grasped_relation(rel, obj_name)
                    ]
                relations.append(self._on_relation(obj_name, plate_name))
        return relations
