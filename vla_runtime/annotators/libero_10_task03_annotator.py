from __future__ import annotations

import numpy as np

from vla_runtime.scene_graph_annotator import OPEN_JOINT_THRESH
from vla_runtime.scene_graph_annotator import SceneGraphAnnotator


BOTTOM_REGION_SITE = "bottom_region"
BOTTOM_REGION_MARGIN = np.array([0.02, 0.02, 0.03], dtype=float)


class Task03SceneGraphAnnotator(SceneGraphAnnotator):
    """Task-specific annotator for the cabinet bottom-drawer task."""

    def __init__(self, env, **kwargs):
        super().__init__(env, **kwargs)
        self._bottom_region_site_id = self._resolve_site_id(BOTTOM_REGION_SITE)
        self._drawer_joint_name = self._resolve_joint_name("bottom_level")

    def _resolve_site_id(self, suffix: str) -> int | None:
        for site_id in range(self.model.nsite):
            name = self.model.site_id2name(site_id) or ""
            if name == suffix or name.endswith("_" + suffix):
                return site_id
        return None

    def _resolve_joint_name(self, suffix: str) -> str | None:
        for name in self._all_joint_names():
            if name == suffix or name.endswith("_" + suffix):
                return name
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
        return bool(np.all(np.abs(local) <= site_size + BOTTOM_REGION_MARGIN))

    def _drawer_open(self) -> bool | None:
        if self._drawer_joint_name is None:
            return None
        addr = self.model.get_joint_qpos_addr(self._drawer_joint_name)
        if isinstance(addr, tuple):
            addr = addr[0]
        return float(self.data.qpos[addr]) < -OPEN_JOINT_THRESH

    def annotate(self):
        relations = [
            rel for rel in super().annotate()
            if not (
                rel["relation_type"] == "inside"
                and rel["subject_label"] == "akita_black_bowl_1"
                and rel["object_label"] == "white_cabinet_1"
            )
            and not (
                rel["relation_type"] == "state"
                and rel["subject_label"] == "white_cabinet_1"
            )
        ]

        if self._site_contains_body_center("akita_black_bowl_1", self._bottom_region_site_id):
            relations.append({
                "relation_type": "inside",
                "subject_label": "akita_black_bowl_1",
                "object_label": "white_cabinet_1",
                "object_label_1": None,
                "object_label_2": None,
                "object_value": None,
            })

        drawer_open = self._drawer_open()
        if drawer_open is not None:
            relations.append({
                "relation_type": "state",
                "subject_label": "white_cabinet_1",
                "object_label": None,
                "object_label_1": None,
                "object_label_2": None,
                "object_value": "open" if drawer_open else "closed",
            })
        return relations
