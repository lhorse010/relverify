from __future__ import annotations

import numpy as np

from vla_runtime.scene_graph_annotator import SceneGraphAnnotator


BACK_REGION_SITE = "back_contain_region"
BACK_REGION_MARGIN = np.array([0.018, 0.018, 0.04], dtype=float)


class Task05SceneGraphAnnotator(SceneGraphAnnotator):
    """Task-specific annotator for the caddy back-compartment placement."""

    def __init__(self, env, **kwargs):
        super().__init__(env, **kwargs)
        self._back_region_site_id = self._resolve_site_id(BACK_REGION_SITE)

    def _resolve_site_id(self, suffix: str) -> int | None:
        for site_id in range(self.model.nsite):
            name = self.model.site_id2name(site_id) or ""
            if name == suffix or name.endswith("_" + suffix):
                return site_id
        return None

    def _inside_back_compartment(self, obj_name: str, container_name: str) -> bool:
        if self._back_region_site_id is None:
            return False
        obj_bid = self._object_body_ids.get(obj_name)
        if obj_bid is None or container_name not in self._object_body_ids:
            return False

        site_id = self._back_region_site_id
        site_pos = np.array(self.data.site_xpos[site_id], dtype=float)
        site_rot = np.array(self.data.site_xmat[site_id], dtype=float).reshape(3, 3)
        site_size = np.array(self.model.site_size[site_id], dtype=float)
        obj_pos = self._body_pos(obj_bid)
        local = site_rot.T @ (obj_pos - site_pos)
        return bool(np.all(np.abs(local) <= site_size + BACK_REGION_MARGIN))

    def annotate(self):
        relations = super().annotate()
        if self._inside_back_compartment("black_book_1", "desk_caddy_1"):
            facts = {
                (rel["relation_type"], rel["subject_label"], rel["object_label"], rel["object_value"])
                for rel in relations
            }
            fact = ("inside", "black_book_1", "desk_caddy_1", None)
            if fact not in facts:
                relations.append({
                    "relation_type": "inside",
                    "subject_label": "black_book_1",
                    "object_label": "desk_caddy_1",
                    "object_label_1": None,
                    "object_label_2": None,
                    "object_value": None,
                })
        return relations
