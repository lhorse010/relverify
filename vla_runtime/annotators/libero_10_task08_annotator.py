from __future__ import annotations

import numpy as np

from vla_runtime.scene_graph_annotator import SceneGraphAnnotator


BURNER_SITE = "burner"
BURNER_RADIUS_MARGIN = 0.05
BURNER_Z_MIN = -0.03
BURNER_Z_MAX = 0.12


class Task08SceneGraphAnnotator(SceneGraphAnnotator):
    """Stable burner-region annotator for the two-moka-pot stove task."""

    def __init__(self, env, **kwargs):
        super().__init__(env, **kwargs)
        self._burner_site_id = self._resolve_site_id(BURNER_SITE)

    def _resolve_site_id(self, suffix: str) -> int | None:
        for site_id in range(self.model.nsite):
            name = self.model.site_id2name(site_id) or ""
            if name == suffix or name.endswith("_" + suffix):
                return site_id
        return None

    def _on_burner(self, obj_name: str) -> bool:
        if self._burner_site_id is None:
            return False
        obj_bid = self._object_body_ids.get(obj_name)
        if obj_bid is None:
            return False
        site_pos = np.array(self.data.site_xpos[self._burner_site_id], dtype=float)
        obj_pos = self._body_pos(obj_bid)
        radius = float(self.model.site_size[self._burner_site_id][0]) + BURNER_RADIUS_MARGIN
        xy_dist = float(np.linalg.norm(obj_pos[:2] - site_pos[:2]))
        if xy_dist > radius:
            return False
        dz = self._bottom_z(obj_bid) - float(site_pos[2])
        return BURNER_Z_MIN <= dz <= BURNER_Z_MAX

    def annotate(self):
        relations = [
            rel for rel in super().annotate()
            if not (
                rel["relation_type"] == "on"
                and rel["subject_label"] in {"moka_pot_1", "moka_pot_2"}
                and rel["object_label"] in {"flat_stove_1", "flat_stove_1_main"}
            )
        ]
        for obj_name in ("moka_pot_1", "moka_pot_2"):
            if self._on_burner(obj_name):
                relations.append({
                    "relation_type": "on",
                    "subject_label": obj_name,
                    "object_label": "flat_stove_1",
                    "object_label_1": None,
                    "object_label_2": None,
                    "object_value": None,
                })
        return relations
