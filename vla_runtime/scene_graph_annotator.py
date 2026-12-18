"""Extract object-centric scene graphs from LIBERO simulator state.

The output follows the relation dictionary schema consumed by the monitoring
pipeline:

    {
        "relation_type": str,           # e.g. "on", "grasped", "near", "inside", "open"
        "subject_label":  str,
        "object_label":   str | None,
        "object_label_1": str | None,
        "object_label_2": str | None,
        "object_value":   str | None,
    }

Example:
    from libero.libero.envs import OffScreenRenderEnv
    from vla_runtime.scene_graph_annotator import SceneGraphAnnotator

    env = OffScreenRenderEnv(**env_kwargs)
    obs = env.reset()
    annotator = SceneGraphAnnotator(env)
    relations = annotator.annotate()   # List[Dict]
"""

from __future__ import annotations
from typing import Dict, List, Optional, Tuple
import numpy as np


ON_XY_TOL         = 0.05  # Horizontal tolerance for support relations (m).
ON_Z_MIN          = -0.03  # Minimum vertical offset from the support top (m).
ON_Z_MAX          = 0.20  # Maximum vertical offset from the support top (m).
NEAR_DIST         = 0.05  # Horizontal threshold for near relations (m).
OPEN_JOINT_THRESH = 0.02  # Joint threshold for articulated open states.
GRIPPER_FULLY_CLOSED_GAP = 0.003
SURFACE_KEYWORDS  = ("table", "desk", "counter", "shelf", "floor")
CONTAINER_KEYWORDS = ("basket", "bowl", "caddy", "drawer", "cabinet",
                      "microwave", "pot", "pan", "box", "tray")
INSIDE_XY_DIST   = 0.12
INSIDE_Z_BELOW   = 0.05
INSIDE_Z_ABOVE   = 0.20
LEFT_FINGER_KEYS  = ("leftfinger", "finger_joint1_tip")
RIGHT_FINGER_KEYS = ("rightfinger", "finger_joint2_tip")


class SceneGraphAnnotator:
    """Construct predicate relations from LIBERO MuJoCo object states."""

    def __init__(self, env, object_names: Optional[List[str]] = None,
                 gripper_geom_prefixes: Tuple[str, ...] = ("gripper0", "finger"),
                 focus_objects: Optional[List[str]] = None):
        self.env = env
        self.inner = getattr(env, "env", env)
        self.sim = env.sim
        self.model = self.sim.model
        self.data = self.sim.data
        self.gripper_geom_prefixes = gripper_geom_prefixes

        obj_body_id = getattr(self.inner, "obj_body_id", None)
        if obj_body_id:
            self._object_body_ids = dict(obj_body_id)
            self.object_names = list(obj_body_id.keys())
        else:
            self.object_names = object_names or self._auto_discover_objects()
            self._object_body_ids = {
                name: self._safe_body_id(name) for name in self.object_names
            }
            self._object_body_ids = {
                k: v for k, v in self._object_body_ids.items() if v is not None
            }

        self._surface_names: set = set()
        for bid in range(self.model.nbody):
            name = self.model.body_id2name(bid) or ""
            if not name:
                continue
            low = name.lower()
            if not any(k in low for k in SURFACE_KEYWORDS):
                continue
            if low.endswith("_col") or "_collision" in low:
                continue
            if any(p in low for p in ("robot", "gripper", "mount", "link")):
                continue
            if name not in self._object_body_ids:
                self._object_body_ids[name] = bid
                self.object_names.append(name)
            self._surface_names.add(name)

        for name in list(self._object_body_ids.keys()):
            low = name.lower()
            if any(k in low for k in SURFACE_KEYWORDS) and not (
                low.endswith("_col") or "_collision" in low
                or any(p in low for p in ("robot", "gripper", "mount", "link"))
            ):
                self._surface_names.add(name)

        self._container_names: set = set()
        for name in list(self._object_body_ids.keys()):
            if name in self._surface_names:
                continue
            low = name.lower()
            if any(k in low for k in CONTAINER_KEYWORDS):
                self._container_names.add(name)

        if focus_objects is not None:
            keep = set(focus_objects) | self._surface_names
            missing = [n for n in focus_objects if n not in self._object_body_ids]
            if missing:
                print(
                    "[SceneGraphAnnotator] focus objects missing from "
                    f"obj_body_id: {missing}"
                )
            self._object_body_ids = {
                k: v for k, v in self._object_body_ids.items() if k in keep
            }
            self.object_names = list(self._object_body_ids.keys())
            self._container_names &= set(self._object_body_ids.keys())

        self._articulated_joints = self._auto_discover_articulated_joints()

        parents = [int(self.model.body_parentid[b]) for b in range(self.model.nbody)]
        children: Dict[int, List[int]] = {b: [] for b in range(self.model.nbody)}
        for b in range(1, self.model.nbody):
            children[parents[b]].append(b)
        self._descendants_cache: Dict[int, frozenset] = {}

        def _walk(bid: int) -> frozenset:
            if bid in self._descendants_cache:
                return self._descendants_cache[bid]
            result = {bid}
            for c in children[bid]:
                result |= _walk(c)
            fs = frozenset(result)
            self._descendants_cache[bid] = fs
            return fs
        for b in range(self.model.nbody):
            _walk(b)

        self._left_finger_bodies = self._collect_bodies_matching(LEFT_FINGER_KEYS)
        self._right_finger_bodies = self._collect_bodies_matching(RIGHT_FINGER_KEYS)
        self._finger_qpos_addrs: List[int] = []
        self._finger_qvel_addrs: List[int] = []
        for jn in self._all_joint_names():
            low = jn.lower()
            if "finger_joint" in low and "tip" not in low:
                addr = self.model.get_joint_qpos_addr(jn)
                if isinstance(addr, tuple):
                    addr = addr[0]
                self._finger_qpos_addrs.append(int(addr))
                try:
                    vaddr = self.model.get_joint_qvel_addr(jn)
                    if isinstance(vaddr, tuple):
                        vaddr = vaddr[0]
                    self._finger_qvel_addrs.append(int(vaddr))
                except Exception:
                    pass

        LEFT_FINGER_ROOT = -1
        RIGHT_FINGER_ROOT = -2
        self._LEFT_FINGER_ROOT = LEFT_FINGER_ROOT
        self._RIGHT_FINGER_ROOT = RIGHT_FINGER_ROOT
        self._body_to_root: Dict[int, int] = {}
        for root in self._object_body_ids.values():
            for b in self._descendants_cache[root]:
                self._body_to_root.setdefault(b, root)
        for b in self._left_finger_bodies:
            self._body_to_root[b] = LEFT_FINGER_ROOT
        for b in self._right_finger_bodies:
            self._body_to_root[b] = RIGHT_FINGER_ROOT

    def _collect_bodies_matching(self, keywords: Tuple[str, ...]) -> set:
        """Return bodies whose names match the keywords, including descendants."""
        result = set()
        for bid in range(self.model.nbody):
            n = (self.model.body_id2name(bid) or "").lower()
            if any(k in n for k in keywords):
                for d in self._descendant_bodies(bid):
                    result.add(d)
        return result

    # ------------------------------------------------------------------
    # ------------------------------------------------------------------
    def _auto_discover_objects(self) -> List[str]:
        names = []
        for attr in ("objects_dict", "fixtures_dict"):
            d = getattr(self.inner, attr, None)
            if d:
                names.extend(list(d.keys()))
        seen, uniq = set(), []
        for n in names:
            if n not in seen:
                seen.add(n)
                uniq.append(n)
        return uniq

    def _all_joint_names(self) -> List[str]:
        jn = getattr(self.model, "joint_names", None)
        if jn is not None:
            return list(jn)
        return [self.model.joint_id2name(i) for i in range(self.model.njnt)]

    def _auto_discover_articulated_joints(self) -> Dict[str, str]:
        """Map articulated objects to their door, drawer, or control joints."""
        result = {}
        keywords = ("hinge", "slide", "door", "drawer", "button", "knob", "handle")
        for obj_name in self.object_names:
            for jname in self._all_joint_names():
                if obj_name in jname and any(k in jname.lower() for k in keywords):
                    result[obj_name] = jname
                    break
            else:
                for jname in self._all_joint_names():
                    if obj_name in jname and not jname.endswith("_joint0"):
                        result[obj_name] = jname
                        break
        return result

    def _safe_body_id(self, name: str) -> Optional[int]:
        try:
            return self.model.body_name2id(name + "_main")
        except (KeyError, ValueError):
            pass
        try:
            return self.model.body_name2id(name)
        except (KeyError, ValueError):
            return None

    # ------------------------------------------------------------------
    # ------------------------------------------------------------------
    def _body_pos(self, bid: int) -> np.ndarray:
        return np.array(self.data.body_xpos[bid])

    def _descendant_bodies(self, root_bid: int):
        """Return the root body and all descendants as a frozen set."""
        cache = getattr(self, "_descendants_cache", None)
        if cache is not None and root_bid in cache:
            return cache[root_bid]
        result, stack = set(), [root_bid]
        while stack:
            b = stack.pop()
            if b in result:
                continue
            result.add(b)
            for i in range(self.model.nbody):
                if int(self.model.body_parentid[i]) == b and i != b:
                    stack.append(i)
        return frozenset(result)

    def _build_contact_index(self):
        """Aggregate contacts into a symmetric root-body adjacency map."""
        idx: Dict[int, set] = {}
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            b1 = int(self.model.geom_bodyid[c.geom1])
            b2 = int(self.model.geom_bodyid[c.geom2])
            r1 = self._body_to_root.get(b1)
            r2 = self._body_to_root.get(b2)
            if r1 is None or r2 is None or r1 == r2:
                continue
            idx.setdefault(r1, set()).add(r2)
            idx.setdefault(r2, set()).add(r1)
        return idx

    def _body_aabb(self, bid: int) -> Tuple[np.ndarray, np.ndarray]:
        """Approximate a body-tree world AABB from its MuJoCo geometries."""
        bodies = set(self._descendant_bodies(bid))
        geom_ids = [i for i in range(self.model.ngeom)
                    if int(self.model.geom_bodyid[i]) in bodies]
        if not geom_ids:
            p = self._body_pos(bid)
            return p - 1e-4, p + 1e-4
        mins, maxs = [], []
        for gid in geom_ids:
            pos = np.array(self.data.geom_xpos[gid])
            r = float(self.model.geom_rbound[gid])
            if r <= 0:
                r = float(np.max(self.model.geom_size[gid]))
            mins.append(pos - r)
            maxs.append(pos + r)
        return np.min(mins, axis=0), np.max(maxs, axis=0)

    # ------------------------------------------------------------------
    # ------------------------------------------------------------------
    def _top_z(self, bid: int) -> float:
        """Approximate the highest point of a body tree."""
        bodies = set(self._descendant_bodies(bid))
        best = -np.inf
        for gid in range(self.model.ngeom):
            if int(self.model.geom_bodyid[gid]) not in bodies:
                continue
            z = float(self.data.geom_xpos[gid][2])
            sz = float(self.model.geom_size[gid][2]) if self.model.geom_size[gid][2] > 0 else 0.0
            top = z + sz
            if top > best:
                best = top
        if not np.isfinite(best):
            best = float(self._body_pos(bid)[2])
        return best

    def _bottom_z(self, bid: int) -> float:
        """Approximate the lowest point of a body tree."""
        bodies = set(self._descendant_bodies(bid))
        best = np.inf
        for gid in range(self.model.ngeom):
            if int(self.model.geom_bodyid[gid]) not in bodies:
                continue
            z = float(self.data.geom_xpos[gid][2])
            sz = float(self.model.geom_size[gid][2]) if self.model.geom_size[gid][2] > 0 else 0.0
            bot = z - sz
            if bot < best:
                best = bot
        if not np.isfinite(best):
            best = float(self._body_pos(bid)[2])
        return best

    def _xy_dist(self, a_bid: int, b_bid: int) -> float:
        pa, pb = self._body_pos(a_bid), self._body_pos(b_bid)
        return float(np.linalg.norm(pa[:2] - pb[:2]))

    def _primitive_xy_aabb(self, bid: int) -> Optional[Tuple[float, float, float, float]]:
        """Return an XY AABB from primitive geometries, excluding mesh bounds."""
        MESH = 7  # mjGEOM_MESH
        bodies = set(self._descendant_bodies(bid))
        xs_min, xs_max, ys_min, ys_max = [], [], [], []
        for gid in range(self.model.ngeom):
            if int(self.model.geom_bodyid[gid]) not in bodies:
                continue
            if int(self.model.geom_type[gid]) == MESH:
                continue
            sz = self.model.geom_size[gid]
            if sz[0] <= 0 and sz[1] <= 0:
                continue
            pos = self.data.geom_xpos[gid]
            sx = float(sz[0]) if sz[0] > 0 else float(np.max(sz))
            sy = float(sz[1]) if sz[1] > 0 else sx
            xs_min.append(pos[0] - sx); xs_max.append(pos[0] + sx)
            ys_min.append(pos[1] - sy); ys_max.append(pos[1] + sy)
        if not xs_min:
            return None
        return min(xs_min), max(xs_max), min(ys_min), max(ys_max)

    def _is_on(self, a_bid: int, b_bid: int, contact_idx: Dict[int, set]) -> bool:
        """Test whether A contacts B and has a higher body-center position."""
        neighbors = contact_idx.get(a_bid)
        if not neighbors or b_bid not in neighbors:
            return False
        return float(self._body_pos(a_bid)[2]) > float(self._body_pos(b_bid)[2])

    def _is_near(self, a_bid: int, b_bid: int) -> bool:
        return self._xy_dist(a_bid, b_bid) < NEAR_DIST

    def _is_inside(self, a_bid: int, b_bid: int) -> bool:
        """Test containment using horizontal distance and vertical offsets."""
        apos = self._body_pos(a_bid)
        bpos = self._body_pos(b_bid)
        if self._xy_dist(a_bid, b_bid) > INSIDE_XY_DIST:
            return False
        dz = float(apos[2]) - float(bpos[2])
        return -INSIDE_Z_BELOW <= dz <= INSIDE_Z_ABOVE

    def _gripper_gap(self) -> float:
        """Approximate gripper opening as the sum of absolute finger positions."""
        total = 0.0
        for addr in self._finger_qpos_addrs:
            total += abs(float(self.data.qpos[addr]))
        return total

    def _gripper_state(self, any_grasped: bool) -> str:
        """Return a discrete gripper state from grasp evidence and finger gap."""
        if any_grasped:
            return "closed"
        if self._gripper_gap() < GRIPPER_FULLY_CLOSED_GAP:
            return "closed"
        return "open"

    def _is_grasped(self, obj_bid: int, contact_idx: Dict[int, set]) -> bool:
        """Test whether both gripper fingers contact the object body tree."""
        if not self._left_finger_bodies or not self._right_finger_bodies:
            return False
        neighbors = contact_idx.get(obj_bid)
        if not neighbors:
            return False
        return (self._LEFT_FINGER_ROOT in neighbors and
                self._RIGHT_FINGER_ROOT in neighbors)

    def _joint_open(self, joint_name: str) -> bool:
        qpos_addr = self.model.get_joint_qpos_addr(joint_name)
        if isinstance(qpos_addr, tuple):
            qpos_addr = qpos_addr[0]
        return float(self.data.qpos[qpos_addr]) > OPEN_JOINT_THRESH

    # ------------------------------------------------------------------
    # ------------------------------------------------------------------
    def annotate(self) -> List[Dict]:
        relations: List[Dict] = []
        obj_bids = self._object_body_ids
        surfaces = getattr(self, "_surface_names", set())

        contact_idx = self._build_contact_index()

        held_names: List[str] = []
        for name, bid in obj_bids.items():
            if name in surfaces:
                continue
            try:
                if self._is_grasped(bid, contact_idx):
                    held_names.append(name)
            except Exception:
                pass
        for name in held_names:
            relations.append({
                "relation_type": "grasped",
                "subject_label": "gripper",
                "object_label": name,
                "object_label_1": None,
                "object_label_2": None,
                "object_value": None,
            })

        # ---- state(gripper, open/closed) ----
        if self._finger_qpos_addrs:
            try:
                relations.append({
                    "relation_type": "state",
                    "subject_label": "gripper",
                    "object_label": None,
                    "object_label_1": None,
                    "object_label_2": None,
                    "object_value": self._gripper_state(any_grasped=bool(held_names)),
                })
            except Exception:
                pass

        containers = getattr(self, "_container_names", set())
        names = list(obj_bids.keys())
        for i, a in enumerate(names):
            if a in surfaces:
                continue  # Public-release note.
            for j, b in enumerate(names):
                if i == j:
                    continue
                if b in containers:
                    continue  # Public-release note.
                a_bid, b_bid = obj_bids[a], obj_bids[b]
                try:
                    if self._is_on(a_bid, b_bid, contact_idx):
                        relations.append({
                            "relation_type": "on",
                            "subject_label": a,
                            "object_label": b,
                            "object_label_1": None,
                            "object_label_2": None,
                            "object_value": None,
                        })
                except Exception:
                    pass

        non_surf = [n for n in names if n not in surfaces]
        for i, a in enumerate(non_surf):
            for j in range(i + 1, len(non_surf)):
                b = non_surf[j]
                try:
                    if self._is_near(obj_bids[a], obj_bids[b]):
                        relations.append({
                            "relation_type": "near",
                            "subject_label": None,
                            "object_label": None,
                            "object_label_1": a,
                            "object_label_2": b,
                            "object_value": None,
                        })
                except Exception:
                    pass

        # ---- inside(obj, container) ----
        containers = getattr(self, "_container_names", set())
        if containers:
            for a in names:
                if a in surfaces or a in containers:
                    continue
                for b in containers:
                    if a == b:
                        continue
                    try:
                        if self._is_inside(obj_bids[a], obj_bids[b]):
                            relations.append({
                                "relation_type": "inside",
                                "subject_label": a,
                                "object_label": b,
                                "object_label_1": None,
                                "object_label_2": None,
                                "object_value": None,
                            })
                    except Exception:
                        pass

        for obj_name, jname in self._articulated_joints.items():
            try:
                is_open = self._joint_open(jname)
                relations.append({
                    "relation_type": "state",
                    "subject_label": obj_name,
                    "object_label": None,
                    "object_label_1": None,
                    "object_label_2": None,
                    "object_value": "open" if is_open else "closed",
                })
            except Exception:
                pass

        # ---- contact(gripper, X) ----
        held_set = set(held_names)
        LFR = self._LEFT_FINGER_ROOT
        RFR = self._RIGHT_FINGER_ROOT
        for name, bid in obj_bids.items():
            if name in surfaces:
                continue
            if name in held_set:
                continue
            neighbors = contact_idx.get(bid, set())
            if LFR in neighbors or RFR in neighbors:
                relations.append({
                    "relation_type": "contact",
                    "subject_label": "gripper",
                    "object_label": name,
                    "object_label_1": None,
                    "object_label_2": None,
                    "object_value": None,
                })

        return relations


# ----------------------------------------------------------------------
# ----------------------------------------------------------------------
if __name__ == "__main__":
    import json
    try:
        from libero.libero import benchmark, get_libero_path
        from libero.libero.envs import OffScreenRenderEnv
    except ImportError:
        print("LIBERO is not installed; see the official setup instructions.")
        raise SystemExit(0)

    bench = benchmark.get_benchmark_dict()["libero_spatial"]()
    task = bench.get_task(0)
    task_bddl = task.bddl_file
    env = OffScreenRenderEnv(
        bddl_file_name=task_bddl,
        camera_heights=128,
        camera_widths=128,
    )
    env.reset()

    annotator = SceneGraphAnnotator(env)
    print(f"Discovered objects: {annotator.object_names}")
    print(f"Articulated joints: {annotator._articulated_joints}")
    relations = annotator.annotate()
    print(json.dumps(relations, indent=2, ensure_ascii=False))
    env.close()
