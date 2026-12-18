"""Context-aware fault injection for OpenPI rollouts on LIBERO.

Faults are triggered at semantic interaction points instead of arbitrary step
indices. The four released fault types are premature gripper release, object
displacement, end-effector translation, and end-effector rotation. Multi-frame
action faults replace the policy action immediately before ``env.step``;
``shift_object`` applies a one-time simulator-state perturbation.
"""
from __future__ import annotations

import dataclasses
import logging
import random
from typing import Literal, Optional

import numpy as np

FaultType = Literal["gripper_release", "shift_object", "arm_translate", "arm_rotate"]

ALL_FAULT_TYPES: tuple[FaultType, ...] = (
    "gripper_release",
    "shift_object",
    "arm_translate",
    "arm_rotate",
)

# Object displacement range in meters.
DEFAULT_SHIFT_RANGE_M: tuple[float, float] = (0.04, 0.06)
# Initial lift used by end-effector translation and rotation faults.
DEFAULT_LIFT_M = 0.10
# Require a stable grasp before triggering a delayed gripper release.
GRASP_STABLE_REQUIRED = 3


@dataclasses.dataclass
class FaultScript:
    fault_type: FaultType
    duration: int
    # Gripper-release parameters.
    release_delay: int = 0
    release_open_frames: int = 0
    release_close_frames: int = 0
    # Shared arm-fault schedule: lift first, then translate or rotate.
    arm_lift_frames: int = 0
    arm_action_frames: int = 0
    # Unit XY direction for arm translation.
    arm_translate_dir: tuple[float, float] = (0.0, 0.0)
    # Rotation axis (0=drx, 1=dry, 2=drz) and sign.
    arm_rotate_axis: int = 0
    arm_rotate_sign: float = 1.0
    # Object-displacement parameters.
    shift_xy: tuple[float, float] = (0.0, 0.0)
    shift_distance: float = 0.0
    # Runtime metadata.
    triggered_step: Optional[int] = None
    grasped_at_step: Optional[int] = None
    shifted_object: Optional[str] = None
    env_mutation: Optional[dict] = None

    def to_dict(self) -> dict:
        return {
            "fault_type": self.fault_type,
            "duration": self.duration,
            "release_delay": self.release_delay,
            "release_open_frames": self.release_open_frames,
            "release_close_frames": self.release_close_frames,
            "arm_lift_frames": self.arm_lift_frames,
            "arm_action_frames": self.arm_action_frames,
            "arm_translate_dir": list(self.arm_translate_dir),
            "arm_rotate_axis": self.arm_rotate_axis,
            "arm_rotate_sign": self.arm_rotate_sign,
            "shift_xy": list(self.shift_xy),
            "shift_distance": self.shift_distance,
            "triggered_step": self.triggered_step,
            "grasped_at_step": self.grasped_at_step,
            "shifted_object": self.shifted_object,
            "env_mutation": self.env_mutation,
        }


def _sg_has_grasped(scene_graph: list) -> bool:
    if not scene_graph:
        return False
    for rel in scene_graph:
        if isinstance(rel, dict) and rel.get("relation_type") == "grasped":
            return True
    return False


class FaultInjector:
    def __init__(
        self,
        seed: int = 0,
        inject_prob: float = 0.5,
        enabled_types: tuple[FaultType, ...] = ALL_FAULT_TYPES,
        gripper_release_open_frames: int = 15,
        gripper_release_close_frames: int = 15,
        gripper_release_delay_range: tuple[int, int] = (5, 25),
        arm_lift_frames: int = 6,
        arm_action_frames: int = 8,
        arm_translate_magnitude: float = 0.7,
        arm_rotate_magnitude: float = 0.6,
        shift_range_m: tuple[float, float] = DEFAULT_SHIFT_RANGE_M,
        lift_magnitude_m: float = DEFAULT_LIFT_M,
    ) -> None:
        self.rng = random.Random(seed)
        self.inject_prob = inject_prob
        self.enabled_types = enabled_types
        self.gripper_release_open_frames = gripper_release_open_frames
        self.gripper_release_close_frames = gripper_release_close_frames
        self.gripper_release_delay_range = gripper_release_delay_range
        self.arm_lift_frames = arm_lift_frames
        self.arm_action_frames = arm_action_frames
        self.arm_translate_magnitude = arm_translate_magnitude
        self.arm_rotate_magnitude = arm_rotate_magnitude
        self.shift_range_m = shift_range_m
        self.lift_magnitude_m = lift_magnitude_m

        # per-episode state
        self.script: FaultScript | None = None
        self.env = None
        self.annotator = None
        self.prev_close_cmd: bool = False
        self.grasp_stable_count: int = 0
        self.triggered: bool = False
        self.active_frames_left: int = 0
        self.grasped_at_step: int | None = None
        self.disabled: bool = False

    # ------------------------------------------------------------------
    # Episode lifecycle
    # ------------------------------------------------------------------
    def begin_episode(
        self,
        episode_idx: int,
        env,
        annotator,
        forced_type: FaultType | None = None,
    ) -> FaultScript | None:
        """Start a new episode. If `forced_type` is set, always inject that
        type (skipping the random inject_prob gate); otherwise sample per the
        configured inject_prob + enabled_types."""
        self.env = env
        self.annotator = annotator
        self.prev_close_cmd = False
        self.grasp_stable_count = 0
        self.triggered = False
        self.active_frames_left = 0
        self.grasped_at_step = None
        self.disabled = False
        self.script = None

        if forced_type == "clean":
            # A forced clean episode never samples a fault.
            logging.info(f"[fault] ep {episode_idx}: clean (forced)")
            return None
        if forced_type is None:
            if self.rng.random() >= self.inject_prob:
                logging.info(f"[fault] ep {episode_idx}: clean (no injection)")
                return None
            fault_type: FaultType = self.rng.choice(self.enabled_types)
        else:
            fault_type = forced_type

        if fault_type == "gripper_release":
            delay = self.rng.randint(*self.gripper_release_delay_range)
            total = self.gripper_release_open_frames + self.gripper_release_close_frames
            script = FaultScript(
                fault_type=fault_type,
                duration=total,
                release_delay=delay,
                release_open_frames=self.gripper_release_open_frames,
                release_close_frames=self.gripper_release_close_frames,
            )
        elif fault_type == "arm_translate":
            theta = self.rng.uniform(0.0, 2.0 * np.pi)
            dir_xy = (float(np.cos(theta)), float(np.sin(theta)))
            total = self.arm_lift_frames + self.arm_action_frames
            script = FaultScript(
                fault_type=fault_type,
                duration=total,
                arm_lift_frames=self.arm_lift_frames,
                arm_action_frames=self.arm_action_frames,
                arm_translate_dir=dir_xy,
            )
        elif fault_type == "arm_rotate":
            axis = self.rng.choice([0, 1, 2])  # drx / dry / drz
            sign = self.rng.choice([-1.0, 1.0])
            total = self.arm_lift_frames + self.arm_action_frames
            script = FaultScript(
                fault_type=fault_type,
                duration=total,
                arm_lift_frames=self.arm_lift_frames,
                arm_action_frames=self.arm_action_frames,
                arm_rotate_axis=int(axis),
                arm_rotate_sign=float(sign),
            )
        elif fault_type == "shift_object":
            # Choose the direction at trigger time to avoid nearby objects.
            dist = self.rng.uniform(*self.shift_range_m)
            script = FaultScript(
                fault_type=fault_type,
                duration=1,
                shift_xy=(0.0, 0.0),
                shift_distance=float(dist),
            )
        else:
            raise ValueError(f"unknown fault type: {fault_type}")

        self.script = script
        logging.warning(f"[fault] ep {episode_idx}: scheduled {script.fault_type}")
        return script

    # ------------------------------------------------------------------
    # Called once per control step before env.step.
    # ------------------------------------------------------------------
    def on_step(
        self,
        vla_action: np.ndarray,
        scene_graph: list,
        eef_pos: np.ndarray,
        step_idx: int,
    ) -> np.ndarray:
        """Return the action that should be sent to the environment.

        Policy inference, annotation, and collection continue normally. During
        a multi-frame fault window, the policy output is replaced by the fault
        action. Object displacement is applied once through simulator state and
        leaves the current policy action unchanged.
        """
        a = np.asarray(vla_action, dtype=float).copy()
        if self.script is None or self.disabled:
            self.prev_close_cmd = bool(a[6] > 0.0)
            return a

        # Track gripper commands and stable grasp evidence.
        curr_close = bool(a[6] > 0.0)
        rising_edge = curr_close and not self.prev_close_cmd
        self.prev_close_cmd = curr_close

        if _sg_has_grasped(scene_graph):
            self.grasp_stable_count += 1
        else:
            self.grasp_stable_count = 0
        if (
            self.grasped_at_step is None
            and self.grasp_stable_count >= GRASP_STABLE_REQUIRED
        ):
            self.grasped_at_step = step_idx
            if self.script.fault_type == "gripper_release":
                self.script.grasped_at_step = step_idx
                logging.info(
                    f"[fault] stable grasp @ step {step_idx}, release fires in "
                    f"{self.script.release_delay} frames"
                )

        # Trigger the scheduled fault at its semantic interaction point.
        if not self.triggered:
            if self.script.fault_type == "gripper_release":
                if (
                    self.grasped_at_step is not None
                    and (step_idx - self.grasped_at_step) >= self.script.release_delay
                ):
                    self._fire_trigger(eef_pos, step_idx)
            else:
                # Trigger displacement and arm faults on a close-command edge.
                if rising_edge:
                    self._fire_trigger(eef_pos, step_idx)

        # Replace the policy action while an override window is active.
        if self.triggered and self.active_frames_left > 0:
            return self._next_override_action()
        return a

    def _next_override_action(self) -> np.ndarray:
        """Compute the override action for the current frame inside an active
        window. Shift_object never enters a window so this only handles the
        three action-level faults."""
        assert self.script is not None and self.active_frames_left > 0
        phase_idx = self.script.duration - self.active_frames_left  # 0-based
        a = np.zeros(7, dtype=float)
        if self.script.fault_type == "gripper_release":
            if phase_idx < self.script.release_open_frames:
                a[6] = -1.0  # open → drop
            else:
                a[6] = 1.0   # close after releasing the object
        elif self.script.fault_type == "arm_translate":
            # Keep the gripper open during the arm perturbation.
            a[6] = -1.0
            if phase_idx < self.script.arm_lift_frames:
                a[2] = 1.0  # lift
            else:
                a[0] = self.script.arm_translate_dir[0] * self.arm_translate_magnitude
                a[1] = self.script.arm_translate_dir[1] * self.arm_translate_magnitude
        elif self.script.fault_type == "arm_rotate":
            a[6] = -1.0
            if phase_idx < self.script.arm_lift_frames:
                a[2] = 1.0
            else:
                a[3 + self.script.arm_rotate_axis] = (
                    self.script.arm_rotate_sign * self.arm_rotate_magnitude
                )
        self.active_frames_left -= 1
        return a

    # ------------------------------------------------------------------
    def _fire_trigger(self, eef_pos: np.ndarray, step_idx: int) -> None:
        assert self.script is not None
        self.triggered = True
        self.active_frames_left = self.script.duration
        self.script.triggered_step = step_idx
        logging.warning(
            f"[fault] TRIGGER {self.script.fault_type} @ step {step_idx}"
        )
        if self.script.fault_type == "shift_object":
            name = self._perturb_nearest_object(eef_pos)
            self.script.shifted_object = name
            self.active_frames_left = 0  # one-time state perturbation

    def _perturb_nearest_object(self, eef_pos: np.ndarray) -> str | None:
        if self.env is None or self.annotator is None or self.script is None:
            return None
        sim = self.env.sim
        model = sim.model
        data = sim.data

        container_names = getattr(self.annotator, "_container_names", set())
        obj_body_ids: dict = getattr(self.annotator, "_object_body_ids", {})

        eef_xy = np.asarray(eef_pos, dtype=float)[:2]
        best_name: str | None = None
        best_bid: int = -1
        best_dist = float("inf")
        for name, bid in obj_body_ids.items():
            if name in container_names:
                continue
            try:
                pos = np.asarray(data.body_xpos[bid], dtype=float)
            except Exception:
                continue
            d = float(np.linalg.norm(pos[:2] - eef_xy))
            if d < best_dist:
                best_dist = d
                best_name = name
                best_bid = bid
        if best_name is None or best_bid < 0:
            logging.warning("[fault] perturb: no candidate object")
            return None

        jnt_adr = int(model.body_jntadr[best_bid])
        if jnt_adr < 0:
            logging.warning(f"[fault] perturb: {best_name} has no joint")
            return best_name
        qpos_adr = int(model.jnt_qposadr[jnt_adr])

        # Select a displacement direction that avoids nearby objects.
        orig_xy = np.asarray(data.body_xpos[best_bid], dtype=float)[:2]
        other_xys = []
        for name, bid in obj_body_ids.items():
            if bid == best_bid:
                continue
            try:
                other_xys.append(np.asarray(data.body_xpos[bid], dtype=float)[:2])
            except Exception:
                continue

        conflict_margin = 0.08
        chosen_dx, chosen_dy = 0.0, 0.0
        best_mind = -float("inf")
        dist = float(self.script.shift_distance)
        for _ in range(32):
            theta = self.rng.uniform(0.0, 2.0 * np.pi)
            cx = float(np.cos(theta) * dist)
            cy = float(np.sin(theta) * dist)
            new_xy = orig_xy + np.array([cx, cy])
            if not other_xys:
                chosen_dx, chosen_dy = cx, cy
                break
            mind = min(float(np.linalg.norm(new_xy - o)) for o in other_xys)
            if mind > conflict_margin:
                chosen_dx, chosen_dy = cx, cy
                break
            if mind > best_mind:
                best_mind = mind
                chosen_dx, chosen_dy = cx, cy
        self.script.shift_xy = (chosen_dx, chosen_dy)

        mutation: dict = {
            "object_name": best_name,
            "qpos_adr": qpos_adr,
            "dx": chosen_dx,
            "dy": chosen_dy,
            "dz": 0.0,  # planar displacement at the original height
            "quat_delta": None,
        }

        self.script.env_mutation = mutation
        self._apply_mutation_to_sim(sim, mutation)
        logging.warning(
            f"[fault] {self.script.fault_type}: {best_name} mutation "
            f"dx={mutation['dx']:+.3f}, dy={mutation['dy']:+.3f}, "
            f"dz={mutation['dz']:+.3f}, quat_delta={mutation['quat_delta']}"
        )
        return best_name

    # ------------------------------------------------------------------
    # Replay-time re-application (used by rollback)
    # ------------------------------------------------------------------
    def apply_env_mutation(self, sim) -> None:
        if self.script is None or self.script.env_mutation is None:
            return
        self._apply_mutation_to_sim(sim, self.script.env_mutation)

    def reverse_env_mutation(self, sim) -> None:
        """Reverse a persistent object displacement for rollback experiments."""
        if self.script is None or self.script.env_mutation is None:
            return
        mut = dict(self.script.env_mutation)
        mut["dx"] = -float(self.script.env_mutation["dx"])
        mut["dy"] = -float(self.script.env_mutation["dy"])
        mut["dz"] = -float(self.script.env_mutation["dz"])
        self._apply_mutation_to_sim(sim, mut)

    def disable(self) -> None:
        """Disable future overrides while retaining the fault metadata."""
        self.disabled = True

    @staticmethod
    def _apply_mutation_to_sim(sim, mutation: dict) -> None:
        qpos_adr = int(mutation["qpos_adr"])
        data = sim.data
        data.qpos[qpos_adr + 0] += float(mutation["dx"])
        data.qpos[qpos_adr + 1] += float(mutation["dy"])
        data.qpos[qpos_adr + 2] += float(mutation["dz"])
        sim.forward()
