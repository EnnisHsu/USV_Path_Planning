import math
import time
from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np

from map import MapBase
from reeds_shepp import plan_rs_path


Pose = Tuple[float, float, float]
Action = Tuple[float, float]  # (curvature, speed_sign)


@dataclass
class PlanResult:
    path: Optional[List[Pose]]
    success: bool
    steps: int
    reason: str
    time_cost: float


class ActionMaskDock:
    """HOPE original-style action mask adapted for docking map.

    Original HOPE computes a per-action safe-step ratio, then multiplies policy
    probability by this mask. Here we keep the same logic, but use your map
    collision/traversability API instead of lidar-precomputed geometry.
    """

    def __init__(
        self,
        map_obj: MapBase,
        actions: Sequence[Action],
        step_len: float,
        n_iter: int = 8,
        sim_substeps: int = 6,
    ) -> None:
        self.map = map_obj
        self.actions = [tuple(map(float, a)) for a in actions]
        self.step_len = float(step_len)
        self.n_iter = max(1, int(n_iter))
        self.sim_substeps = max(2, int(sim_substeps))

        self.W = float(getattr(self.map, "transform_width", 100.0))
        self.H = float(getattr(self.map, "transform_height", 100.0))

    @staticmethod
    def _normalize_angle(th: float) -> float:
        return (th + math.pi) % (2.0 * math.pi) - math.pi

    def _in_bounds(self, x: float, y: float) -> bool:
        return 0.0 <= x <= self.W and 0.0 <= y <= self.H

    def _is_pose_free(self, x: float, y: float, yaw: float) -> bool:
        if hasattr(self.map, "is_pose_traversable"):
            try:
                return bool(self.map.is_pose_traversable(x, y, yaw))
            except Exception:
                pass
        try:
            ring = self.map.vehicle.create_vehicle_box(x, y, yaw)
            return not self.map.check_collision(ring)
        except Exception:
            return False

    def _rollout_once(self, s: Pose, a: Action) -> Optional[Pose]:
        x, y, yaw = s
        kappa, sign = a
        travel = float(sign) * self.step_len

        for i in range(1, self.sim_substeps + 1):
            t = i / self.sim_substeps
            ds = travel * t
            dth = kappa * ds
            xi = x + ds * math.cos(yaw + 0.5 * dth)
            yi = y + ds * math.sin(yaw + 0.5 * dth)
            yawi = self._normalize_angle(yaw + dth)
            if not self._in_bounds(xi, yi):
                return None
            if not self._is_pose_free(xi, yi, yawi):
                return None

        dth = kappa * travel
        nx = x + travel * math.cos(yaw + 0.5 * dth)
        ny = y + travel * math.sin(yaw + 0.5 * dth)
        nyaw = self._normalize_angle(yaw + dth)
        return (nx, ny, nyaw)

    def get_steps(self, s: Pose) -> np.ndarray:
        # Keep original meaning: each action gets normalized safe horizon [0,1].
        ratios = np.zeros((len(self.actions),), dtype=np.float64)
        for i, a in enumerate(self.actions):
            cur = s
            safe = 0
            for _ in range(self.n_iter):
                nxt = self._rollout_once(cur, a)
                if nxt is None:
                    break
                safe += 1
                cur = nxt
            ratios[i] = float(safe) / float(self.n_iter)

        if float(np.sum(ratios)) <= 1e-12:
            ratios[:] = 1e-3
        return ratios

    def choose_action(
        self,
        action_mean: Sequence[float],
        action_std: Sequence[float],
        action_mask: np.ndarray,
        rng: Optional[np.random.Generator] = None,
    ) -> Tuple[int, Action, np.ndarray]:
        mean = np.asarray(action_mean, dtype=np.float64).reshape(2)
        std = np.maximum(np.asarray(action_std, dtype=np.float64).reshape(2), 1e-3)
        mask = np.clip(np.asarray(action_mask, dtype=np.float64).reshape(-1), 0.0, 1.0)
        arr = np.asarray(self.actions, dtype=np.float64)

        z = (arr - mean.reshape(1, 2)) / std.reshape(1, 2)
        log_prob = -0.5 * np.sum(z * z, axis=1) - np.sum(np.log(np.sqrt(2.0 * math.pi) * std))
        log_prob = np.clip(log_prob, -60.0, 60.0)

        p = np.exp(log_prob - np.max(log_prob)) * mask
        ps = float(np.sum(p))
        if ps <= 1e-12:
            p = np.clip(mask, 1e-6, None)
            ps = float(np.sum(p))
        p = p / ps

        if rng is None:
            idx = int(np.random.choice(np.arange(len(arr)), p=p))
        else:
            idx = int(rng.choice(np.arange(len(arr)), p=p))
        return idx, (float(arr[idx, 0]), float(arr[idx, 1])), p


class HOPEOriginalDockPlanner:
    """Original HOPE-style planner for your docking map.

    Logic kept close to original implementation style:
    1) Build discrete action set (forward + reverse).
    2) Compute action mask (safe-step ratio per action).
    3) Query policy mean/std (or heuristic fallback).
    4) Choose masked action by Gaussian likelihood.
    5) Near goal, switch to RS connection as terminal planner.
    """

    def __init__(
        self,
        map_obj: MapBase,
        policy_fn: Optional[Callable[[dict], Tuple[Sequence[float], Sequence[float]]]] = None,
        max_curvature: float = 0.05,
        step_len: float = 2.0,
        action_precision: int = 10,
        mask_horizon: int = 8,
        sim_substeps: int = 6,
        max_steps: int = 320,
        timeout: float = 60.0,
        rs_trigger_dist: float = 14.0,
        rs_step_size: float = 1.0,
        goal_xy_tol: float = 1.6,
        goal_yaw_tol: float = math.radians(12.0),
        seed: Optional[int] = None,
        penalty_weight: float = 0.0,
    ) -> None:
        self.map = map_obj
        self.policy_fn = policy_fn
        self.kappa_max = float(max_curvature)
        self.step_len = float(step_len)
        self.action_precision = max(3, int(action_precision))
        self.mask_horizon = max(1, int(mask_horizon))
        self.sim_substeps = max(2, int(sim_substeps))
        self.max_steps = max(1, int(max_steps))
        self.timeout = float(timeout)
        self.rs_trigger_dist = float(rs_trigger_dist)
        self.rs_step_size = float(rs_step_size)
        self.goal_xy_tol = float(goal_xy_tol)
        self.goal_yaw_tol = float(goal_yaw_tol)
        self.penalty_weight = float(penalty_weight)

        self.actions = self._build_discrete_actions()
        self.action_masker = ActionMaskDock(
            map_obj=self.map,
            actions=self.actions,
            step_len=self.step_len,
            n_iter=self.mask_horizon,
            sim_substeps=self.sim_substeps,
        )

        self._rng = np.random.default_rng(seed)

    @staticmethod
    def _normalize_angle(th: float) -> float:
        return (th + math.pi) % (2.0 * math.pi) - math.pi

    def _build_discrete_actions(self) -> List[Action]:
        # Match original HOPE style: steer-like evenly sampled commands + forward/backward.
        ks = np.linspace(self.kappa_max, -self.kappa_max, 2 * self.action_precision + 1)
        actions: List[Action] = []
        for k in ks:
            actions.append((float(k), 1.0))
        for k in ks:
            actions.append((float(k), -1.0))
        return actions

    def _heuristic_policy(self, state: Pose, goal: Pose) -> Tuple[np.ndarray, np.ndarray]:
        sx, sy, syaw = state
        gx, gy, gyaw = goal
        dx = gx - sx
        dy = gy - sy
        heading = math.atan2(dy, dx)
        heading_err = self._normalize_angle(heading - syaw)
        goal_yaw_err = self._normalize_angle(gyaw - syaw)

        kappa = (0.75 * heading_err + 0.25 * goal_yaw_err) / max(self.step_len, 1e-6)
        kappa = float(np.clip(kappa, -self.kappa_max, self.kappa_max))

        speed_sign = 1.0
        if abs(heading_err) > 0.65 * math.pi:
            speed_sign = -1.0
            kappa = -kappa

        mean = np.array([kappa, speed_sign], dtype=np.float64)
        std = np.array([0.35 * self.kappa_max + 1e-6, 0.35], dtype=np.float64)
        return mean, std

    def _policy_output(self, state: Pose, goal: Pose, mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if self.policy_fn is None:
            return self._heuristic_policy(state, goal)

        try:
            mean, std = self.policy_fn({"state": state, "goal": goal, "action_mask": mask.copy()})
            mean = np.asarray(mean, dtype=np.float64).reshape(2)
            std = np.asarray(std, dtype=np.float64).reshape(2)
            if not np.all(np.isfinite(mean)) or not np.all(np.isfinite(std)):
                raise ValueError("non-finite mean/std from policy")
            return mean, np.maximum(std, 1e-3)
        except Exception:
            return self._heuristic_policy(state, goal)

    def _goal_reached(self, s: Pose, goal: Pose) -> bool:
        d = math.hypot(goal[0] - s[0], goal[1] - s[1])
        dyaw = abs(self._normalize_angle(goal[2] - s[2]))
        return d <= self.goal_xy_tol and dyaw <= self.goal_yaw_tol

    def _rs_connect(self, cur: Pose, goal: Pose) -> Optional[List[Pose]]:
        try:
            rs_path = plan_rs_path(
                self.map,
                cur,
                goal,
                maxc=self.kappa_max,
                step_size=self.rs_step_size,
                penalty_weight=self.penalty_weight,
            )
            if not rs_path:
                return None
            return rs_path
        except Exception:
            return None

    def plan(self, start: Pose, goal: Pose) -> PlanResult:
        t0 = time.time()

        if not self.action_masker._is_pose_free(start[0], start[1], start[2]):
            return PlanResult(None, False, 0, "start_not_traversable", time.time() - t0)
        if not self.action_masker._is_pose_free(goal[0], goal[1], goal[2]):
            return PlanResult(None, False, 0, "goal_not_traversable", time.time() - t0)

        state = (float(start[0]), float(start[1]), float(start[2]))
        path: List[Pose] = [state]
        best_state = state
        best_dist = math.hypot(goal[0] - state[0], goal[1] - state[1])

        no_progress_cnt = 0

        for step in range(1, self.max_steps + 1):
            if (time.time() - t0) > self.timeout:
                return PlanResult(path, False, step - 1, "timeout", time.time() - t0)

            if self._goal_reached(state, goal):
                return PlanResult(path, True, step - 1, "goal_reached", time.time() - t0)

            dist_goal = math.hypot(goal[0] - state[0], goal[1] - state[1])
            if dist_goal <= self.rs_trigger_dist:
                rs_path = self._rs_connect(state, goal)
                if rs_path is not None and len(rs_path) >= 2:
                    full = path + rs_path[1:]
                    return PlanResult(full, True, step - 1, "rs_connected", time.time() - t0)

            mask = self.action_masker.get_steps(state)
            mean, std = self._policy_output(state, goal, mask)
            _, action, _ = self.action_masker.choose_action(mean, std, mask, rng=self._rng)
            nxt = self.action_masker._rollout_once(state, action)

            if nxt is None:
                # Action mask should mostly avoid this; if still happens, terminate safely.
                return PlanResult(path, False, step - 1, "no_feasible_action", time.time() - t0)

            path.append(nxt)
            state = nxt

            cur_dist = math.hypot(goal[0] - state[0], goal[1] - state[1])
            if cur_dist + 1e-6 < best_dist:
                best_dist = cur_dist
                best_state = state
                no_progress_cnt = 0
            else:
                no_progress_cnt += 1

            if no_progress_cnt >= 20:
                # Try RS from best-so-far state before giving up.
                rs_path = self._rs_connect(best_state, goal)
                if rs_path is not None and len(rs_path) >= 2:
                    # splice from first occurrence of best_state (approx match)
                    bi = int(np.argmin([math.hypot(p[0] - best_state[0], p[1] - best_state[1]) for p in path]))
                    full = path[: bi + 1] + rs_path[1:]
                    return PlanResult(full, True, step, "rs_recovery", time.time() - t0)
                return PlanResult(path, False, step, "stuck_no_progress", time.time() - t0)

        return PlanResult(path, False, self.max_steps, "max_steps", time.time() - t0)


def hope_original_plan(
    map_obj: MapBase,
    start: Pose,
    goal: Pose,
    policy_fn: Optional[Callable[[dict], Tuple[Sequence[float], Sequence[float]]]] = None,
    **kwargs,
) -> Optional[List[Pose]]:
    """Convenience API consistent with your other planners."""
    planner = HOPEOriginalDockPlanner(map_obj=map_obj, policy_fn=policy_fn, **kwargs)
    result = planner.plan(start, goal)
    return result.path


if __name__ == "__main__":
    import argparse

    from map import PoseSampler

    parser = argparse.ArgumentParser(description="HOPE original-style docking planner")
    parser.add_argument("--map", type=str, default="./SIM.png")
    parser.add_argument("--policy-ckpt", type=str, default=None, help="optional ckpt from hope_train_ppo.py")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--timeout", type=float, default=60.0)
    args = parser.parse_args()

    mp = MapBase(args.map, enable_dual_inflation=True, vehicle_length=12.3, vehicle_width=7.0)
    sampler = PoseSampler(mp, goal_from_list=True)
    start, goal = sampler.sample_start_and_goal()

    policy_fn = None
    if args.policy_ckpt:
        try:
            from hope_policy_adapter import load_policy_fn

            policy_fn = load_policy_fn(args.policy_ckpt, map_obj=mp, device=args.device)
            print(f"Loaded policy checkpoint: {args.policy_ckpt}")
        except Exception as e:
            print(f"Policy load failed, fallback heuristic: {type(e).__name__}: {e}")

    planner = HOPEOriginalDockPlanner(
        map_obj=mp,
        policy_fn=policy_fn,
        max_curvature=0.05,
        step_len=2.0,
        timeout=args.timeout,
        rs_trigger_dist=14.0,
        rs_step_size=1.0,
    )

    result = planner.plan(start, goal)
    print(f"success={result.success}, reason={result.reason}, steps={result.steps}, time={result.time_cost:.2f}s")

    if result.path and len(result.path) >= 2:
        try:
            mp.show_map(result.path, viz=False, save_fig=True, fig_name="./img/hope_original_style_demo.png")
            print("saved figure: ./img/hope_original_style_demo.png")
        except Exception:
            pass
