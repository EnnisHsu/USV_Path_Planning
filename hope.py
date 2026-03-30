import heapq
import math
import random
import time
from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np

from map import MapBase
from reeds_shepp import plan_rs_path


Pose = Tuple[float, float, float]
Action = Tuple[float, float]  # (kappa, speed_sign)


@dataclass
class _Node:
    state: Pose
    parent: Optional[int]
    g: float
    h: float
    dir_sign: int
    kappa: float
    action_idx: int


class HOPEPlanner:
    """HOPE-style hybrid policy planner for docking.

    Core ideas aligned to HOPE:
    - Action mask: predict short-horizon action safety and filter unsafe actions.
    - Hybrid policy: fuse policy prior with planning heuristic in expansion scoring.
    - RS handover: periodically attempt Reeds-Shepp terminal connection near goal.

    This implementation is model-optional:
    - If `policy_fn` is provided, it should return `(mean, std)` in action space.
    - If not provided, planner uses an internal heuristic policy fallback.
    """

    def __init__(
        self,
        map_obj: MapBase,
        max_curvature: float = 0.08,
        step_len: float = 2.0,
        sim_substeps: int = 6,
        mask_horizon: int = 8,
        max_iter: int = 6000,
        beam_width: int = 8,
        expand_top_k: int = 6,
        allow_reverse: bool = True,
        reverse_penalty: float = 1.3,
        heading_change_penalty: float = 0.6,
        direction_switch_penalty: float = 1.2,
        penalty_weight: float = 0.0,
        prior_weight: float = 0.8,
        goal_sample_rate: float = 0.12,
        rs_connect_alpha: float = 10.0,
        rs_connect_every: int = 25,
        goal_xy_tol: Optional[float] = None,
        goal_yaw_tol: float = math.radians(12.0),
        yaw_weight: Optional[float] = None,
        timeout: float = 60.0,
        seed: Optional[int] = None,
        policy_fn: Optional[Callable[[dict], Tuple[Sequence[float], Sequence[float]]]] = None,
        curvature_samples: int = 11,
        viz_live: bool = False,
        viz_every: int = 40,
    ) -> None:
        self.map = map_obj
        self.kappa_max = float(max_curvature)
        self.step_len = float(step_len)
        self.sim_substeps = max(2, int(sim_substeps))
        self.mask_horizon = max(2, int(mask_horizon))
        self.max_iter = max(1, int(max_iter))
        self.beam_width = max(1, int(beam_width))
        self.expand_top_k = max(1, int(expand_top_k))
        self.allow_reverse = bool(allow_reverse)
        self.reverse_penalty = float(reverse_penalty)
        self.heading_change_penalty = float(heading_change_penalty)
        self.direction_switch_penalty = float(direction_switch_penalty)
        self.penalty_weight = float(penalty_weight)
        self.prior_weight = float(prior_weight)
        self.goal_sample_rate = float(goal_sample_rate)
        self.alpha = float(rs_connect_alpha)
        self.rs_connect_every = max(1, int(rs_connect_every))
        self.goal_xy_tol = 1.5 * self.step_len if goal_xy_tol is None else float(goal_xy_tol)
        self.goal_yaw_tol = float(goal_yaw_tol)
        self.timeout = float(timeout)
        self.policy_fn = policy_fn
        self.viz_live = bool(viz_live)
        self.viz_every = max(1, int(viz_every))
        self.curvature_samples = max(3, int(curvature_samples))
        if self.curvature_samples % 2 == 0:
            self.curvature_samples += 1

        self.W = float(getattr(self.map, "transform_width", 100.0))
        self.H = float(getattr(self.map, "transform_height", 100.0))
        self._penalty_map = getattr(self.map, "soft_penalty_map", None)
        rmin = 1.0 / max(1e-6, self.kappa_max)
        self.yaw_weight = float(0.25 * rmin if yaw_weight is None else yaw_weight)
        self._rng = random.Random(seed)

        self.actions: List[Action] = self._build_action_space()

    # ---------- math utils ----------
    def _normalize_angle(self, th: float) -> float:
        return (th + math.pi) % (2.0 * math.pi) - math.pi

    def _angle_diff(self, a: float, b: float) -> float:
        return abs(self._normalize_angle(a - b))

    def _in_bounds(self, x: float, y: float) -> bool:
        return 0.0 <= x <= self.W and 0.0 <= y <= self.H

    def _key_of(self, s: Pose) -> Tuple[int, int, int]:
        xb = int(round(s[0]))
        yb = int(round(s[1]))
        tb = int(round((s[2] % (2.0 * math.pi)) / math.radians(8.0))) % 45
        return xb, yb, tb

    # ---------- collision & dynamics ----------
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

    def _propagate(self, x: float, y: float, yaw: float, kappa: float, travel: float) -> Pose:
        dtheta = kappa * travel
        nx = x + travel * math.cos(yaw + 0.5 * dtheta)
        ny = y + travel * math.sin(yaw + 0.5 * dtheta)
        nyaw = self._normalize_angle(yaw + dtheta)
        return nx, ny, nyaw

    def _rollout_once(self, s: Pose, action: Action) -> Optional[Pose]:
        x, y, yaw = s
        kappa, sign = action
        travel = sign * self.step_len
        for i in range(1, self.sim_substeps + 1):
            t = i / self.sim_substeps
            ds = travel * t
            dth = kappa * ds
            xi = x + ds * math.cos(yaw + 0.5 * dth)
            yi = y + ds * math.sin(yaw + 0.5 * dth)
            yiaw = self._normalize_angle(yaw + dth)
            if not self._in_bounds(xi, yi):
                return None
            if not self._is_pose_free(xi, yi, yiaw):
                return None
        return self._propagate(x, y, yaw, kappa, travel)

    def _rollout_horizon_safe_ratio(self, s: Pose, action: Action) -> float:
        cur = s
        safe = 0
        for _ in range(self.mask_horizon):
            nxt = self._rollout_once(cur, action)
            if nxt is None:
                break
            safe += 1
            cur = nxt
        return float(safe) / float(self.mask_horizon)

    # ---------- action mask + policy prior ----------
    def _build_action_space(self) -> List[Action]:
        ks = np.linspace(-self.kappa_max, self.kappa_max, self.curvature_samples)
        actions: List[Action] = []
        for k in ks:
            actions.append((float(k), +1.0))
        if self.allow_reverse:
            for k in ks:
                actions.append((float(k), -1.0))
        return actions

    def _action_mask(self, s: Pose) -> np.ndarray:
        m = np.zeros((len(self.actions),), dtype=np.float64)
        for i, a in enumerate(self.actions):
            m[i] = self._rollout_horizon_safe_ratio(s, a)
        if np.sum(m) <= 1e-9:
            m[:] = 1e-3
        return m

    def _heuristic_policy(self, s: Pose, goal: Pose) -> Tuple[np.ndarray, np.ndarray]:
        dx = goal[0] - s[0]
        dy = goal[1] - s[1]
        heading = math.atan2(dy, dx)
        heading_err = self._normalize_angle(heading - s[2])
        goal_yaw_err = self._normalize_angle(goal[2] - s[2])
        kappa_cmd = (0.75 * heading_err + 0.25 * goal_yaw_err) / max(self.step_len, 1e-6)
        kappa_cmd = float(np.clip(kappa_cmd, -self.kappa_max, self.kappa_max))
        direction = 1.0
        if self.allow_reverse and abs(heading_err) > 0.65 * math.pi:
            direction = -1.0
            kappa_cmd = -kappa_cmd
        mean = np.array([kappa_cmd, direction], dtype=np.float64)
        std = np.array([0.35 * self.kappa_max + 1e-6, 0.35], dtype=np.float64)
        return mean, std

    def _policy_prior(self, s: Pose, goal: Pose, mask: np.ndarray) -> np.ndarray:
        obs = {"state": s, "goal": goal, "action_mask": mask.copy()}
        try:
            if self.policy_fn is not None:
                mean, std = self.policy_fn(obs)
                mean = np.asarray(mean, dtype=np.float64).reshape(-1)
                std = np.asarray(std, dtype=np.float64).reshape(-1)
                if mean.size != 2 or std.size != 2:
                    raise ValueError("policy_fn output shape must be (2,), (2,)")
            else:
                mean, std = self._heuristic_policy(s, goal)
        except Exception:
            mean, std = self._heuristic_policy(s, goal)

        std = np.maximum(std, 1e-3)
        arr = np.array(self.actions, dtype=np.float64)  # (N,2)
        z = (arr - mean.reshape(1, 2)) / std.reshape(1, 2)
        logp = -0.5 * np.sum(z * z, axis=1) - np.sum(np.log(np.sqrt(2.0 * math.pi) * std))
        logp = np.clip(logp, -60.0, 60.0)
        p = np.exp(logp) * np.clip(mask, 0.0, 1.0)
        ssum = float(np.sum(p))
        if ssum <= 1e-12:
            p = np.clip(mask, 1e-6, None)
            ssum = float(np.sum(p))
        p /= ssum
        return p

    # ---------- costs ----------
    def _penalty_at(self, x: float, y: float) -> float:
        if self._penalty_map is None or not hasattr(self.map, "world_to_rc"):
            return 0.0
        try:
            r, c = self.map.world_to_rc(x, y)
            hm, wm = self._penalty_map.shape
            if r < 0 or c < 0 or r >= hm or c >= wm:
                return 0.0
            return float(self._penalty_map[r, c])
        except Exception:
            return 0.0

    def _segment_penalty(self, s: Pose, action: Action) -> float:
        if self.penalty_weight <= 1e-9:
            return 0.0
        x, y, yaw = s
        kappa, sign = action
        travel = sign * self.step_len
        acc = 0.0
        n = self.sim_substeps
        for i in range(1, n + 1):
            t = i / n
            ds = travel * t
            dth = kappa * ds
            xi = x + ds * math.cos(yaw + 0.5 * dth)
            yi = y + ds * math.sin(yaw + 0.5 * dth)
            acc += self._penalty_at(xi, yi)
        return self.penalty_weight * abs(travel) * (acc / n)

    def _heuristic(self, s: Pose, goal: Pose) -> float:
        d = math.hypot(goal[0] - s[0], goal[1] - s[1])
        return d + self.yaw_weight * self._angle_diff(s[2], goal[2])

    # ---------- RS ----------
    def _attempt_rs_connect(self, cur: Pose, goal: Pose, it: int) -> Optional[List[Pose]]:
        dist = math.hypot(goal[0] - cur[0], goal[1] - cur[1])
        rmin = 1.0 / max(1e-6, self.kappa_max)
        near_thresh = self.alpha * rmin
        if dist > near_thresh and (it % self.rs_connect_every != 0):
            return None
        try:
            rs_path = plan_rs_path(
                self.map, cur, goal, maxc=self.kappa_max, step_size=self.step_len, penalty_weight=self.penalty_weight
            )
        except Exception:
            return None
        if not rs_path:
            return None
        for x, y, yaw in rs_path:
            if not self._in_bounds(x, y) or not self._is_pose_free(x, y, yaw):
                return None
        return rs_path

    # ---------- path reconstruction ----------
    def _reconstruct(self, nodes: List[_Node], last_idx: int) -> List[Pose]:
        path: List[Pose] = []
        idx: Optional[int] = last_idx
        while idx is not None:
            path.append(nodes[idx].state)
            idx = nodes[idx].parent
        path.reverse()
        return path

    # ---------- planner ----------
    def plan(self, start: Pose, goal: Pose) -> Optional[List[Pose]]:
        if not self._in_bounds(start[0], start[1]) or not self._in_bounds(goal[0], goal[1]):
            return None
        if not self._is_pose_free(start[0], start[1], start[2]):
            return None
        if self.viz_live and hasattr(self.map, "show_map_live_begin"):
            try:
                self.map.show_map_live_begin(viz=True)
            except Exception:
                pass

        st = time.time()
        nodes: List[_Node] = []
        start_node = _Node(
            state=start,
            parent=None,
            g=0.0,
            h=self._heuristic(start, goal),
            dir_sign=0,
            kappa=0.0,
            action_idx=-1,
        )
        nodes.append(start_node)
        open_heap: List[Tuple[float, int, int]] = [(start_node.g + start_node.h, 0, 0)]
        g_cost = {self._key_of(start): 0.0}
        counter = 1
        best_idx = 0
        best_score = start_node.h

        it = 0
        while open_heap and it < self.max_iter:
            if (time.time() - st) > self.timeout:
                break
            _, _, idx = heapq.heappop(open_heap)
            node = nodes[idx]
            s = node.state

            cur_score = self._heuristic(s, goal)
            if cur_score < best_score:
                best_score = cur_score
                best_idx = idx

            dist_goal = math.hypot(goal[0] - s[0], goal[1] - s[1])
            yaw_diff = self._angle_diff(goal[2], s[2])
            if dist_goal <= self.goal_xy_tol and yaw_diff <= self.goal_yaw_tol:
                out = self._reconstruct(nodes, idx)
                if self.viz_live and hasattr(self.map, "show_map_live_update"):
                    try:
                        self.map.show_map_live_update(out)
                    except Exception:
                        pass
                return out

            rs_conn = self._attempt_rs_connect(s, goal, it)
            if rs_conn:
                out = self._reconstruct(nodes, idx) + rs_conn[1:]
                if self.viz_live and hasattr(self.map, "show_map_live_update"):
                    try:
                        self.map.show_map_live_update(out)
                    except Exception:
                        pass
                return out

            # goal-biased random node keeps planner from local minima
            if self._rng.random() < self.goal_sample_rate:
                policy_goal = goal
            else:
                policy_goal = goal

            mask = self._action_mask(s)
            prior = self._policy_prior(s, policy_goal, mask)
            cand_idx = np.argsort(-prior)[: max(self.expand_top_k, self.beam_width * 2)]

            expanded = 0
            for ai in cand_idx:
                action = self.actions[int(ai)]
                ns = self._rollout_once(s, action)
                if ns is None:
                    continue
                nk = self._key_of(ns)
                base = abs(action[1]) * self.step_len
                if action[1] < 0:
                    base *= self.reverse_penalty
                switch_cost = 0.0
                dir_now = 1 if action[1] >= 0 else -1
                if node.dir_sign != 0 and dir_now != node.dir_sign:
                    switch_cost = self.direction_switch_penalty
                heading_cost = self.heading_change_penalty * abs(action[0] - node.kappa)
                penalty_cost = self._segment_penalty(s, action)
                prior_bonus = -self.prior_weight * math.log(float(prior[int(ai)] + 1e-12))
                new_g = node.g + base + switch_cost + heading_cost + penalty_cost + prior_bonus
                if new_g >= g_cost.get(nk, float("inf")) - 1e-9:
                    continue
                g_cost[nk] = new_g
                h = self._heuristic(ns, goal)
                nnode = _Node(
                    state=ns,
                    parent=idx,
                    g=new_g,
                    h=h,
                    dir_sign=dir_now,
                    kappa=action[0],
                    action_idx=int(ai),
                )
                nodes.append(nnode)
                heapq.heappush(open_heap, (nnode.g + nnode.h, counter, len(nodes) - 1))
                counter += 1
                expanded += 1
                if expanded >= self.beam_width:
                    break

            if self.viz_live and (it % self.viz_every == 0) and hasattr(self.map, "show_map_live_update"):
                try:
                    self.map.show_map_live_update(self._reconstruct(nodes, best_idx))
                except Exception:
                    pass
            it += 1

        # return best-so-far path if strict success not reached
        if best_idx is not None and len(nodes) > 0:
            out = self._reconstruct(nodes, best_idx)
            if self.viz_live and hasattr(self.map, "show_map_live_update"):
                try:
                    self.map.show_map_live_update(out)
                except Exception:
                    pass
            return out
        return None


def hope_plan(
    map_obj: MapBase,
    start: Pose,
    goal: Pose,
    max_curvature: float = 0.05,
    step_size: float = 2.0,
    timeout: float = 60.0,
    penalty_weight: float = 0.5,
) -> Optional[List[Pose]]:
    """Convenience API aligned with other planners."""
    planner = HOPEPlanner(
        map_obj,
        max_curvature=max_curvature,
        step_len=step_size,
        timeout=timeout,
        penalty_weight=penalty_weight,
    )
    return planner.plan(start, goal)


if __name__ == "__main__":
    import argparse
    from map import PoseSampler

    parser = argparse.ArgumentParser(description="Run HOPE planner with optional learned policy prior")
    parser.add_argument("--map", type=str, default="./SIM.png")
    parser.add_argument("--policy-ckpt", type=str, default=None, help="optional checkpoint from hope_train_ppo.py")
    parser.add_argument("--policy-device", type=str, default="cpu", help="cpu or cuda")
    args = parser.parse_args()

    mp = MapBase(args.map, enable_dual_inflation=True, vehicle_length=12.3, vehicle_width=7.0)
    sampler = PoseSampler(mp, goal_from_list=True)

    try:
        start, goal = sampler.sample_start_and_goal()
    except Exception:
        start, goal = (10.0, 10.0, math.pi / 2.0), (55.0, 66.0, math.pi / 2.0)

    print(f"Start: {start}, Goal: {goal}")

    policy_fn = None
    if args.policy_ckpt:
        try:
            from hope_policy_adapter import load_policy_fn

            policy_fn = load_policy_fn(args.policy_ckpt, map_obj=mp, device=args.policy_device)
            print(f"Loaded policy checkpoint: {args.policy_ckpt}")
        except Exception as e:
            print(f"Failed to load policy checkpoint, fallback to heuristic policy. error={type(e).__name__}: {e}")

    planner = HOPEPlanner(
        mp,
        max_curvature=0.05,
        step_len=2.0,
        penalty_weight=0.5,
        timeout=60.0,
        max_iter=6000,
        viz_live=True,
        viz_every=30,
        policy_fn=policy_fn,
    )

    t0 = time.time()
    path = planner.plan(start, goal)
    dt = time.time() - t0

    if path and len(path) >= 2:
        end = path[-1]
        pos_err = math.hypot(end[0] - goal[0], end[1] - goal[1])
        yaw_err = abs((end[2] - goal[2] + math.pi) % (2.0 * math.pi) - math.pi)
        print(f"HOPE path len: {len(path)}, time_cost: {dt:.2f}s")
        print(f"Terminal error: pos={pos_err:.3f}, yaw={math.degrees(yaw_err):.2f} deg")

        if hasattr(mp, "show_map_live_update"):
            try:
                mp.show_map_live_update(path)
            except Exception:
                pass
        if hasattr(mp, "save_fig"):
            try:
                mp.save_fig("./img/hope_demo.png")
            except Exception:
                pass
    else:
        print(f"HOPE failed, time_cost: {dt:.2f}s")
        if hasattr(mp, "show_map"):
            try:
                mp.show_map([start, goal], viz=True)
            except Exception:
                pass

    if hasattr(mp, "show_map_live_end"):
        try:
            mp.show_map_live_end()
        except Exception:
            pass
