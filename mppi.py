"""mppi.py — Model Predictive Path Integral (MPPI) planner/controller.

This implementation follows the repository's planner templates (e.g. `rs_astar.py`):
- State format: (x, y, yaw) in MapBase units (cm, rad)
- Collision check: prefer `MapBase.is_pose_traversable()`; fall back to vehicle box collision.
- Optional soft-penalty: uses `MapBase.soft_penalty_map` if enabled.
- Public API: `MPPIPlanner.plan(start, goal)` returns a list of poses.

Design choice
MPPI is primarily a *local* stochastic optimal control method. To make it useful as a
standalone planner in this codebase, `plan()` runs MPPI in a receding-horizon loop:
- At each outer step, MPPI optimizes a short horizon of controls.
- We execute only the first control, then shift the control sequence forward.
- Repeat until the goal tolerance is satisfied or a step budget is reached.

No external solver dependencies are required.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from map import MapBase


Pose = Tuple[float, float, float]


def _normalize_angle(th: float) -> float:
	return (th + math.pi) % (2.0 * math.pi) - math.pi


def _angle_diff(a: float, b: float) -> float:
	return abs(_normalize_angle(a - b))


@dataclass
class MPPIWeights:
	goal_xy: float = 3.0
	goal_yaw: float = 0.6
	control: float = 0.01
	smooth: float = 0.02
	obstacle: float = 1.0
	collision: float = 1e6
	bounds: float = 1e5


class MPPIPlanner:
	"""MPPI (stochastic optimal control) with a simple car-like kinematic model.

	Control parameterization
	- u = (v, kappa)
	  where v is forward speed (cm/s) and kappa is curvature (1/cm).
	Dynamics (no slip):
	  x_{t+1} = x_t + v * cos(yaw) * dt
	  y_{t+1} = y_t + v * sin(yaw) * dt
	  yaw_{t+1} = yaw_t + v * kappa * dt
	"""

	def __init__(
		self,
		map_obj: MapBase,
		dt: float = 0.25,
		horizon_steps: int = 40,
		num_rollouts: int = 240,
		num_iters: int = 10,
		lambda_: float = 8.0,
		max_curvature: float = 0.05,
		v_max: float = 15.0,
		allow_reverse: bool = True,
		v_min: Optional[float] = None,
		noise_v: float = 4.0,
		noise_kappa: Optional[float] = None,
		weights: Optional[MPPIWeights] = None,
		goal_xy_tol: float = 3.0,
		goal_yaw_tol: float = math.radians(12.0),
		max_total_steps: int = 600,
		penalty_weight: float = 0.5,
		viz_live: bool = False,
		viz_every: int = 8,
		seed: Optional[int] = None,
		timeout: int = 60,
	) -> None:
		self.map = map_obj
		self.dt = float(dt)
		self.N = max(5, int(horizon_steps))
		self.K = max(20, int(num_rollouts))
		self.num_iters = max(1, int(num_iters))
		self.lambda_ = float(lambda_)

		self.kappa_max = float(max_curvature)
		self.v_max = float(v_max)
		self.allow_reverse = bool(allow_reverse)
		# if allow_reverse, allow v to be negative (bounded). Default is symmetric.
		if v_min is None:
			self.v_min = -self.v_max if self.allow_reverse else 0.0
		else:
			self.v_min = float(v_min)

		self.noise_v = float(noise_v)
		# Curvature noise should be comparable to kappa_max; otherwise MPPI won't explore turning.
		if noise_kappa is None:
			self.noise_kappa = 0.6 * self.kappa_max
		else:
			self.noise_kappa = float(noise_kappa)

		self.weights = weights if weights is not None else MPPIWeights()
		self.goal_xy_tol = float(goal_xy_tol)
		self.goal_yaw_tol = float(goal_yaw_tol)
		self.max_total_steps = max(20, int(max_total_steps))

		self.penalty_weight = float(penalty_weight)
		self._penalty_map = getattr(self.map, "soft_penalty_map", None)

		self.viz_live = bool(viz_live)
		self.viz_every = max(1, int(viz_every))
		self.timeout = int(timeout)

		self.W = float(getattr(self.map, "transform_width", 100.0))
		self.H = float(getattr(self.map, "transform_height", 100.0))

		self._rng = np.random.default_rng(seed)
		# debug/status
		self.last_info: dict = {
			"reached": False,
			"reason": "not_started",
			"steps": 0,
			"time_sec": 0.0,
			"final_dist": None,
			"final_yaw_err": None,
		}

	# ---------- Map helpers ----------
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

	def _penalty_at(self, x: float, y: float) -> float:
		if self.penalty_weight <= 1e-9 or self._penalty_map is None:
			return 0.0
		if not hasattr(self.map, "world_to_rc"):
			return 0.0
		try:
			r, c = self.map.world_to_rc(x, y)
			Hm, Wm = self._penalty_map.shape
			if r < 0 or c < 0 or r >= Hm or c >= Wm:
				return 0.0
			return float(self._penalty_map[r, c])
		except Exception:
			return 0.0

	# ---------- Dynamics ----------
	def _step(self, s: Pose, u: np.ndarray) -> Pose:
		x, y, yaw = s
		v = float(u[0])
		kappa = float(u[1])
		nx = x + v * math.cos(yaw) * self.dt
		ny = y + v * math.sin(yaw) * self.dt
		nyaw = _normalize_angle(yaw + v * kappa * self.dt)
		return (nx, ny, nyaw)

	def _clip_u(self, u: np.ndarray) -> np.ndarray:
		uu = u.copy()
		uu[..., 0] = np.clip(uu[..., 0], self.v_min, self.v_max)
		uu[..., 1] = np.clip(uu[..., 1], -self.kappa_max, self.kappa_max)
		return uu

	# ---------- Cost ----------
	def _running_cost(self, s: Pose, u: np.ndarray) -> float:
		x, y, yaw = s
		w = self.weights
		cost = 0.0

		if not self._in_bounds(x, y):
			return w.bounds
		if not self._is_pose_free(x, y, yaw):
			return w.collision

		# soft obstacle penalty
		if w.obstacle > 1e-12:
			cost += w.obstacle * self.penalty_weight * self._penalty_at(x, y)

		# control effort
		# NOTE: Do not over-penalize curvature; otherwise MPPI collapses to straight driving.
		if w.control > 1e-12:
			cost += w.control * float(u[0] * u[0] + u[1] * u[1])
		return cost

	def _terminal_cost(self, s: Pose, goal: Pose) -> float:
		w = self.weights
		dx = goal[0] - s[0]
		dy = goal[1] - s[1]
		dist = math.hypot(dx, dy)
		yaw_err = _angle_diff(goal[2], s[2])
		return w.goal_xy * dist + w.goal_yaw * yaw_err

	# ---------- MPPI inner loop ----------
	def _rollout_costs(
		self,
		start: Pose,
		goal: Pose,
		U_nom: np.ndarray,
		eps: np.ndarray,
	) -> Tuple[np.ndarray, np.ndarray]:
		"""Compute costs for K rollouts.

		Returns:
		- costs: shape (K,)
		- last_states: shape (K, 3)
		"""
		K, N, _ = eps.shape
		costs = np.zeros(K, dtype=float)
		last = np.zeros((K, 3), dtype=float)

		for k in range(K):
			s = start
			c = 0.0
			prev_u = None
			for t in range(N):
				u = U_nom[t] + eps[k, t]
				u = self._clip_u(u)
				if prev_u is not None and self.weights.smooth > 1e-12:
					du = u - prev_u
					c += self.weights.smooth * float(du[0] * du[0] + du[1] * du[1])
				prev_u = u

				s = self._step(s, u)
				c += self._running_cost(s, u)
				# early abort on hard failure
				if c >= self.weights.collision * 0.5:
					break
			c += self._terminal_cost(s, goal)
			costs[k] = c
			last[k, :] = (s[0], s[1], s[2])

		return costs, last

	def _seed_controls_toward_goal(self, start: Pose, goal: Pose) -> np.ndarray:
		"""Heuristic warm-start for U that already includes turning (and optional reverse).

		If the goal is mostly behind the vehicle and reverse is allowed, seed negative v.
		"""
		sx, sy, syaw = start
		gx, gy, gyaw = goal
		dx = gx - sx
		dy = gy - sy
		dist = math.hypot(dx, dy)
		bearing = math.atan2(dy, dx)
		yaw_to_goal = _normalize_angle(bearing - syaw)

		# choose a direction
		v0 = min(self.v_max, max(0.0, 0.6 * self.v_max))
		if self.allow_reverse and abs(yaw_to_goal) > math.radians(110.0):
			v0 = -min(abs(self.v_min), 0.45 * self.v_max) if self.v_min < 0 else -0.45 * self.v_max

		# choose a curvature that would roughly rotate toward the goal over the distance
		# yaw_change ≈ v * kappa * T, with T ≈ (dist / max(|v|, eps))
		# => kappa ≈ yaw_to_goal / dist
		k0 = 0.0
		if dist > 1e-3:
			k0 = float(np.clip(yaw_to_goal / dist, -self.kappa_max, self.kappa_max))

		U = np.zeros((self.N, 2), dtype=float)
		U[:, 0] = v0
		# taper curvature to 0 along the horizon so the tail doesn't keep over-turning
		if self.N > 1:
			for t in range(self.N):
				alpha = 1.0 - (t / (self.N - 1))
				U[t, 1] = alpha * k0
		else:
			U[0, 1] = k0
		return self._clip_u(U)

	def _fallback_actions(self) -> List[np.ndarray]:
		"""A small discrete action set used when the nominal first step is invalid."""
		vs = [0.0, 0.4 * self.v_max, 0.7 * self.v_max]
		if self.allow_reverse:
			vs += [-0.35 * self.v_max, -0.6 * self.v_max]
		ks = [0.0, 0.6 * self.kappa_max, -0.6 * self.kappa_max, self.kappa_max, -self.kappa_max]
		acts: List[np.ndarray] = []
		for v in vs:
			for k in ks:
				acts.append(np.asarray([v, k], dtype=float))
		return acts

	def _mppi_optimize(self, start: Pose, goal: Pose, U: np.ndarray) -> np.ndarray:
		"""Run MPPI updates and return updated control sequence U (N,2)."""
		U = self._clip_u(U)
		for _ in range(self.num_iters):
			# sample noise
			eps = np.zeros((self.K, self.N, 2), dtype=float)
			eps[..., 0] = self._rng.normal(0.0, self.noise_v, size=(self.K, self.N))
			eps[..., 1] = self._rng.normal(0.0, self.noise_kappa, size=(self.K, self.N))

			costs, _ = self._rollout_costs(start, goal, U, eps)
			beta = float(np.min(costs))
			# stable exponent
			w = np.exp(-(costs - beta) / max(1e-9, self.lambda_))
			w_sum = float(np.sum(w))
			if w_sum <= 1e-12:
				continue
			w /= w_sum

			dU = np.tensordot(w, eps, axes=(0, 0))  # (N,2)
			U = self._clip_u(U + dU)

		return U

	# ---------- Public planning API ----------
	def plan(self, start: Pose, goal: Pose, return_best_effort: bool = False) -> Optional[List[Pose]]:
		sx, sy, syaw = start
		gx, gy, gyaw = goal
		if not self._in_bounds(sx, sy) or not self._in_bounds(gx, gy):
			self.last_info = {"reached": False, "reason": "out_of_bounds", "steps": 0, "time_sec": 0.0, "final_dist": None, "final_yaw_err": None}
			return None
		if not self._is_pose_free(sx, sy, syaw) or not self._is_pose_free(gx, gy, gyaw):
			self.last_info = {"reached": False, "reason": "start_or_goal_in_collision", "steps": 0, "time_sec": 0.0, "final_dist": None, "final_yaw_err": None}
			return None

		# initial nominal controls: already point/turn toward goal (and possibly reverse)
		U = self._seed_controls_toward_goal(start, goal)

		traj: List[Pose] = [(sx, sy, syaw)]
		s = (sx, sy, syaw)
		st_time = time.time()
		reason = "max_steps"

		if self.viz_live and hasattr(self.map, "show_map_live_begin"):
			try:
				self.map.show_map_live_begin(viz=True)
			except Exception:
				pass

		for outer in range(self.max_total_steps):
			if (time.time() - st_time) > self.timeout:
				reason = "timeout"
				break

			# stop condition
			dist_now = math.hypot(goal[0] - s[0], goal[1] - s[1])
			yaw_err_now = _angle_diff(goal[2], s[2])
			if dist_now <= self.goal_xy_tol and yaw_err_now <= self.goal_yaw_tol:
				self.last_info = {
					"reached": True,
					"reason": "reached",
					"steps": outer,
					"time_sec": float(time.time() - st_time),
					"final_dist": float(dist_now),
					"final_yaw_err": float(yaw_err_now),
				}
				return traj

			U = self._mppi_optimize(s, goal, U)
			u0 = U[0].copy()
			# apply first control
			s_next = self._step(s, u0)

			# if next is invalid, try fallback actions (include turning + reverse)
			if not self._in_bounds(s_next[0], s_next[1]) or not self._is_pose_free(s_next[0], s_next[1], s_next[2]):
				best = None
				best_cost = float("inf")
				for u_try in self._fallback_actions():
					u_try = self._clip_u(u_try)
					s_try = self._step(s, u_try)
					if not (self._in_bounds(s_try[0], s_try[1]) and self._is_pose_free(s_try[0], s_try[1], s_try[2])):
						continue
					c = self._terminal_cost(s_try, goal) + 0.2 * self._running_cost(s_try, u_try)
					if c < best_cost:
						best_cost = c
						best = (u_try, s_try)
				if best is None:
					reason = "no_valid_action"
					break
				U[0] = best[0]
				s_next = best[1]

			traj.append(s_next)
			s = s_next

			# shift warm start: drop first, repeat last
			U[:-1] = U[1:]
			U[-1] = U[-2]

			if self.viz_live and hasattr(self.map, "show_map_live_update") and (outer % self.viz_every == 0):
				try:
					self.map.show_map_live_update(traj)
				except Exception:
					pass

		# Not reached
		final_dist = math.hypot(goal[0] - s[0], goal[1] - s[1])
		final_yaw_err = _angle_diff(goal[2], s[2])
		self.last_info = {
			"reached": False,
			"reason": reason,
			"steps": int(len(traj) - 1),
			"time_sec": float(time.time() - st_time),
			"final_dist": float(final_dist),
			"final_yaw_err": float(final_yaw_err),
		}
		if return_best_effort and len(traj) >= 2:
			return traj
		return None


def mppi(
	map_obj: MapBase,
	start: Pose,
	goal: Pose,
	max_curvature: float = 0.05,
	dt: float = 0.25,
	horizon_steps: int = 40,
	num_rollouts: int = 240,
	num_iters: int = 10,
	lambda_: float = 8.0,
	v_max: float = 15.0,
	penalty_weight: float = 0.5,
	viz_live: bool = False,
	viz_every: int = 8,
	timeout: int = 60,
	return_best_effort: bool = False,
) -> Optional[List[Pose]]:
	"""Convenience wrapper, similar to other planners' helper functions."""
	planner = MPPIPlanner(
		map_obj,
		dt=dt,
		horizon_steps=horizon_steps,
		num_rollouts=num_rollouts,
		num_iters=num_iters,
		lambda_=lambda_,
		max_curvature=max_curvature,
		v_max=v_max,
		penalty_weight=penalty_weight,
		viz_live=viz_live,
		viz_every=viz_every,
		timeout=timeout,
	)
	return planner.plan(start, goal, return_best_effort=return_best_effort)


if __name__ == "__main__":
	from map import PoseSampler

	mp = MapBase("./SIM.png", vehicle_length=12.3, vehicle_width=7.0, enable_dual_inflation=True)
	sampler = PoseSampler(mp, goal_from_list=True)

	# Use a deterministic example if sampling fails
	try:
		start, goal = sampler.sample_start_and_goal()
	except Exception:
		start, goal = (83.94, 59.97, 1.50), (70.01, 72.0, 0.0)

	print(f"Start: {start}, Goal: {goal}")

	planner = MPPIPlanner(
		mp,
		dt=0.25,
		horizon_steps=45,
		num_rollouts=260,
		num_iters=10,
		lambda_=9.0,
		max_curvature=0.05,
		v_max=16.0,
		allow_reverse=True,
		penalty_weight=0.5,
		viz_live=True,
		viz_every=2,
		timeout=60,
	)
	path = planner.plan(start, goal)
	if path:
		try:
			mp.show_map_live_update(path)
		except Exception:
			pass
		print(f"MPPI path len: {len(path)}")
		if hasattr(mp, 'save_fig'):
			time_str = time.strftime("%Y%m%d_%H%M%S")
			mp.save_fig(f"./img/mppi_{time_str}.png")
	else:
		print("MPPI failed", getattr(planner, 'last_info', None))
	if hasattr(mp, "show_map_live_end"):
		mp.show_map_live_end()
