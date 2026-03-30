"""iLQR.py — iterative Linear Quadratic Regulator (iLQR) trajectory optimizer.

Aligned with this repository's planner templates (`rs_astar.py`, `kpiece.py`, `mppi.py`):
- State pose: (x, y, yaw) in MapBase units (cm, rad)
- Collision checking: prefer `MapBase.is_pose_traversable()`; fallback to vehicle box collision
- Optional soft penalty: uses `MapBase.soft_penalty_map` when available
- Public API: `iLQRPlanner.plan(start, goal)` returns [(x, y, yaw), ...] or None

iLQR is a *local* optimizer. For robustness, this implementation supports seeding the
initial trajectory from RSA* (if available) or from a simple goal-directed heuristic.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from map import MapBase
from reeds_shepp import plan_rs_path

try:
	from rs_astar import RSAStarPlanner
except Exception:  # pragma: no cover
	RSAStarPlanner = None  # type: ignore[assignment]


Pose = Tuple[float, float, float]


def _normalize_angle(th: float) -> float:
	return (th + math.pi) % (2.0 * math.pi) - math.pi


@dataclass
class iLQRWeights:
	# running costs
	track_xy: float = 0.15
	track_yaw: float = 0.02  # uses (1 - cos(yaw-yg))
	control: float = 0.002
	obstacle: float = 1.0
	bounds: float = 1e6
	collision: float = 1e7

	# terminal costs
	term_xy: float = 12.0
	term_yaw: float = 2.0


class iLQRPlanner:
	"""iLQR trajectory optimizer for a kinematic car-like model.

	State: x = [x, y, yaw]
	Control: u = [v, kappa]

	Dynamics:
	  x'   = x + v*cos(yaw)*dt
	  y'   = y + v*sin(yaw)*dt
	  yaw' = yaw + v*kappa*dt
	"""

	def __init__(
		self,
		map_obj: MapBase,
		dt: float = 0.25,
		horizon_steps: int = 60,
		max_iters: int = 35,
		max_curvature: float = 0.05,
		v_max: float = 16.0,
		allow_reverse: bool = True,
		v_min: Optional[float] = None,
		weights: Optional[iLQRWeights] = None,
		goal_xy_tol: float = 3.0,
		goal_yaw_tol: float = math.radians(12.0),
		reg_min: float = 1e-6,
		reg_max: float = 1e6,
		reg_factor: float = 10.0,
		line_search_alphas: Optional[List[float]] = None,
		penalty_weight: float = 0.5,
		seed_from_rs_astar: bool = True,
		rs_step_len: float = 2.0,
		rs_substeps: int = 5,
		rs_timeout: int = 30,
		viz_live: bool = False,
		viz_every: int = 5,
		timeout: int = 60,
		seed: Optional[int] = None,
	) -> None:
		self.map = map_obj
		self.dt = float(dt)
		self.N = max(10, int(horizon_steps))
		self.max_iters = max(1, int(max_iters))
		self.kappa_max = float(max_curvature)
		self.v_max = float(v_max)
		self.allow_reverse = bool(allow_reverse)
		if v_min is None:
			self.v_min = -self.v_max if self.allow_reverse else 0.0
		else:
			self.v_min = float(v_min)
		self.weights = weights if weights is not None else iLQRWeights()

		self.goal_xy_tol = float(goal_xy_tol)
		self.goal_yaw_tol = float(goal_yaw_tol)

		self.reg_min = float(reg_min)
		self.reg_max = float(reg_max)
		self.reg_factor = float(reg_factor)
		self.line_search_alphas = line_search_alphas or [1.0, 0.5, 0.25, 0.1, 0.05, 0.02]

		self.penalty_weight = float(penalty_weight)
		self._penalty_map = getattr(self.map, "soft_penalty_map", None)

		self.seed_from_rs_astar = bool(seed_from_rs_astar)
		self.rs_step_len = float(rs_step_len)
		self.rs_substeps = max(2, int(rs_substeps))
		self.rs_timeout = int(rs_timeout)

		self.viz_live = bool(viz_live)
		self.viz_every = max(1, int(viz_every))
		self.timeout = int(timeout)

		self.W = float(getattr(self.map, "transform_width", 100.0))
		self.H = float(getattr(self.map, "transform_height", 100.0))

		self._rng = np.random.default_rng(seed)
		self.last_info: dict = {
			"reached": False,
			"reason": "not_started",
			"iters": 0,
			"time_sec": 0.0,
			"final_dist": None,
			"final_yaw_err": None,
			"final_cost": None,
		}

		# Map resolution for numerical gradients
		self._pixel_res_x = float(getattr(self.map, "pixel_resolution_x", 1.0))
		self._pixel_res_y = float(getattr(self.map, "pixel_resolution_y", 1.0))
		self._obs_eps = float(0.5 * min(self._pixel_res_x, self._pixel_res_y))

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

	def _penalty_grad_xy(self, x: float, y: float) -> Tuple[float, float]:
		"""Numerical grad of penalty map in world coordinates."""
		eps = max(1e-6, self._obs_eps)
		px1 = self._penalty_at(x + eps, y)
		px0 = self._penalty_at(x - eps, y)
		py1 = self._penalty_at(x, y + eps)
		py0 = self._penalty_at(x, y - eps)
		return (px1 - px0) / (2.0 * eps), (py1 - py0) / (2.0 * eps)

	# ---------- Dynamics & linearization ----------
	def _clip_u(self, u: np.ndarray) -> np.ndarray:
		uu = u.copy()
		uu[..., 0] = np.clip(uu[..., 0], self.v_min, self.v_max)
		uu[..., 1] = np.clip(uu[..., 1], -self.kappa_max, self.kappa_max)
		return uu

	def _step(self, x: np.ndarray, u: np.ndarray) -> np.ndarray:
		px, py, yaw = float(x[0]), float(x[1]), float(x[2])
		v, kappa = float(u[0]), float(u[1])
		nx = px + v * math.cos(yaw) * self.dt
		ny = py + v * math.sin(yaw) * self.dt
		nyaw = _normalize_angle(yaw + v * kappa * self.dt)
		return np.asarray([nx, ny, nyaw], dtype=float)

	def _is_state_feasible(self, x: np.ndarray) -> bool:
		px, py, yaw = float(x[0]), float(x[1]), float(x[2])
		if not self._in_bounds(px, py):
			return False
		return self._is_pose_free(px, py, _normalize_angle(yaw))

	def _is_transition_feasible(self, x0: np.ndarray, x1: np.ndarray) -> bool:
		"""Dense feasibility check along a state transition to avoid tunneling."""
		x0x, x0y, x0yaw = float(x0[0]), float(x0[1]), _normalize_angle(float(x0[2]))
		x1x, x1y, x1yaw = float(x1[0]), float(x1[1]), _normalize_angle(float(x1[2]))

		if (not self._is_state_feasible(np.asarray([x0x, x0y, x0yaw], dtype=float)) or
			not self._is_state_feasible(np.asarray([x1x, x1y, x1yaw], dtype=float))):
			return False

		dist = math.hypot(x1x - x0x, x1y - x0y)
		dyaw = abs(_normalize_angle(x1yaw - x0yaw))
		base_step = max(0.2, 0.5 * min(self._pixel_res_x, self._pixel_res_y))
		n_by_dist = int(math.ceil(dist / base_step))
		n_by_yaw = int(math.ceil(dyaw / math.radians(5.0)))
		n = max(2, n_by_dist, n_by_yaw)

		for i in range(1, n):
			a = i / n
			x = x0x * (1.0 - a) + x1x * a
			y = x0y * (1.0 - a) + x1y * a
			yaw = _normalize_angle(x0yaw + _normalize_angle(x1yaw - x0yaw) * a)
			if (not self._in_bounds(x, y)) or (not self._is_pose_free(x, y, yaw)):
				return False
		return True

	def _is_traj_feasible(self, X: np.ndarray) -> bool:
		if X.shape[0] == 0:
			return False
		for i in range(X.shape[0]):
			if not self._is_state_feasible(X[i]):
				return False
		for i in range(X.shape[0] - 1):
			if not self._is_transition_feasible(X[i], X[i + 1]):
				return False
		return True

	def _attempt_rs_connect(self, cur: Pose, goal: Pose) -> Optional[List[Pose]]:
		"""Try a final RS connection from current terminal state to goal."""
		try:
			rs_path = plan_rs_path(
				self.map,
				cur,
				goal,
				maxc=self.kappa_max,
				step_size=self.rs_step_len,
				penalty_weight=self.penalty_weight,
			)
		except Exception:
			return None
		if not rs_path or len(rs_path) < 2:
			return None

		for p in rs_path:
			x, y, yaw = float(p[0]), float(p[1]), _normalize_angle(float(p[2]))
			if (not self._in_bounds(x, y)) or (not self._is_pose_free(x, y, yaw)):
				return None

		arr = np.asarray([(float(p[0]), float(p[1]), _normalize_angle(float(p[2]))) for p in rs_path], dtype=float)
		if not self._is_traj_feasible(arr):
			return None
		return [(float(p[0]), float(p[1]), _normalize_angle(float(p[2]))) for p in rs_path]

	def _lin_dyn(self, x: np.ndarray, u: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
		yaw = float(x[2])
		v = float(u[0])
		kappa = float(u[1])
		A = np.eye(3, dtype=float)
		A[0, 2] = -v * math.sin(yaw) * self.dt
		A[1, 2] = v * math.cos(yaw) * self.dt
		B = np.zeros((3, 2), dtype=float)
		B[0, 0] = math.cos(yaw) * self.dt
		B[1, 0] = math.sin(yaw) * self.dt
		B[2, 0] = kappa * self.dt
		B[2, 1] = v * self.dt
		return A, B

	# ---------- Cost & derivatives ----------
	def _cost_stage(self, x: np.ndarray, u: np.ndarray, goal: np.ndarray) -> float:
		w = self.weights
		px, py, yaw = float(x[0]), float(x[1]), float(x[2])
		if not self._in_bounds(px, py):
			return w.bounds
		if not self._is_pose_free(px, py, _normalize_angle(yaw)):
			return w.collision

		dx = px - float(goal[0])
		dy = py - float(goal[1])
		cost = 0.0
		cost += w.track_xy * (dx * dx + dy * dy)
		# smooth yaw cost: 1 - cos(dyaw)
		dyaw = _normalize_angle(yaw - float(goal[2]))
		cost += w.track_yaw * (1.0 - math.cos(dyaw))
		# control effort
		v = float(u[0])
		k = float(u[1])
		cost += w.control * (v * v + k * k)
		# obstacle soft penalty
		if w.obstacle > 1e-12:
			cost += w.obstacle * self.penalty_weight * self._penalty_at(px, py)
		return float(cost)

	def _cost_terminal(self, x: np.ndarray, goal: np.ndarray) -> float:
		w = self.weights
		px, py, yaw = float(x[0]), float(x[1]), float(x[2])
		if not self._in_bounds(px, py):
			return w.bounds
		if not self._is_pose_free(px, py, _normalize_angle(yaw)):
			return w.collision

		dx = px - float(goal[0])
		dy = py - float(goal[1])
		dyaw = _normalize_angle(yaw - float(goal[2]))
		cost = w.term_xy * (dx * dx + dy * dy) + w.term_yaw * (1.0 - math.cos(dyaw))
		if w.obstacle > 1e-12:
			cost += w.obstacle * self.penalty_weight * self._penalty_at(px, py)
		return float(cost)

	def _stage_derivatives(self, x: np.ndarray, u: np.ndarray, goal: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
		"""Return (l_x, l_u, l_xx, l_uu). l_ux assumed 0."""
		w = self.weights
		px, py, yaw = float(x[0]), float(x[1]), float(x[2])
		v, k = float(u[0]), float(u[1])

		# bounds/collision: give big constant cost, zero derivatives (non-smooth area)
		if (not self._in_bounds(px, py)) or (not self._is_pose_free(px, py, _normalize_angle(yaw))):
			lx = np.zeros(3, dtype=float)
			lu = np.zeros(2, dtype=float)
			lxx = np.zeros((3, 3), dtype=float)
			luu = np.zeros((2, 2), dtype=float)
			return lx, lu, lxx, luu

		dx = px - float(goal[0])
		dy = py - float(goal[1])
		dyaw = _normalize_angle(yaw - float(goal[2]))

		lx = np.zeros(3, dtype=float)
		lx[0] = 2.0 * w.track_xy * dx
		lx[1] = 2.0 * w.track_xy * dy
		# d/dyaw of (1 - cos(dyaw)) is sin(dyaw)
		lx[2] = w.track_yaw * math.sin(dyaw)

		lu = np.zeros(2, dtype=float)
		lu[0] = 2.0 * w.control * v
		lu[1] = 2.0 * w.control * k

		lxx = np.zeros((3, 3), dtype=float)
		lxx[0, 0] = 2.0 * w.track_xy
		lxx[1, 1] = 2.0 * w.track_xy
		# second derivative of (1 - cos) is cos
		lxx[2, 2] = w.track_yaw * math.cos(dyaw)

		luu = np.zeros((2, 2), dtype=float)
		luu[0, 0] = 2.0 * w.control
		luu[1, 1] = 2.0 * w.control

		# obstacle term: numeric gradient on x,y only (approx Hessian as 0)
		if w.obstacle > 1e-12 and self._penalty_map is not None:
			gx, gy = self._penalty_grad_xy(px, py)
			lx[0] += w.obstacle * self.penalty_weight * gx
			lx[1] += w.obstacle * self.penalty_weight * gy
		return lx, lu, lxx, luu

	def _terminal_derivatives(self, x: np.ndarray, goal: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
		"""Return (lf_x, lf_xx)."""
		w = self.weights
		px, py, yaw = float(x[0]), float(x[1]), float(x[2])
		if (not self._in_bounds(px, py)) or (not self._is_pose_free(px, py, _normalize_angle(yaw))):
			return np.zeros(3, dtype=float), np.zeros((3, 3), dtype=float)

		dx = px - float(goal[0])
		dy = py - float(goal[1])
		dyaw = _normalize_angle(yaw - float(goal[2]))

		lx = np.zeros(3, dtype=float)
		lx[0] = 2.0 * w.term_xy * dx
		lx[1] = 2.0 * w.term_xy * dy
		lx[2] = w.term_yaw * math.sin(dyaw)

		lxx = np.zeros((3, 3), dtype=float)
		lxx[0, 0] = 2.0 * w.term_xy
		lxx[1, 1] = 2.0 * w.term_xy
		lxx[2, 2] = w.term_yaw * math.cos(dyaw)

		if w.obstacle > 1e-12 and self._penalty_map is not None:
			gx, gy = self._penalty_grad_xy(px, py)
			lx[0] += w.obstacle * self.penalty_weight * gx
			lx[1] += w.obstacle * self.penalty_weight * gy
		return lx, lxx

	# ---------- Rollout / seeding ----------
	def _rollout(self, x0: np.ndarray, U: np.ndarray) -> np.ndarray:
		X = np.zeros((self.N + 1, 3), dtype=float)
		X[0] = x0
		for t in range(self.N):
			X[t + 1] = self._step(X[t], U[t])
		return X

	def _total_cost(self, X: np.ndarray, U: np.ndarray, goal: np.ndarray) -> float:
		# Hard feasibility gate: any collision/out-of-bounds is treated as invalid.
		# This prevents iLQR from returning trajectories that cut through obstacles.
		if not self._is_traj_feasible(X):
			return float(self.weights.collision)
		c = 0.0
		for t in range(self.N):
			c += self._cost_stage(X[t], U[t], goal)
		c += self._cost_terminal(X[self.N], goal)
		return float(c)

	def _seed_controls_heuristic(self, start: Pose, goal: Pose) -> np.ndarray:
		sx, sy, syaw = start
		gx, gy, gyaw = goal
		dx = gx - sx
		dy = gy - sy
		dist = math.hypot(dx, dy)
		bearing = math.atan2(dy, dx)
		yaw_to_goal = _normalize_angle(bearing - syaw)
		# choose speed so that expected travel over horizon roughly matches distance
		T = max(1e-6, self.N * self.dt)
		v0 = float(np.clip(dist / T, -0.7 * self.v_max, 0.7 * self.v_max))
		if not self.allow_reverse:
			v0 = max(0.0, v0)
		if self.allow_reverse and abs(yaw_to_goal) > math.radians(110.0):
			v0 = -max(2.0, 0.35 * self.v_max)
		k0 = 0.0
		if dist > 1e-3:
			k0 = float(np.clip(yaw_to_goal / dist, -self.kappa_max, self.kappa_max))
		U = np.zeros((self.N, 2), dtype=float)
		U[:, 0] = v0
		for t in range(self.N):
			alpha = 1.0 - (t / max(1, self.N - 1))
			U[t, 1] = alpha * k0
		return self._clip_u(U)

	def _seed_from_path(self, start: Pose, goal: Pose) -> Optional[np.ndarray]:
		if (RSAStarPlanner is None) or (not self.seed_from_rs_astar):
			return None
		try:
			planner = RSAStarPlanner(
				self.map,
				max_curvature=self.kappa_max,
				step_len=self.rs_step_len,
				substeps=self.rs_substeps,
				allow_reverse=self.allow_reverse,
				timeout=self.rs_timeout,
				viz_live=False,
				penalty_weight=self.penalty_weight,
			)
			path = planner.plan(start, goal)
		except Exception:
			return None
		if not path or len(path) < 3:
			return None

		# resample to N+1 states by arc-length
		xs = np.asarray([p[0] for p in path], dtype=float)
		ys = np.asarray([p[1] for p in path], dtype=float)
		s = np.zeros(xs.shape[0], dtype=float)
		for i in range(1, xs.shape[0]):
			s[i] = s[i - 1] + math.hypot(float(xs[i] - xs[i - 1]), float(ys[i] - ys[i - 1]))
		if float(s[-1]) <= 1e-6:
			return None
		targets = np.linspace(0.0, float(s[-1]), self.N + 1)
		xr = np.interp(targets, s, xs)
		yr = np.interp(targets, s, ys)

		# yaw from finite differences
		yaw = np.zeros(self.N + 1, dtype=float)
		yaw[0] = float(start[2])
		yaw[-1] = float(goal[2])
		for i in range(1, self.N):
			dx = xr[i + 1] - xr[i - 1]
			dy = yr[i + 1] - yr[i - 1]
			yaw[i] = math.atan2(float(dy), float(dx))
		# build U by matching displacements
		U = np.zeros((self.N, 2), dtype=float)
		for t in range(self.N):
			dx = float(xr[t + 1] - xr[t])
			dy = float(yr[t + 1] - yr[t])
			ds = math.hypot(dx, dy)
			v = ds / max(1e-9, self.dt)
			# infer direction by dot(displacement, heading)
			hx, hy = math.cos(float(yaw[t])), math.sin(float(yaw[t]))
			if self.allow_reverse and (dx * hx + dy * hy) < 0.0:
				v = -v
			dyaw = _normalize_angle(float(yaw[t + 1] - yaw[t]))
			kappa = 0.0
			if abs(v) > 1e-6:
				kappa = dyaw / (v * self.dt)
			U[t, 0] = v
			U[t, 1] = kappa
		return self._clip_u(U)

	# ---------- Main API ----------
	def plan(self, start: Pose, goal: Pose, return_best_effort: bool = False) -> Optional[List[Pose]]:
		sx, sy, syaw = start
		gx, gy, gyaw = goal
		if not self._in_bounds(sx, sy) or not self._in_bounds(gx, gy):
			self.last_info = {"reached": False, "reason": "out_of_bounds", "iters": 0, "time_sec": 0.0, "final_dist": None, "final_yaw_err": None, "final_cost": None}
			return None
		if not self._is_pose_free(sx, sy, syaw) or not self._is_pose_free(gx, gy, gyaw):
			self.last_info = {"reached": False, "reason": "start_or_goal_in_collision", "iters": 0, "time_sec": 0.0, "final_dist": None, "final_yaw_err": None, "final_cost": None}
			return None

		x0 = np.asarray([sx, sy, float(syaw)], dtype=float)
		g = np.asarray([gx, gy, float(gyaw)], dtype=float)

		U = self._seed_from_path(start, goal)
		if U is None:
			U = self._seed_controls_heuristic(start, goal)

		X = self._rollout(x0, U)
		# If the heuristic seed is infeasible, try to fall back to RSA* seed even if disabled.
		if not self._is_traj_feasible(X) and RSAStarPlanner is not None:
			try_U = self._seed_from_path(start, goal)
			if try_U is not None:
				U = try_U
				X = self._rollout(x0, U)
		cost = self._total_cost(X, U, g)

		if self.viz_live and hasattr(self.map, "show_map_live_begin"):
			try:
				self.map.show_map_live_begin(viz=True)
			except Exception:
				pass

		st_time = time.time()
		mu = self.reg_min
		best_X = X.copy()
		best_U = U.copy()
		best_cost = float(cost)
		reason = "max_iters"
		iters_done = 0

		for it in range(self.max_iters):
			iters_done = it + 1
			if (time.time() - st_time) > self.timeout:
				reason = "timeout"
				break

			# backward pass
			Vx, Vxx = self._terminal_derivatives(X[self.N], g)
			K_list = np.zeros((self.N, 2, 3), dtype=float)
			k_list = np.zeros((self.N, 2), dtype=float)

			diverged = False
			for t in range(self.N - 1, -1, -1):
				A, B = self._lin_dyn(X[t], U[t])
				lx, lu, lxx, luu = self._stage_derivatives(X[t], U[t], g)

				Qx = lx + A.T @ Vx
				Qu = lu + B.T @ Vx
				Qxx = lxx + A.T @ Vxx @ A
				Quu = luu + B.T @ Vxx @ B
				Qux = B.T @ Vxx @ A

				# regularize Quu
				Quu_reg = Quu + mu * np.eye(2)
				try:
					inv_Quu = np.linalg.inv(Quu_reg)
				except np.linalg.LinAlgError:
					diverged = True
					break

				kt = -inv_Quu @ Qu
				Kt = -inv_Quu @ Qux
				k_list[t] = kt
				K_list[t] = Kt

				Vx = Qx + Kt.T @ Quu_reg @ kt + Kt.T @ Qu + Qux.T @ kt
				Vxx = Qxx + Kt.T @ Quu_reg @ Kt + Kt.T @ Qux + Qux.T @ Kt
				Vxx = 0.5 * (Vxx + Vxx.T)

			if diverged:
				mu = min(self.reg_max, mu * self.reg_factor)
				continue

			# forward pass with line search
			accepted = False
			for alpha in self.line_search_alphas:
				Xn = np.zeros_like(X)
				Un = np.zeros_like(U)
				Xn[0] = x0
				for t in range(self.N):
					dx = Xn[t] - X[t]
					ut = U[t] + alpha * k_list[t] + K_list[t] @ dx
					ut = self._clip_u(ut)
					Un[t] = ut
					Xn[t + 1] = self._step(Xn[t], ut)

					# Hard feasibility check (dense on transition): reject early
					if not self._is_transition_feasible(Xn[t], Xn[t + 1]):
						Xn = None  # type: ignore[assignment]
						break

				if Xn is None:
					continue

				cn = self._total_cost(Xn, Un, g)
				if cn < best_cost - 1e-9:
					accepted = True
					X = Xn
					U = Un
					cost = cn
					best_cost = float(cn)
					best_X = X.copy()
					best_U = U.copy()
					mu = max(self.reg_min, mu / self.reg_factor)
					break

			if not accepted:
				mu = min(self.reg_max, mu * self.reg_factor)

			if self.viz_live and hasattr(self.map, "show_map_live_update") and (it % self.viz_every == 0):
				try:
					self.map.show_map_live_update([(float(best_X[i, 0]), float(best_X[i, 1]), _normalize_angle(float(best_X[i, 2]))) for i in range(self.N + 1)])
				except Exception:
					pass

		# evaluate reach condition on best
		xf = best_X[self.N]
		dist = math.hypot(float(xf[0] - g[0]), float(xf[1] - g[1]))
		yaw_err = abs(_normalize_angle(float(xf[2] - g[2])))
		feasible = self._is_traj_feasible(best_X)
		reached = (dist <= self.goal_xy_tol) and (yaw_err <= self.goal_yaw_tol)
		path = [(float(best_X[i, 0]), float(best_X[i, 1]), _normalize_angle(float(best_X[i, 2]))) for i in range(self.N + 1)]

		# If iLQR itself doesn't reach the goal, try a final RS terminal connection.
		if (not reached) and feasible:
			rs_tail = self._attempt_rs_connect(path[-1], goal)
			if rs_tail is not None and len(rs_tail) >= 2:
				cand_path = path + rs_tail[1:]
				cand_arr = np.asarray(cand_path, dtype=float)
				if self._is_traj_feasible(cand_arr):
					path = cand_path
					xf = cand_arr[-1]
					dist = math.hypot(float(xf[0] - g[0]), float(xf[1] - g[1]))
					yaw_err = abs(_normalize_angle(float(xf[2] - g[2])))
					feasible = True
					reached = (dist <= self.goal_xy_tol) and (yaw_err <= self.goal_yaw_tol)
					if reached:
						reason = "rs_connected"
		if reached and feasible:
			reason = "reached"
		elif not feasible:
			reason = "infeasible"
		self.last_info = {
			"reached": bool(reached),
			"reason": reason,
			"iters": int(iters_done),
			"time_sec": float(time.time() - st_time),
			"final_dist": float(dist),
			"final_yaw_err": float(yaw_err),
			"final_cost": float(best_cost),
		}

		if reached and feasible:
			return path
		# Only return best-effort when it is still feasible.
		if return_best_effort and feasible:
			return path
		return None


def ilqr(
	map_obj: MapBase,
	start: Pose,
	goal: Pose,
	max_curvature: float = 0.05,
	dt: float = 0.25,
	horizon_steps: int = 60,
	v_max: float = 16.0,
	allow_reverse: bool = True,
	penalty_weight: float = 0.5,
	viz_live: bool = False,
	viz_every: int = 5,
	timeout: int = 60,
	return_best_effort: bool = False,
) -> Optional[List[Pose]]:
	planner = iLQRPlanner(
		map_obj,
		dt=dt,
		horizon_steps=horizon_steps,
		max_curvature=max_curvature,
		v_max=v_max,
		allow_reverse=allow_reverse,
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
	try:
		start, goal = sampler.sample_start_and_goal()
	except Exception:
		start, goal = (83.94, 59.97, 1.50), (70.01, 72.0, 0.0)

	print(f"Start: {start}, Goal: {goal}")
	planner = iLQRPlanner(
		mp,
		dt=0.25,
		horizon_steps=70,
		max_iters=35,
		max_curvature=0.05,
		v_max=16.0,
		allow_reverse=True,
		penalty_weight=0.5,
		viz_live=True,
		viz_every=2,
		timeout=60,
		seed_from_rs_astar=True,
	)
	path = planner.plan(start, goal, return_best_effort=False)
	if path:
		try:
			mp.show_map_live_update(path)
		except Exception:
			pass
		print("iLQR info:", planner.last_info)
		if hasattr(mp, 'save_fig'):
			time_str = time.strftime("%Y%m%d_%H%M%S")
			mp.save_fig(f"./img/ilqr_{time_str}.png")
	else:
		print("iLQR failed", planner.last_info)
	if hasattr(mp, "show_map_live_end"):
		mp.show_map_live_end()
