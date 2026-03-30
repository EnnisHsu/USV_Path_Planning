"""nlp.py — Nonlinear-programming-style path refinement

This module is intentionally aligned with the project's `rs_astar.py` style:
- Inputs/outputs use the same pose tuple format: (x, y, yaw) in map units (cm, rad).
- Collision checking uses `MapBase.is_pose_traversable()` when available, falling back
  to vehicle box intersection checks.

The implementation here is a lightweight, dependency-free optimizer (no SciPy):
- Build an initial feasible path (typically from `RSAStarPlanner`).
- Resample to roughly uniform spacing.
- Iteratively refine intermediate waypoints with a CHOMP-like objective:
  smoothness + reference-to-initial + obstacle soft-penalty.

Notes
- This is not a full constrained NLP solver; hard constraints are handled by
  projection/backtracking + final collision validation.
- Best used with `MapBase(enable_dual_inflation=True)` so that `soft_penalty_map`
  is available and provides meaningful gradients.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from map import MapBase
from rs_astar import RSAStarPlanner


Pose = Tuple[float, float, float]


def _normalize_angle(th: float) -> float:
	return (th + math.pi) % (2.0 * math.pi) - math.pi


def _finite_diff_heading(xs: np.ndarray, ys: np.ndarray, start_yaw: float, goal_yaw: float) -> np.ndarray:
	n = int(xs.shape[0])
	psi = np.zeros(n, dtype=float)
	if n == 0:
		return psi
	if n == 1:
		psi[0] = float(start_yaw)
		return psi

	psi[0] = float(start_yaw)
	psi[-1] = float(goal_yaw)
	for i in range(1, n - 1):
		dx = xs[i + 1] - xs[i - 1]
		dy = ys[i + 1] - ys[i - 1]
		psi[i] = math.atan2(float(dy), float(dx))
	# unwrap to keep continuity
	for i in range(1, n):
		d = _normalize_angle(float(psi[i] - psi[i - 1]))
		psi[i] = float(psi[i - 1] + d)
	# normalize
	for i in range(n):
		psi[i] = _normalize_angle(float(psi[i]))
	psi[0] = _normalize_angle(float(start_yaw))
	psi[-1] = _normalize_angle(float(goal_yaw))
	return psi


def _arclength(xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
	if xs.size == 0:
		return np.asarray([], dtype=float)
	s = np.zeros(xs.shape[0], dtype=float)
	for i in range(1, xs.shape[0]):
		dx = xs[i] - xs[i - 1]
		dy = ys[i] - ys[i - 1]
		s[i] = s[i - 1] + math.hypot(float(dx), float(dy))
	return s


def _resample_by_s(path: List[Pose], step: float) -> List[Pose]:
	if not path:
		return []
	if len(path) < 2 or step <= 1e-6:
		return path[:]

	xs = np.asarray([p[0] for p in path], dtype=float)
	ys = np.asarray([p[1] for p in path], dtype=float)
	start_yaw = float(path[0][2])
	goal_yaw = float(path[-1][2])
	s = _arclength(xs, ys)
	if float(s[-1]) <= 1e-6:
		return path[:]

	targets = np.arange(0.0, float(s[-1]) + 1e-9, float(step), dtype=float)
	if targets.size == 0 or float(targets[-1]) < float(s[-1]):
		targets = np.append(targets, float(s[-1]))

	xr = np.interp(targets, s, xs)
	yr = np.interp(targets, s, ys)
	psir = _finite_diff_heading(xr, yr, start_yaw=start_yaw, goal_yaw=goal_yaw)
	return [(float(x), float(y), float(yaw)) for x, y, yaw in zip(xr, yr, psir)]


@dataclass
class NLPCostWeights:
	smooth: float = 1.0
	length: float = 0.05
	ref: float = 0.5
	obstacle: float = 1.0


class NLPPlanner:
	"""Path refinement planner using a lightweight NLP-style optimizer."""

	def __init__(
		self,
		map_obj: MapBase,
		max_curvature: float = 0.05,
		step_len: float = 2.0,
		substeps: int = 5,
		timeout: int = 30,
		viz_live: bool = False,
		viz_every: int = 40,
		weights: Optional[NLPCostWeights] = None,
		iters: int = 200,
		lr: float = 0.15,
		obstacle_eps: Optional[float] = None,
		accept_collision_free_only: bool = True,
		seed_path_from_astar: bool = True,
		astar_allow_reverse: bool = True,
		astar_reverse_penalty: float = 1.2,
		penalty_weight_for_seed: float = 0.5,
	) -> None:
		self.map = map_obj
		self.kappa_max = float(max_curvature)
		self.step_len = float(step_len)
		self.substeps = max(2, int(substeps))
		self.timeout = int(timeout)
		self.viz_live = bool(viz_live)
		self.viz_every = max(1, int(viz_every))

		self.weights = weights if weights is not None else NLPCostWeights()
		self.iters = max(1, int(iters))
		self.lr = float(lr)

		self.W = float(getattr(self.map, "transform_width", 100.0))
		self.H = float(getattr(self.map, "transform_height", 100.0))

		self._penalty_map = getattr(self.map, "soft_penalty_map", None)
		self._pixel_res_x = float(getattr(self.map, "pixel_resolution_x", 1.0))
		self._pixel_res_y = float(getattr(self.map, "pixel_resolution_y", 1.0))
		self._obstacle_eps = float(obstacle_eps) if obstacle_eps is not None else float(0.5 * min(self._pixel_res_x, self._pixel_res_y))

		self.accept_collision_free_only = bool(accept_collision_free_only)
		self.seed_path_from_astar = bool(seed_path_from_astar)
		self.astar_allow_reverse = bool(astar_allow_reverse)
		self.astar_reverse_penalty = float(astar_reverse_penalty)
		self.penalty_weight_for_seed = float(penalty_weight_for_seed)

	# ---------- geometry / collision helpers ----------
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

	def _is_path_free(self, path: List[Pose]) -> bool:
		for (x, y, yaw) in path:
			if not self._in_bounds(x, y):
				return False
			if not self._is_pose_free(x, y, yaw):
				return False
		return True

	# ---------- penalty sampling ----------
	def _penalty_bilinear(self, x: float, y: float) -> float:
		"""Sample `soft_penalty_map` with bilinear interpolation in world coords."""
		if self._penalty_map is None:
			return 0.0
		try:
			pm = self._penalty_map
			h, w = pm.shape
			# world (cm) -> fractional (row, col)
			rf = y / max(self._pixel_res_y, 1e-9)
			cf = x / max(self._pixel_res_x, 1e-9)
			r0 = int(math.floor(rf))
			c0 = int(math.floor(cf))
			r1 = r0 + 1
			c1 = c0 + 1
			# clamp for safe indexing
			r0c = max(0, min(h - 1, r0))
			r1c = max(0, min(h - 1, r1))
			c0c = max(0, min(w - 1, c0))
			c1c = max(0, min(w - 1, c1))
			tr = rf - r0
			tc = cf - c0

			p00 = float(pm[r0c, c0c])
			p01 = float(pm[r0c, c1c])
			p10 = float(pm[r1c, c0c])
			p11 = float(pm[r1c, c1c])
			p0 = (1.0 - tc) * p00 + tc * p01
			p1 = (1.0 - tc) * p10 + tc * p11
			return (1.0 - tr) * p0 + tr * p1
		except Exception:
			return 0.0

	def _penalty_grad(self, x: float, y: float) -> Tuple[float, float]:
		"""Numerical gradient of penalty map in world coordinates."""
		eps = max(1e-6, self._obstacle_eps)
		px1 = self._penalty_bilinear(x + eps, y)
		px0 = self._penalty_bilinear(x - eps, y)
		py1 = self._penalty_bilinear(x, y + eps)
		py0 = self._penalty_bilinear(x, y - eps)
		return (px1 - px0) / (2.0 * eps), (py1 - py0) / (2.0 * eps)

	# ---------- optimization core ----------
	def _compute_cost(self, xs: np.ndarray, ys: np.ndarray, x0: np.ndarray, y0: np.ndarray) -> float:
		w = self.weights
		n = int(xs.shape[0])
		if n < 3:
			return 0.0

		# smoothness: sum ||p_{i-1} - 2 p_i + p_{i+1}||^2
		ddx = xs[:-2] - 2.0 * xs[1:-1] + xs[2:]
		ddy = ys[:-2] - 2.0 * ys[1:-1] + ys[2:]
		smooth = float(np.sum(ddx * ddx + ddy * ddy))

		# length regularization: sum ||p_{i+1} - p_i||^2
		dx = xs[1:] - xs[:-1]
		dy = ys[1:] - ys[:-1]
		length = float(np.sum(dx * dx + dy * dy))

		# reference: keep close to initial
		ref = float(np.sum((xs - x0) ** 2 + (ys - y0) ** 2))

		# obstacle: sum penalty
		obst = 0.0
		if w.obstacle > 1e-12 and self._penalty_map is not None:
			for i in range(n):
				obst += self._penalty_bilinear(float(xs[i]), float(ys[i]))

		return w.smooth * smooth + w.length * length + w.ref * ref + w.obstacle * obst

	def _optimize_positions(
		self,
		path: List[Pose],
		start: Pose,
		goal: Pose,
	) -> List[Pose]:
		if len(path) < 3:
			return path

		# resample to avoid uneven spacing / make gradients stable
		path = _resample_by_s(path, step=self.step_len)
		if len(path) < 3:
			return path

		n = len(path)
		xs = np.asarray([p[0] for p in path], dtype=float)
		ys = np.asarray([p[1] for p in path], dtype=float)
		x0 = xs.copy()
		y0 = ys.copy()

		# endpoints fixed
		xs[0], ys[0] = float(start[0]), float(start[1])
		xs[-1], ys[-1] = float(goal[0]), float(goal[1])

		st = time.time()
		last_cost = self._compute_cost(xs, ys, x0, y0)

		for it in range(self.iters):
			if (time.time() - st) > self.timeout:
				break

			# compute yaw from current geometry for collision checks
			psi = _finite_diff_heading(xs, ys, start_yaw=float(start[2]), goal_yaw=float(goal[2]))

			grad_x = np.zeros(n, dtype=float)
			grad_y = np.zeros(n, dtype=float)

			# smoothness gradient: 2 * A^T A p (with A being second-difference)
			# implement per-index contributions for i=1..n-2
			if self.weights.smooth > 1e-12 and n >= 3:
				for i in range(1, n - 1):
					# second difference centered at i
					x_im1 = xs[i - 1]
					x_i = xs[i]
					x_ip1 = xs[i + 1]
					y_im1 = ys[i - 1]
					y_i = ys[i]
					y_ip1 = ys[i + 1]
					ddx = x_im1 - 2.0 * x_i + x_ip1
					ddy = y_im1 - 2.0 * y_i + y_ip1

					# gradient of ||dd||^2 wrt neighbors
					grad_x[i - 1] += 2.0 * ddx
					grad_x[i] += -4.0 * ddx
					grad_x[i + 1] += 2.0 * ddx
					grad_y[i - 1] += 2.0 * ddy
					grad_y[i] += -4.0 * ddy
					grad_y[i + 1] += 2.0 * ddy

				grad_x *= self.weights.smooth
				grad_y *= self.weights.smooth

			# length gradient
			if self.weights.length > 1e-12:
				for i in range(1, n - 1):
					grad_x[i] += 2.0 * self.weights.length * (2.0 * xs[i] - xs[i - 1] - xs[i + 1])
					grad_y[i] += 2.0 * self.weights.length * (2.0 * ys[i] - ys[i - 1] - ys[i + 1])

			# reference gradient
			if self.weights.ref > 1e-12:
				grad_x += 2.0 * self.weights.ref * (xs - x0)
				grad_y += 2.0 * self.weights.ref * (ys - y0)

			# obstacle gradient
			if self.weights.obstacle > 1e-12 and self._penalty_map is not None:
				for i in range(1, n - 1):
					gx, gy = self._penalty_grad(float(xs[i]), float(ys[i]))
					grad_x[i] += self.weights.obstacle * gx
					grad_y[i] += self.weights.obstacle * gy

			# do not move endpoints
			grad_x[0] = 0.0
			grad_y[0] = 0.0
			grad_x[-1] = 0.0
			grad_y[-1] = 0.0

			# normalize step by gradient magnitude for stability
			gnorm = float(np.sqrt(np.mean(grad_x * grad_x + grad_y * grad_y)))
			step_scale = 1.0 if gnorm <= 1e-9 else min(1.0, 1.0 / gnorm)
			lr = self.lr * step_scale

			# backtracking line-search to keep cost decreasing and reduce collisions
			accepted = False
			xs_old = xs.copy()
			ys_old = ys.copy()

			for _ in range(10):
				xs_new = xs_old - lr * grad_x
				ys_new = ys_old - lr * grad_y

				# clamp to bounds
				xs_new = np.clip(xs_new, 0.0, self.W)
				ys_new = np.clip(ys_new, 0.0, self.H)
				xs_new[0], ys_new[0] = xs_old[0], ys_old[0]
				xs_new[-1], ys_new[-1] = xs_old[-1], ys_old[-1]

				# quick collision rejection if requested
				if self.accept_collision_free_only:
					psi_new = _finite_diff_heading(xs_new, ys_new, start_yaw=float(start[2]), goal_yaw=float(goal[2]))
					ok = True
					for i in range(1, n - 1):
						if not self._is_pose_free(float(xs_new[i]), float(ys_new[i]), float(psi_new[i])):
							ok = False
							break
					if not ok:
						lr *= 0.5
						continue

				c = self._compute_cost(xs_new, ys_new, x0, y0)
				if c <= last_cost + 1e-12:
					xs, ys = xs_new, ys_new
					last_cost = c
					accepted = True
					break
				lr *= 0.5

			if not accepted:
				# no progress
				break

			if self.viz_live and hasattr(self.map, "show_map_live_update") and (it % self.viz_every == 0):
				try:
					psi_v = _finite_diff_heading(xs, ys, start_yaw=float(start[2]), goal_yaw=float(goal[2]))
					self.map.show_map_live_update([(float(xs[i]), float(ys[i]), float(psi_v[i])) for i in range(n)])
				except Exception:
					pass

		psi = _finite_diff_heading(xs, ys, start_yaw=float(start[2]), goal_yaw=float(goal[2]))
		out = [(float(xs[i]), float(ys[i]), float(psi[i])) for i in range(n)]
		return out

	# ---------- public API ----------
	def plan(
		self,
		start: Pose,
		goal: Pose,
		init_path: Optional[List[Pose]] = None,
		astar_params: Optional[dict] = None,
	) -> Optional[List[Pose]]:
		"""Plan a refined path.

		- If `init_path` is provided, it is treated as the seed.
		- Else if `seed_path_from_astar` is True, it will call `RSAStarPlanner.plan()`.
		- Otherwise it will directly try a Reeds–Shepp connection via RSA* parameters.
		"""
		sx, sy, syaw = start
		gx, gy, gyaw = goal
		if not self._in_bounds(sx, sy) or not self._in_bounds(gx, gy):
			return None
		if not self._is_pose_free(sx, sy, syaw) or not self._is_pose_free(gx, gy, gyaw):
			return None

		seed = init_path
		if seed is None and self.seed_path_from_astar:
			params = astar_params.copy() if isinstance(astar_params, dict) else {}
			planner = RSAStarPlanner(
				self.map,
				max_curvature=self.kappa_max,
				step_len=self.step_len,
				substeps=self.substeps,
				allow_reverse=self.astar_allow_reverse,
				reverse_penalty=self.astar_reverse_penalty,
				viz_live=params.pop("viz_live", False),
				viz_every=params.pop("viz_every", 60),
				timeout=params.pop("timeout", max(10, self.timeout)),
				penalty_weight=params.pop("penalty_weight", self.penalty_weight_for_seed),
				**params,
			)
			seed = planner.plan(start, goal, return_with_direction=False)

		if not seed:
			return None

		# ensure endpoints match
		seed = seed[:]
		seed[0] = (float(sx), float(sy), float(syaw))
		seed[-1] = (float(gx), float(gy), float(gyaw))

		refined = self._optimize_positions(seed, start=start, goal=goal)
		if not refined:
			return None
		# final strict validation
		if self.accept_collision_free_only and not self._is_path_free(refined):
			# if refined invalid, return seed as a safe fallback
			return seed
		return refined


def nlp_refine(
	map_obj: MapBase,
	start: Pose,
	goal: Pose,
	max_curvature: float = 0.05,
	step_len: float = 2.0,
	iters: int = 200,
	lr: float = 0.15,
	weights: Optional[NLPCostWeights] = None,
	viz_live: bool = False,
	viz_every: int = 40,
	timeout: int = 30,
	penalty_weight_for_seed: float = 0.5,
) -> Optional[List[Pose]]:
	"""Convenience function, similar to `rs_astar.rs_astar()` style."""
	planner = NLPPlanner(
		map_obj,
		max_curvature=max_curvature,
		step_len=step_len,
		iters=iters,
		lr=lr,
		weights=weights,
		viz_live=viz_live,
		viz_every=viz_every,
		timeout=timeout,
		penalty_weight_for_seed=penalty_weight_for_seed,
	)
	return planner.plan(start, goal)


if __name__ == "__main__":
	# Demo: generate seed with RSA* then refine with NLP
	from map import PoseSampler

	mp = MapBase("./SIM.png", vehicle_length=12.3, vehicle_width=7.0, enable_dual_inflation=True)
	sampler = PoseSampler(mp, goal_from_list=True)

	# Use a stable pair if sampling fails
	try:
		s, g = sampler.sample_start_and_goal()
	except Exception:
		s, g = (10.0, 10.0, 1.57), (55.0, 66.0, 1.57)

	print(f"Start: {s}, Goal: {g}")

	mp.show_map_live_begin(viz=True)

	astar = RSAStarPlanner(mp, max_curvature=0.05, step_len=2.0, penalty_weight=0.5, viz_live=False)
	seed_path = astar.plan(s, g)
	if not seed_path:
		print("Seed planning failed")
		mp.show_map_live_end()
		raise SystemExit(0)

	# show seed as global coarse overlay
	try:
		mp.show_global_coarse_path([(p[0], p[1]) for p in seed_path])
	except Exception:
		pass

	nlp = NLPPlanner(
		mp,
		max_curvature=0.05,
		step_len=2.0,
		iters=220,
		lr=0.18,
		weights=NLPCostWeights(smooth=1.0, length=0.03, ref=0.3, obstacle=0.8),
		viz_live=True,
		viz_every=10,
		timeout=30,
	)
	refined = nlp.plan(s, g, init_path=seed_path)
	if refined:
		mp.show_map_live_update(refined)
		print(f"Refined path len: {len(refined)}")
	else:
		print("NLP refinement failed")

	mp.show_map_live_end()
