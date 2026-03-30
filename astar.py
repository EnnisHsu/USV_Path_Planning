import math
import heapq
import time
from typing import List, Tuple, Dict, Optional

from map import MapBase


class AStarPlanner:
	"""
	Pure Hybrid A* (without Reeds–Shepp terminal connection).
	单位沿用 MapBase（厘米）。
	- 使用粗粒度运动原语扩展（前/后+转向弧段）。
	- 启发为欧氏距离（可选软惩罚仅影响 g 代价，不影响启发定义）。
	"""

	def __init__(
		self,
		map_obj: MapBase,
		max_curvature: float = 1.0,
		step_len: float = 2.0,
		yaw_bins: int = 36,
		substeps: int = 5,
		allow_reverse: bool = True,
		reverse_penalty: float = 1.2,
		rs_connect_alpha: float = 10.0,
		viz_live: bool = False,
		viz_every: int = 60,
		timeout: int = 60,
		use_rs_heuristic: bool = False,
		rs_heuristic_trigger_ratio: float = 2.0,
		rs_connect_every: int = 10,
		goal_xy_tol: Optional[float] = None,
		goal_yaw_tol: float = math.radians(10.0),
		max_turn_per_step_rad: float = 0.35,
		penalty_weight: float = 0.0,
	) -> None:
		self.map = map_obj
		self.kappa_max = float(max_curvature)
		self.step_len = float(step_len)
		self.substeps = max(2, int(substeps))
		self.allow_reverse = bool(allow_reverse)
		self.reverse_penalty = float(reverse_penalty)
		self.alpha = float(rs_connect_alpha)
		self.viz_live = bool(viz_live)
		self.viz_every = max(1, int(viz_every))
		self.timeout = int(timeout)

		self.use_rs_heuristic = bool(use_rs_heuristic)
		self.rs_h_trigger_ratio = float(rs_heuristic_trigger_ratio)
		self.rs_connect_every = max(1, int(rs_connect_every))

		self.yaw_bins = max(8, int(yaw_bins))
		self.dtheta = 2.0 * math.pi / self.yaw_bins

		self.W = float(getattr(self.map, "transform_width", 100.0))
		self.H = float(getattr(self.map, "transform_height", 100.0))

		self._h_cache: Dict[Tuple[int, int, int], float] = {}

		self.goal_xy_tol = (1.5 * self.step_len) if goal_xy_tol is None else float(goal_xy_tol)
		self.goal_yaw_tol = float(goal_yaw_tol)
		self.dtheta_max = min(self.kappa_max * self.step_len, float(max_turn_per_step_rad))

		self.penalty_weight = float(penalty_weight)
		self._penalty_map = getattr(self.map, 'soft_penalty_map', None)

	def _normalize_angle(self, th: float) -> float:
		return (th + math.pi) % (2.0 * math.pi) - math.pi

	def _yaw_to_bin(self, yaw: float) -> int:
		t = (yaw % (2.0 * math.pi)) / self.dtheta
		return int(round(t)) % self.yaw_bins

	def _in_bounds(self, x: float, y: float) -> bool:
		return 0.0 <= x <= self.W and 0.0 <= y <= self.H

	def _is_pose_free(self, x: float, y: float, yaw: float) -> bool:
		if hasattr(self.map, 'is_pose_traversable'):
			try:
				return bool(self.map.is_pose_traversable(x, y, yaw))
			except Exception:
				pass
		try:
			ring = self.map.vehicle.create_vehicle_box(x, y, yaw)
			return not self.map.check_collision(ring)
		except Exception:
			return False

	def _is_segment_free(self, x: float, y: float, yaw: float, dtheta: float, travel: float) -> bool:
		for i in range(1, self.substeps + 1):
			t = i / self.substeps
			yaw_i = yaw + t * dtheta
			xi = x + t * travel * math.cos(yaw + 0.5 * dtheta)
			yi = y + t * travel * math.sin(yaw + 0.5 * dtheta)
			if not self._in_bounds(xi, yi):
				return False
			if not self._is_pose_free(xi, yi, yaw_i):
				return False
		return True

	def _propagate(self, x: float, y: float, yaw: float, dtheta: float, travel: float) -> Tuple[float, float, float]:
		nx = x + travel * math.cos(yaw + 0.5 * dtheta)
		ny = y + travel * math.sin(yaw + 0.5 * dtheta)
		nyaw = self._normalize_angle(yaw + dtheta)
		return nx, ny, nyaw

	def _penalty_at(self, x: float, y: float) -> float:
		if self._penalty_map is None:
			return 0.0
		if not hasattr(self.map, 'world_to_rc'):
			return 0.0
		try:
			r, c = self.map.world_to_rc(x, y)
			H, W = self._penalty_map.shape
			if r < 0 or c < 0 or r >= H or c >= W:
				return 0.0
			return float(self._penalty_map[r, c])
		except Exception:
			return 0.0

	def _segment_penalty(self, x: float, y: float, yaw: float, dtheta: float, travel: float) -> float:
		if self.penalty_weight <= 1e-9:
			return 0.0
		acc = 0.0
		n = self.substeps
		for i in range(1, n + 1):
			t = i / n
			xi = x + t * travel * math.cos(yaw + 0.5 * dtheta)
			yi = y + t * travel * math.sin(yaw + 0.5 * dtheta)
			acc += self._penalty_at(xi, yi)
		avg_p = acc / n
		return self.penalty_weight * abs(travel) * avg_p

	def _heuristic(self, s: Tuple[float, float, float], g: Tuple[float, float, float]) -> float:
		ix = int(round(s[0] / max(1.0, self.step_len)))
		iy = int(round(s[1] / max(1.0, self.step_len)))
		it = self._yaw_to_bin(s[2])
		key = (ix, iy, it)
		if key in self._h_cache:
			return self._h_cache[key]

		h = math.hypot(g[0] - s[0], g[1] - s[1])
		self._h_cache[key] = h
		return h

	def plan(self, start: Tuple[float, float, float], goal: Tuple[float, float, float], return_with_direction: bool = False) -> Optional[List[Tuple[float, float, float]]]:
		sx, sy, syaw = start
		gx, gy, gyaw = goal
		if not self._in_bounds(sx, sy) or not self._in_bounds(gx, gy):
			return None
		if not self._is_pose_free(sx, sy, syaw):
			return None

		yaw_set = [-self.dtheta_max, 0.0, self.dtheta_max]
		start_node = {'state': start, 'g': 0.0, 'h': self._heuristic(start, goal), 'parent': None, 'dir': 0}

		open_heap: List[Tuple[float, int, dict]] = []
		cnt = 0
		heapq.heappush(open_heap, (start_node['g'] + start_node['h'], cnt, start_node))
		closed: set[Tuple[int, int, int]] = set()
		g_cost: Dict[Tuple[int, int, int], float] = {}

		def key_of(s: Tuple[float, float, float]) -> Tuple[int, int, int]:
			xb = int(round(s[0]))
			yb = int(round(s[1]))
			tb = self._yaw_to_bin(s[2])
			return xb, yb, tb

		steps = 0
		st_time = time.time()
		while open_heap:
			if (time.time() - st_time) > self.timeout:
				print(f"Timeout after {self.timeout} seconds and {steps} expansions")
				return None

			_, _, node = heapq.heappop(open_heap)
			s = node['state']
			k = key_of(s)
			if k in closed:
				continue
			closed.add(k)
			g_cost[k] = node['g']

			dist_goal = math.hypot(gx - s[0], gy - s[1])
			yaw_diff = abs((s[2] - gyaw + math.pi) % (2.0 * math.pi) - math.pi)
			if dist_goal <= self.goal_xy_tol and yaw_diff <= self.goal_yaw_tol:
				rec = self._reconstruct(node, with_dir=return_with_direction)
				print(f"Goal reached after {steps} expansions, path len: {len(rec)}")
				return rec

			for dyaw in yaw_set:
				for_signs = (1, -1) if self.allow_reverse else (1,)
				for sign in for_signs:
					travel = sign * self.step_len
					dtheta = math.copysign(abs(dyaw), travel)
					if not self._is_segment_free(s[0], s[1], s[2], dtheta, travel):
						continue
					ns = self._propagate(s[0], s[1], s[2], dtheta, travel)
					if not self._in_bounds(ns[0], ns[1]) or not self._is_pose_free(*ns):
						continue
					nk = key_of(ns)
					if nk in closed:
						continue

					base_cost = abs(travel)
					if travel < 0:
						base_cost *= self.reverse_penalty
					penalty_cost = self._segment_penalty(s[0], s[1], s[2], dtheta, travel)
					step_cost = base_cost + penalty_cost
					new_g = node['g'] + step_cost

					old_g = g_cost.get(nk, float('inf'))
					if new_g >= old_g:
						continue

					child = {
						'state': ns,
						'g': new_g,
						'h': self._heuristic(ns, goal),
						'parent': node,
						'dir': sign,
					}
					cnt += 1
					heapq.heappush(open_heap, (child['g'] + child['h'], cnt, child))

			steps += 1
			if self.viz_live and hasattr(self.map, 'show_map_live_update') and steps % self.viz_every == 0:
				try:
					self.map.show_map_live_update(self._reconstruct(node))
				except Exception:
					pass

		return None

	def _reconstruct(self, node: dict, with_dir: bool = False) -> List[Tuple[float, float, float]]:
		raw: List[Tuple[float, float, float, int]] = []
		n = node
		while n is not None:
			d = n.get('dir', 0)
			sx, sy, syaw = n['state']
			raw.append((sx, sy, syaw, d))
			n = n['parent']
		raw.reverse()
		if not with_dir:
			return [(x, y, yaw) for (x, y, yaw, _) in raw]
		first_non_zero = next((d for (_, _, _, d) in raw if d != 0), +1)
		fixed: List[Tuple[float, float, float, int]] = []
		cur_dir = first_non_zero
		for (x, y, yaw, d) in raw:
			if d != 0:
				cur_dir = d
			fixed.append((x, y, yaw, cur_dir))
		return fixed  # type: ignore[return-value]


def astar(map_obj: MapBase, start: Tuple[float, float, float], goal: Tuple[float, float, float],
		  max_curvature: float = 1.0, step_size: float = 2.0, alpha: float = 10.0,
		  yaw_bins: int = 36, substeps: int = 5, allow_reverse: bool = True,
		  reverse_penalty: float = 1.2, viz_live: bool = False, viz_every: int = 60,
		  penalty_weight: float = 0.0) -> Optional[List[Tuple[float, float, float]]]:
	planner = AStarPlanner(
		map_obj,
		max_curvature=max_curvature,
		step_len=step_size,
		yaw_bins=yaw_bins,
		substeps=substeps,
		allow_reverse=allow_reverse,
		reverse_penalty=reverse_penalty,
		rs_connect_alpha=alpha,
		viz_live=viz_live,
		viz_every=viz_every,
		penalty_weight=penalty_weight,
	)
	return planner.plan(start, goal, return_with_direction=False)


def astar_with_dir(map_obj: MapBase, start: Tuple[float, float, float], goal: Tuple[float, float, float],
			   max_curvature: float = 1.0, step_size: float = 2.0, alpha: float = 10.0,
			   yaw_bins: int = 36, substeps: int = 5, allow_reverse: bool = True,
			   reverse_penalty: float = 1.2, viz_live: bool = False, viz_every: int = 60, timeout: int = 60,
			   penalty_weight: float = 0.0) -> Optional[List[Tuple[float, float, float, int]]]:
	planner = AStarPlanner(
		map_obj,
		max_curvature=max_curvature,
		step_len=step_size,
		yaw_bins=yaw_bins,
		substeps=substeps,
		allow_reverse=allow_reverse,
		reverse_penalty=reverse_penalty,
		rs_connect_alpha=alpha,
		viz_live=viz_live,
		viz_every=viz_every,
		timeout=timeout,
		penalty_weight=penalty_weight,
	)
	return planner.plan(start, goal, return_with_direction=True)


if __name__ == "__main__":
	from map import PoseSampler

	mp = MapBase("./SIM.png", enable_dual_inflation=True, vehicle_length=12.3, vehicle_width=7.0)
	sampler = PoseSampler(mp, goal_from_list=True)
	start, goal = (10, 10, 1.57), (55, 66, 1.57)
	print(f"Start: {start}, Goal: {goal}")

	planner = AStarPlanner(mp, max_curvature=0.05, step_len=2.0, viz_live=True, viz_every=40,
					   penalty_weight=0.5)
	if hasattr(mp, 'show_map_live_begin'):
		mp.show_map_live_begin(viz=True)
	st_time = time.time()
	path = planner.plan(start, goal, return_with_direction=True)
	if path:
		print(f"A* path len: {len(path)}, time_cost: {time.time() - st_time:.2f} s")
		if hasattr(mp, 'show_map_live_update'):
			try:
				mp.show_map_live_update(path)
			except Exception:
				pass
		if hasattr(mp, 'save_fig'):
			try:
				mp.save_fig("./img/astar_demo.png")
			except Exception:
				pass
	else:
		print("A* failed to find a path")
	if hasattr(mp, 'show_map_live_end'):
		try:
			mp.show_map_live_end()
		except Exception:
			pass
