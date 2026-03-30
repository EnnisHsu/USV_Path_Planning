# Kinodynamic RRT 实现（适用于具有转弯半径约束的车辆模型）。
# Test Passed: 2026-03-02

import math
import random
import time
from typing import List, Optional, Tuple

from map import MapBase
from reeds_shepp import plan_rs_path


class KinodynamicRRTPlanner:
	"""Kinodynamic RRT (kinematic car-like model with bounded curvature).

	参考 `rs_astar.RSAStarPlanner`：
	- 地图/碰撞检测统一走 `MapBase.is_pose_traversable`（若不可用则回退到车辆盒碰撞）。
	- 扩展采用固定步长的恒曲率弧段（离散曲率集合）。
	- 近端/周期性触发 Reeds–Shepp 终端连接，加速收敛。
	- 返回路径格式与 `rs_astar` 一致：[(x,y,yaw), ...]。
	"""

	def __init__(
		self,
		map_obj: MapBase,
		max_curvature: float = 1.0,
		step_len: float = 4.0,
		substeps: int = 5,
		allow_reverse: bool = True,
		reverse_penalty: float = 1.2,
		goal_sample_rate: float = 0.12,
		max_iter: int = 4000,
		rs_connect_alpha: float = 10.0,
		rs_connect_every: int = 30,
		goal_xy_tol: Optional[float] = None,
		goal_yaw_tol: float = math.radians(12.0),
		penalty_weight: float = 0.0,
		heading_change_penalty: float = 1.0,
		direction_switch_penalty: float = 1.5,
		viz_live: bool = False,
		viz_every: int = 120,
		seed: Optional[int] = None,
		curvature_samples: int = 5,
	) -> None:
		self.map = map_obj
		self.kappa_max = float(max_curvature)
		self.step_len = float(step_len)
		self.substeps = max(2, int(substeps))
		self.allow_reverse = bool(allow_reverse)
		self.reverse_penalty = float(reverse_penalty)
		self.goal_sample_rate = float(goal_sample_rate)
		self.max_iter = int(max_iter)
		self.alpha = float(rs_connect_alpha)
		self.rs_connect_every = max(1, int(rs_connect_every))
		self.goal_xy_tol = (1.5 * self.step_len) if goal_xy_tol is None else float(goal_xy_tol)
		self.goal_yaw_tol = float(goal_yaw_tol)
		self.penalty_weight = float(penalty_weight)
		self.heading_change_penalty = float(heading_change_penalty)
		self.direction_switch_penalty = float(direction_switch_penalty)
		self.viz_live = bool(viz_live)
		self.viz_every = max(1, int(viz_every))
		self._penalty_map = getattr(self.map, 'soft_penalty_map', None)

		self.W = float(getattr(self.map, 'transform_width', 100.0))
		self.H = float(getattr(self.map, 'transform_height', 100.0))

		self._rng = random.Random(seed)
		self.curvature_samples = max(3, int(curvature_samples))

	# ---------- 基础工具（与 RSAStarPlanner 对齐） ----------
	def _normalize_angle(self, th: float) -> float:
		return (th + math.pi) % (2.0 * math.pi) - math.pi

	def _angle_diff(self, a: float, b: float) -> float:
		return abs(self._normalize_angle(a - b))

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

	def _propagate(self, x: float, y: float, yaw: float, dtheta: float, travel: float) -> Tuple[float, float, float]:
		nx = x + travel * math.cos(yaw + 0.5 * dtheta)
		ny = y + travel * math.sin(yaw + 0.5 * dtheta)
		nyaw = self._normalize_angle(yaw + dtheta)
		return nx, ny, nyaw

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

	def _penalty_at(self, x: float, y: float) -> float:
		if self._penalty_map is None:
			return 0.0
		if not hasattr(self.map, 'world_to_rc'):
			return 0.0
		try:
			r, c = self.map.world_to_rc(x, y)
			Hm, Wm = self._penalty_map.shape
			if r < 0 or c < 0 or r >= Hm or c >= Wm:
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

	# ---------- RRT 关键步骤 ----------
	def _sample(self, goal: Tuple[float, float, float]) -> Tuple[float, float, float]:
		if self._rng.random() < self.goal_sample_rate:
			return goal
		# 采样有效姿态，避免大量无效点拖慢
		for _ in range(200):
			x = self._rng.uniform(0.0, self.W)
			y = self._rng.uniform(0.0, self.H)
			yaw = self._rng.uniform(-math.pi, math.pi)
			if self._is_pose_free(x, y, yaw):
				return (x, y, yaw)
		# 若连续失败，退化为直接返回 goal（让树更可能前进）
		return goal

	def _nearest_index(self, nodes: List[dict], q: Tuple[float, float, float]) -> int:
		# 位置为主，航向为辅（按最小转弯半径缩放）
		rmin = 1.0 / max(1e-6, self.kappa_max)
		yaw_w = 0.25 * rmin
		best_i = 0
		best_d = float('inf')
		for i, n in enumerate(nodes):
			x, y, yaw = n['state']
			d = math.hypot(q[0] - x, q[1] - y) + yaw_w * self._angle_diff(q[2], yaw)
			if d < best_d:
				best_d = d
				best_i = i
		return best_i

	def _curvature_set(self) -> List[float]:
		# 离散曲率集合：覆盖 [-kappa_max, kappa_max]，含 0
		if self.curvature_samples <= 3:
			return [-self.kappa_max, 0.0, self.kappa_max]
		n = self.curvature_samples
		# 确保奇数个采样以包含 0
		if n % 2 == 0:
			n += 1
		ks: List[float] = []
		for i in range(n):
			t = i / (n - 1)
			ks.append((-self.kappa_max) * (1.0 - t) + (self.kappa_max) * t)
		return ks

	def _steer(
		self,
		from_state: Tuple[float, float, float],
		to_state: Tuple[float, float, float],
		prev_dir: int,
		prev_kappa: float,
	) -> Optional[dict]:
		fx, fy, fyaw = from_state
		# 选取一组控制，挑最接近目标采样点的那条
		travel_set = [self.step_len]
		if self.allow_reverse:
			travel_set.append(-self.step_len)

		# 航向误差大时更倾向倒车（软偏置，不强制）
		heading = math.atan2(to_state[1] - fy, to_state[0] - fx)
		yaw_err = self._normalize_angle(heading - fyaw)
		if self.allow_reverse and abs(yaw_err) > (0.6 * math.pi):
			travel_set = [-self.step_len, self.step_len]

		ks = self._curvature_set()

		best: Optional[dict] = None
		best_score = float('inf')
		rmin = 1.0 / max(1e-6, self.kappa_max)
		yaw_w = 0.25 * rmin

		for travel in travel_set:
			for kappa in ks:
				dtheta = kappa * travel
				if not self._is_segment_free(fx, fy, fyaw, dtheta, travel):
					continue
				nx, ny, nyaw = self._propagate(fx, fy, fyaw, dtheta, travel)
				if not self._in_bounds(nx, ny) or not self._is_pose_free(nx, ny, nyaw):
					continue

				track_score = math.hypot(to_state[0] - nx, to_state[1] - ny) + yaw_w * self._angle_diff(to_state[2], nyaw)
				dir_now = 1 if travel >= 0 else -1
				heading_smooth_cost = self.heading_change_penalty * abs(kappa - prev_kappa)
				switch_cost = 0.0
				if prev_dir != 0 and dir_now != prev_dir:
					switch_cost = self.direction_switch_penalty
				score = track_score + heading_smooth_cost + switch_cost
				if score < best_score:
					best_score = score
					best = {
						'state': (nx, ny, nyaw),
						'travel': travel,
						'dtheta': dtheta,
						'dir': dir_now,
						'kappa': kappa,
					}
		return best

	def _attempt_rs_connect(self, cur: Tuple[float, float, float], goal: Tuple[float, float, float], it: int) -> Optional[List[Tuple[float, float, float]]]:
		dist = math.hypot(goal[0] - cur[0], goal[1] - cur[1])
		rmin = 1.0 / max(1e-6, self.kappa_max)
		near_thresh = self.alpha * rmin
		if dist > near_thresh and (it % self.rs_connect_every != 0):
			return None
		try:
			rs_path = plan_rs_path(self.map, cur, goal, maxc=self.kappa_max, step_size=self.step_len, penalty_weight=self.penalty_weight)
		except Exception:
			return None
		if not rs_path:
			return None
		# 再做一次统一碰撞校验（plan_rs_path 内也会做，这里做兜底）
		for x, y, yaw in rs_path:
			if not self._in_bounds(x, y) or not self._is_pose_free(x, y, yaw):
				return None
		return rs_path

	def _reconstruct(self, nodes: List[dict], last_idx: int) -> List[Tuple[float, float, float]]:
		path: List[Tuple[float, float, float]] = []
		idx: Optional[int] = last_idx
		while idx is not None:
			path.append(nodes[idx]['state'])
			idx = nodes[idx]['parent']
		path.reverse()
		return path

	# ---------- 主规划 ----------
	def plan(self, start: Tuple[float, float, float], goal: Tuple[float, float, float]) -> Optional[List[Tuple[float, float, float]]]:
		sx, sy, syaw = start
		gx, gy, gyaw = goal

		if not self._in_bounds(sx, sy) or not self._in_bounds(gx, gy):
			return None
		if not self._is_pose_free(sx, sy, syaw) or not self._is_pose_free(gx, gy, gyaw):
			return None

		nodes: List[dict] = [
			{
				'state': (sx, sy, syaw),
				'parent': None,
				'cost': 0.0,
				'dir': 0,
				'kappa': 0.0,
			}
		]

		st_time = time.time()
		for it in range(self.max_iter):
			q_rand = self._sample(goal)
			nearest_i = self._nearest_index(nodes, q_rand)
			q_near = nodes[nearest_i]['state']

			prev_dir = int(nodes[nearest_i].get('dir', 0))
			prev_kappa = float(nodes[nearest_i].get('kappa', 0.0))
			steer_res = self._steer(q_near, q_rand, prev_dir=prev_dir, prev_kappa=prev_kappa)
			if steer_res is None:
				continue

			nx, ny, nyaw = steer_res['state']
			travel = float(steer_res['travel'])
			dtheta = float(steer_res['dtheta'])
			base_cost = abs(travel) * (self.reverse_penalty if travel < 0 else 1.0)
			penalty_cost = self._segment_penalty(q_near[0], q_near[1], q_near[2], dtheta, travel)
			new_cost = float(nodes[nearest_i]['cost']) + base_cost + penalty_cost

			nodes.append(
				{
					'state': (nx, ny, nyaw),
					'parent': nearest_i,
					'cost': new_cost,
					'dir': int(steer_res['dir']),
					'kappa': float(steer_res['kappa']),
				}
			)
			new_i = len(nodes) - 1

			# 可视化：显示当前扩展到的新节点的回溯路径
			if self.viz_live and hasattr(self.map, 'show_map_live_update') and (it % self.viz_every == 0):
				try:
					self.map.show_map_live_update(self._reconstruct(nodes, new_i))
				except Exception:
					pass

			# 若已经靠近目标，尝试直接收敛
			dist_goal = math.hypot(gx - nx, gy - ny)
			yaw_diff = self._angle_diff(nyaw, gyaw)
			if dist_goal <= self.goal_xy_tol and yaw_diff <= self.goal_yaw_tol:
				path = self._reconstruct(nodes, new_i)
				return path

			# RS 终端连接（近端/周期性触发）
			rs_conn = self._attempt_rs_connect((nx, ny, nyaw), goal, it)
			if rs_conn:
				base_path = self._reconstruct(nodes, new_i)
				full_path = base_path + rs_conn[1:]
				return full_path

		# 失败：返回 None
		_ = st_time  # 占位，避免某些静态检查误报
		return None


def kinodynamic_rrt(
	map_obj: MapBase,
	start: Tuple[float, float, float],
	goal: Tuple[float, float, float],
	max_curvature: float = 1.0,
	step_size: float = 4.0,
	max_iter: int = 4000,
	goal_sample_rate: float = 0.12,
	allow_reverse: bool = True,
	viz_live: bool = False,
	viz_every: int = 120,
	penalty_weight: float = 0.0,
	heading_change_penalty: float = 1.0,
	direction_switch_penalty: float = 1.5,
) -> Optional[List[Tuple[float, float, float]]]:
	"""便捷函数：保持与 `rs_astar.rs_astar` 类似的调用方式。"""
	planner = KinodynamicRRTPlanner(
		map_obj,
		max_curvature=max_curvature,
		step_len=step_size,
		max_iter=max_iter,
		goal_sample_rate=goal_sample_rate,
		allow_reverse=allow_reverse,
		viz_live=viz_live,
		viz_every=viz_every,
		penalty_weight=penalty_weight,
		heading_change_penalty=heading_change_penalty,
		direction_switch_penalty=direction_switch_penalty,
	)
	return planner.plan(start, goal)


if __name__ == "__main__":
	# 轻量 demo：对齐 rs_astar.py 的 demo 风格
	from map import PoseSampler

	mp = MapBase("./SIM.png", vehicle_length=12.3, vehicle_width=7.0, enable_dual_inflation=True)
	sampler = PoseSampler(mp, goal_from_list=True)
	# start, goal = (83.94, 59.97, 1.50), (70.01, 72.0, 0.0)
	# 如需随机：
	start, goal = sampler.sample_start_and_goal()
	print(f"Start: {start}, Goal: {goal}")

	planner = KinodynamicRRTPlanner(
		mp,
		max_curvature=0.05,
		step_len=3.0,
		max_iter=6000,
		goal_sample_rate=0.15,
		viz_live=True,
		viz_every=80,
		penalty_weight=0.5,
		allow_reverse=True,
		seed=2,
	)
	if hasattr(mp, 'show_map_live_begin'):
		mp.show_map_live_begin(viz=True)
	path = planner.plan(start, goal)
	if path:
		print(f"RRT path len: {len(path)}")
		if hasattr(mp, 'show_map_live_update'):
			mp.show_map_live_update(path)
		if hasattr(mp, 'save_fig'):
			mp.save_fig("./img/kinodynamic_rrt_demo.png")
	else:
		print("No path found.")
	if hasattr(mp, 'show_map_live_end'):
		mp.show_map_live_end()

