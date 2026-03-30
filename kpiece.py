# KPIECE-style kinodynamic planner (lightweight OMPL-like behavior).
# 状态: (x, y, yaw) 单位沿用 MapBase（cm, rad）
# Test Passed: 2026-03-02 

import math
import random
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from map import MapBase
from reeds_shepp import plan_rs_path


Pose = Tuple[float, float, float]


@dataclass
class _Cell:
	"""KPIECE cell container."""
	nodes: List[int]
	selections: int = 0
	expansions: int = 0


class KPIECEPlanner:
	"""KPIECE-style kinodynamic planner (lightweight OMPL-like behavior).

	对齐本仓库的规划器风格：
	- 状态: (x, y, yaw) 单位沿用 MapBase（cm, rad）
	- 碰撞: 优先 `MapBase.is_pose_traversable`，否则回退车辆盒与障碍相交
	- 扩展: 固定步长恒曲率弧段（离散曲率集合），可前进/倒车
	- 收敛: 近端/周期性触发 Reeds–Shepp 终端连接（plan_rs_path）
	- 返回: [(x, y, yaw), ...]

	KPIECE 与 RRT 的差异：
	- 不做 nearest；而是将状态投影到粗网格 cell，基于 cell 重要度选择扩展区域，
	  以提升对“狭窄通道/未探索区域”的覆盖。
	"""

	def __init__(
		self,
		map_obj: MapBase,
		max_curvature: float = 1.0,
		step_len: float = 4.0,
		substeps: int = 5,
		allow_reverse: bool = True,
		reverse_penalty: float = 1.2,
		goal_sample_rate: float = 0.10,
		max_iter: int = 6000,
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
		cell_size_xy: Optional[float] = None,
		yaw_bins: int = 18,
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

		self.cell_size_xy = float(cell_size_xy) if cell_size_xy is not None else float(max(self.step_len * 2.0, 2.0))
		self.yaw_bins = max(8, int(yaw_bins))
		self.dtheta = 2.0 * math.pi / self.yaw_bins

	# ---------- 基础工具（与现有 planner 对齐） ----------
	def _normalize_angle(self, th: float) -> float:
		return (th + math.pi) % (2.0 * math.pi) - math.pi

	def _angle_diff(self, a: float, b: float) -> float:
		return abs(self._normalize_angle(a - b))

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

	def _propagate(self, x: float, y: float, yaw: float, dtheta: float, travel: float) -> Pose:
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

	# ---------- 软惩罚（可选） ----------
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

	# ---------- KPIECE 投影与 cell 选择 ----------
	def _cell_key(self, s: Pose) -> Tuple[int, int, int]:
		ix = int(math.floor(s[0] / max(1e-6, self.cell_size_xy)))
		iy = int(math.floor(s[1] / max(1e-6, self.cell_size_xy)))
		it = self._yaw_to_bin(s[2])
		return ix, iy, it

	def _cell_neighbors(self, k: Tuple[int, int, int]) -> int:
		# 3D 邻居计数（26-neighborhood），仅统计已存在的 cell
		ix, iy, it = k
		cnt = 0
		for dx in (-1, 0, 1):
			for dy in (-1, 0, 1):
				for dt in (-1, 0, 1):
					if dx == 0 and dy == 0 and dt == 0:
						continue
					kk = (ix + dx, iy + dy, (it + dt) % self.yaw_bins)
					if kk in self._cells:
						cnt += 1
			return cnt
		return cnt

	def _cell_importance(self, k: Tuple[int, int, int], cell: _Cell) -> float:
		# 一个稳健的、偏向未探索与低覆盖区域的权重
		# selections/expansions 越少，重要度越高；邻居越少（coverage 低）重要度越高。
		neighbor_cnt = self._cell_neighbors(k)
		w_sel = 1.0 / (1.0 + float(cell.selections))
		w_exp = 1.0 / (1.0 + float(cell.expansions))
		w_cov = 1.0 / (1.0 + float(neighbor_cnt))
		# 再轻微偏向节点较少的 cell
		w_pop = 1.0 / (1.0 + 0.25 * float(len(cell.nodes)))
		imp = w_sel * w_exp * w_cov * w_pop
		return max(1e-12, imp)

	def _select_cell_key(self) -> Tuple[int, int, int]:
		# 轮盘赌：按 importance 选 cell
		keys = list(self._cells.keys())
		if not keys:
			raise RuntimeError('No cells')
		weights = [self._cell_importance(k, self._cells[k]) for k in keys]
		sum_w = sum(weights)
		r = self._rng.random() * sum_w
		acc = 0.0
		for k, w in zip(keys, weights):
			acc += w
			if acc >= r:
				return k
		return keys[-1]

	def _select_node_from_cell(self, cell: _Cell, nodes: List[dict]) -> int:
		# 同一 cell 内，偏向未被扩展过的节点
		idxs = cell.nodes
		if len(idxs) == 1:
			return idxs[0]
		weights = []
		for i in idxs:
			exp = float(nodes[i].get('exp', 0))
			weights.append(1.0 / (1.0 + exp))
		sum_w = sum(weights)
		r = self._rng.random() * sum_w
		acc = 0.0
		for i, w in zip(idxs, weights):
			acc += w
			if acc >= r:
				return i
		return idxs[-1]

	# ---------- 控制采样/扩展（复用 RRT 思路） ----------
	def _sample(self, goal: Pose) -> Pose:
		if self._rng.random() < self.goal_sample_rate:
			return goal
		for _ in range(200):
			x = self._rng.uniform(0.0, self.W)
			y = self._rng.uniform(0.0, self.H)
			yaw = self._rng.uniform(-math.pi, math.pi)
			if self._is_pose_free(x, y, yaw):
				return (x, y, yaw)
		return goal

	def _curvature_set(self) -> List[float]:
		if self.curvature_samples <= 3:
			return [-self.kappa_max, 0.0, self.kappa_max]
		n = self.curvature_samples
		if n % 2 == 0:
			n += 1
		ks: List[float] = []
		for i in range(n):
			t = i / (n - 1)
			ks.append((-self.kappa_max) * (1.0 - t) + (self.kappa_max) * t)
		return ks

	def _steer(
		self,
		from_state: Pose,
		to_state: Pose,
		prev_dir: int,
		prev_kappa: float,
	) -> Optional[dict]:
		fx, fy, fyaw = from_state
		travel_set = [self.step_len]
		if self.allow_reverse:
			travel_set.append(-self.step_len)

		# 航向误差很大时，软偏置先尝试倒车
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
						'travel': float(travel),
						'dtheta': float(dtheta),
						'dir': dir_now,
						'kappa': float(kappa),
					}
		return best

	def _attempt_rs_connect(self, cur: Pose, goal: Pose, it: int) -> Optional[List[Pose]]:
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
		for x, y, yaw in rs_path:
			if not self._in_bounds(x, y) or not self._is_pose_free(x, y, yaw):
				return None
		return rs_path

	def _reconstruct(self, nodes: List[dict], last_idx: int) -> List[Pose]:
		path: List[Pose] = []
		idx: Optional[int] = last_idx
		while idx is not None:
			path.append(nodes[idx]['state'])
			idx = nodes[idx]['parent']
		path.reverse()
		return path

	# ---------- 主规划 ----------
	def plan(self, start: Pose, goal: Pose) -> Optional[List[Pose]]:
		sx, sy, syaw = start
		gx, gy, gyaw = goal
		if not self._in_bounds(sx, sy) or not self._in_bounds(gx, gy):
			return None
		if not self._is_pose_free(sx, sy, syaw) or not self._is_pose_free(gx, gy, gyaw):
			return None

		nodes: List[dict] = [
			{
				'state': (float(sx), float(sy), float(syaw)),
				'parent': None,
				'cost': 0.0,
				'dir': 0,
				'kappa': 0.0,
				'exp': 0,
			}
		]

		# KPIECE cell structure
		self._cells: Dict[Tuple[int, int, int], _Cell] = {}
		k0 = self._cell_key(nodes[0]['state'])
		self._cells[k0] = _Cell(nodes=[0])

		for it in range(self.max_iter):
			# 选 cell -> 选 node
			try:
				ck = self._select_cell_key()
			except Exception:
				ck = k0
			cell = self._cells[ck]
			cell.selections += 1
			nidx = self._select_node_from_cell(cell, nodes)
			node = nodes[nidx]
			node['exp'] = int(node.get('exp', 0)) + 1
			cell.expansions += 1
			q_near = node['state']

			q_rand = self._sample(goal)
			prev_dir = int(node.get('dir', 0))
			prev_kappa = float(node.get('kappa', 0.0))
			steer_res = self._steer(q_near, q_rand, prev_dir=prev_dir, prev_kappa=prev_kappa)
			if steer_res is None:
				continue

			nx, ny, nyaw = steer_res['state']
			travel = float(steer_res['travel'])
			dtheta = float(steer_res['dtheta'])
			base_cost = abs(travel) * (self.reverse_penalty if travel < 0 else 1.0)
			penalty_cost = self._segment_penalty(q_near[0], q_near[1], q_near[2], dtheta, travel)
			new_cost = float(node['cost']) + base_cost + penalty_cost

			nodes.append(
				{
					'state': (float(nx), float(ny), float(nyaw)),
					'parent': nidx,
					'cost': float(new_cost),
					'dir': int(steer_res['dir']),
					'kappa': float(steer_res['kappa']),
					'exp': 0,
				}
			)
			new_i = len(nodes) - 1
			k_new = self._cell_key(nodes[new_i]['state'])
			if k_new not in self._cells:
				self._cells[k_new] = _Cell(nodes=[new_i])
			else:
				self._cells[k_new].nodes.append(new_i)

			# 可视化：显示当前回溯路径
			if self.viz_live and hasattr(self.map, 'show_map_live_update') and (it % self.viz_every == 0):
				try:
					self.map.show_map_live_update(self._reconstruct(nodes, new_i))
				except Exception:
					pass

			# 达到目标阈值
			dist_goal = math.hypot(gx - nx, gy - ny)
			yaw_diff = self._angle_diff(nyaw, gyaw)
			if dist_goal <= self.goal_xy_tol and yaw_diff <= self.goal_yaw_tol:
				return self._reconstruct(nodes, new_i)

			# RS 终端连接
			rs_conn = self._attempt_rs_connect((nx, ny, nyaw), goal, it)
			if rs_conn:
				base_path = self._reconstruct(nodes, new_i)
				return base_path + rs_conn[1:]

		return None


def kpiece(
	map_obj: MapBase,
	start: Pose,
	goal: Pose,
	max_curvature: float = 1.0,
	step_size: float = 4.0,
	max_iter: int = 6000,
	goal_sample_rate: float = 0.10,
	allow_reverse: bool = True,
	viz_live: bool = False,
	viz_every: int = 120,
	penalty_weight: float = 0.0,
	heading_change_penalty: float = 1.0,
	direction_switch_penalty: float = 1.5,
) -> Optional[List[Pose]]:
	"""便捷函数：调用方式对齐 rs_astar/kinodynamic_rrt."""
	planner = KPIECEPlanner(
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
	# 轻量 demo：对齐 rs_astar / KinodynamicRRT 的 demo 风格
	from map import PoseSampler

	mp = MapBase("./SIM.png", vehicle_length=12.3, vehicle_width=7.0, enable_dual_inflation=True)
	sampler = PoseSampler(mp, goal_from_list=True)
	start, goal = sampler.sample_start_and_goal()
	print(f"Start: {start}, Goal: {goal}")

	planner = KPIECEPlanner(
		mp,
		max_curvature=0.05,
		step_len=3.0,
		max_iter=9000,
		goal_sample_rate=0.12,
		viz_live=True,
		viz_every=120,
		penalty_weight=0.5,
		allow_reverse=True,
		seed=2,
		curvature_samples=7,
		cell_size_xy=6.0,
		yaw_bins=18,
	)
	if hasattr(mp, 'show_map_live_begin'):
		mp.show_map_live_begin(viz=True)
	st = time.time()
	path = planner.plan(start, goal)
	if path:
		print(f"KPIECE path len: {len(path)}, time_cost: {time.time() - st:.2f}s")
		if hasattr(mp, 'show_map_live_update'):
			mp.show_map_live_update(path)
		if hasattr(mp, 'save_fig'):
			time_str = time.strftime("%Y%m%d_%H%M%S")
			mp.save_fig(f"./img/kpiece_{time_str}.png")
	else:
		print("No path found.")
	if hasattr(mp, 'show_map_live_end'):
		mp.show_map_live_end()

