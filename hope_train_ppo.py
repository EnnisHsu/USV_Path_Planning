import argparse
import csv
import json
import os
import random
import time
from collections import deque
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple
import math

import numpy as np
import torch
import torch.nn.functional as F
from torch.distributions import Normal
from shapely.geometry import Polygon

try:
    from torch.utils.tensorboard import SummaryWriter
except Exception:
    SummaryWriter = None

from hope import HOPEPlanner
from hope_policy import (
    MultiModalGaussianActorCritic,
    build_action_space,
    build_policy_obs,
    gaussian_log_prob_np,
    normalize_angle,
    obs_to_torch,
    sample_masked_action_from_gaussian,
)
from map import MapBase, PoseSampler
from reeds_shepp import plan_rs_path

Pose = Tuple[float, float, float]


@dataclass
class StepResult:
    obs: Dict
    reward: float
    done: bool
    success: bool
    action_idx: int
    used_rs: bool
    end_reason: str


def parse_primitive_lengths(spec: str) -> List[float]:
    vals: List[float] = []
    for t in str(spec).split(","):
        tt = t.strip()
        if not tt:
            continue
        try:
            v = float(tt)
        except Exception:
            continue
        if v > 0.0:
            vals.append(v)
    if len(vals) == 0:
        vals = [1.0]
    # Keep 1-step primitive for RS compatibility and near-goal fine control.
    if all(abs(v - 1.0) > 1e-6 for v in vals):
        vals.append(1.0)
    vals = sorted(set(float(v) for v in vals))
    return vals


def parse_curriculum_thresholds(spec: str, n_bins: int = 4) -> List[float]:
    vals: List[float] = []
    for t in str(spec).split(","):
        tt = t.strip()
        if not tt:
            continue
        try:
            v = float(tt)
        except Exception:
            continue
        vals.append(float(np.clip(v, 0.0, 1.0)))
    if len(vals) == 0:
        vals = [0.75, 0.70, 0.60, 0.55]
    if len(vals) < n_bins:
        vals = vals + [vals[-1]] * (n_bins - len(vals))
    return vals[:n_bins]


def parse_bin_sampling_probs(spec: str, n_bins: int = 4) -> List[float]:
    vals: List[float] = []
    for t in str(spec).split(","):
        tt = t.strip()
        if not tt:
            continue
        try:
            v = float(tt)
        except Exception:
            continue
        vals.append(max(0.0, float(v)))
    if len(vals) == 0:
        vals = [1.0] * n_bins
    if len(vals) < n_bins:
        vals = vals + [vals[-1]] * (n_bins - len(vals))
    vals = vals[:n_bins]
    s = float(np.sum(vals))
    if s <= 1e-12:
        return [1.0 / n_bins] * n_bins
    return [float(v / s) for v in vals]


def _bucket_name_to_idx(name: str) -> Optional[int]:
    k = str(name).strip().lower()
    if k in ("easy",):
        return 0
    if k in ("normal", "medium"):
        return 1
    if k in ("hard",):
        return 2
    if k in ("extreme",):
        return 3
    return None


def _classify_bin_by_geom(start: Pose, goal: Pose) -> int:
    d = float(np.hypot(goal[0] - start[0], goal[1] - start[1]))
    yaw_deg = float(np.degrees(abs(normalize_angle(goal[2] - start[2]))))
    if d <= 20.0 and yaw_deg <= 40.0:
        return 0
    if d <= 40.0 and yaw_deg <= 90.0:
        return 1
    if d <= 60.0 and yaw_deg <= 140.0:
        return 2
    return 3


def _count_case_solvers(case_obj: Dict[str, Any]) -> Optional[int]:
    if "n_success" in case_obj:
        try:
            return int(case_obj["n_success"])
        except Exception:
            pass
    if "successes" in case_obj and isinstance(case_obj["successes"], dict):
        try:
            return int(sum(int(v) for v in case_obj["successes"].values()))
        except Exception:
            pass
    keys = [k for k in case_obj.keys() if str(k).endswith("_success")]
    if len(keys) > 0:
        try:
            return int(sum(int(case_obj[k]) for k in keys))
        except Exception:
            return None
    return None


def load_case_pool_from_json(
    path: str,
    min_solvers: int = 0,
    require_solvability: bool = False,
) -> List[Dict[str, Any]]:
    if not path or (not os.path.exists(path)):
        return []
    ext = os.path.splitext(path)[1].lower()
    if ext == ".csv":
        raw_cases: List[Dict[str, Any]] = []
        with open(path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for r in reader:
                try:
                    c: Dict[str, Any] = {
                        "start": [float(r["start_x"]), float(r["start_y"]), float(r["start_yaw"])],
                        "goal": [float(r["goal_x"]), float(r["goal_y"]), float(r["goal_yaw"])],
                        "bucket": r.get("bucket", ""),
                    }
                    for k, v in r.items():
                        if str(k).endswith("_success"):
                            c[k] = int(v)
                    raw_cases.append(c)
                except Exception:
                    continue
    else:
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        raw_cases = payload.get("cases", payload if isinstance(payload, list) else [])
    out: List[Dict[str, Any]] = []
    for c in raw_cases:
        if not isinstance(c, dict):
            continue
        s_raw = c.get("start")
        g_raw = c.get("goal")
        if s_raw is None or g_raw is None or len(s_raw) != 3 or len(g_raw) != 3:
            continue
        start = (float(s_raw[0]), float(s_raw[1]), float(s_raw[2]))
        goal = (float(g_raw[0]), float(g_raw[1]), float(g_raw[2]))
        known = _count_case_solvers(c)
        if known is not None and int(min_solvers) > 0 and known < int(min_solvers):
            continue
        if known is None and require_solvability and int(min_solvers) > 0:
            continue
        bidx = _bucket_name_to_idx(str(c.get("bucket", "")))
        if bidx is None:
            bidx = _classify_bin_by_geom(start, goal)
        out.append(
            {
                "start": start,
                "goal": goal,
                "bucket_idx": int(bidx),
                "n_success": known,
            }
        )
    return out

def greedy_masked_action_from_gaussian(
    mean: np.ndarray,
    std: np.ndarray,
    actions: List[Tuple[float, float]],
    action_mask: np.ndarray,
) -> int:
    arr = np.asarray(actions, dtype=np.float64)
    m = np.asarray(mean, dtype=np.float64).reshape(1, 2)
    s = np.clip(np.asarray(std, dtype=np.float64).reshape(1, 2), 1e-6, None)
    z = (arr - m) / s
    logp = -0.5 * np.sum(z * z, axis=1) - np.sum(np.log(np.sqrt(2.0 * np.pi) * s))
    mask = np.asarray(action_mask, dtype=np.float64).reshape(-1) > 0.5
    if np.any(mask):
        valid_idx = np.where(mask)[0]
        best_local = int(np.argmax(logp[valid_idx]))
        return int(valid_idx[best_local])
    return int(np.argmax(logp))

class RunningObsNorm:
    """Running mean/std normalization for selected observation modalities."""

    def __init__(self, enabled: bool = True, update_modal: Optional[Dict[str, bool]] = None) -> None:
        self.enabled = bool(enabled)
        self.update_modal = update_modal if update_modal is not None else {
            "lidar": True,
            "target": True,
            "action_mask": False,
        }
        self.count: Dict[str, int] = {}
        self.mean: Dict[str, np.ndarray] = {}
        self.m2: Dict[str, np.ndarray] = {}
        self.std: Dict[str, np.ndarray] = {}
        self.eps = 1e-8

    def _init_key(self, key: str, x: np.ndarray) -> None:
        self.count[key] = 1
        self.mean[key] = x.astype(np.float32).copy()
        self.m2[key] = np.zeros_like(x, dtype=np.float32)
        self.std[key] = np.ones_like(x, dtype=np.float32)

    def _update(self, key: str, x: np.ndarray) -> None:
        if key not in self.count:
            self._init_key(key, x)
            return
        n = self.count[key] + 1
        delta = x - self.mean[key]
        mean_new = self.mean[key] + delta / n
        delta2 = x - mean_new
        m2_new = self.m2[key] + delta * delta2
        self.count[key] = n
        self.mean[key] = mean_new.astype(np.float32)
        self.m2[key] = m2_new.astype(np.float32)
        var = self.m2[key] / max(1, n)
        self.std[key] = np.sqrt(np.maximum(var, self.eps)).astype(np.float32)

    def normalize_obs(self, obs: Dict[str, np.ndarray], update: bool = False) -> Dict[str, np.ndarray]:
        if not self.enabled:
            return obs
        out = dict(obs)
        for k, do_update in self.update_modal.items():
            if k not in out:
                continue
            x = np.asarray(out[k], dtype=np.float32)
            if do_update and update:
                self._update(k, x)
            elif k not in self.count:
                self._init_key(k, x)
            out[k] = (x - self.mean[k]) / (self.std[k] + self.eps)
        return out

    def state_dict(self) -> Dict[str, Any]:
        return {
            "enabled": self.enabled,
            "update_modal": self.update_modal,
            "count": self.count,
            "mean": self.mean,
            "m2": self.m2,
            "std": self.std,
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        self.enabled = bool(state.get("enabled", self.enabled))
        self.update_modal = dict(state.get("update_modal", self.update_modal))
        self.count = {str(k): int(v) for k, v in state.get("count", {}).items()}
        self.mean = {str(k): np.asarray(v, dtype=np.float32) for k, v in state.get("mean", {}).items()}
        self.m2 = {str(k): np.asarray(v, dtype=np.float32) for k, v in state.get("m2", {}).items()}
        self.std = {str(k): np.asarray(v, dtype=np.float32) for k, v in state.get("std", {}).items()}


class HopeParkingEnv:
    def __init__(
        self,
        map_obj: MapBase,
        max_curvature: float,
        step_len: float,
        curvature_samples: int,
        primitive_lengths: List[float],
        allow_reverse: bool,
        mask_horizon: int,
        sim_substeps: int,
        max_steps: int,
        goal_from_list: bool,
        use_rs_assist: bool,
        rs_trigger_dist: float,
        rs_every_steps: int,
        use_curriculum: bool,
        curriculum_episodes: int,
        curriculum_mode: str,
        curriculum_gate_thresholds: List[float],
        curriculum_target_sr: List[float],
        curriculum_gate_min_episodes: int,
        train_case_pool: Optional[List[Dict[str, Any]]],
        train_bin_sampling_probs: List[float],
        viz_live: bool,
        viz_every_steps: int,
        viz_max_points: int,
        lidar_num: int,
        lidar_range: float,
        lidar_step: float,
        reward_ratio: float,
        reward_w_time_cost: float,
        reward_w_rs_dist: float,
        reward_w_dist: float,
        reward_w_angle: float,
        reward_w_box_union: float,
        reward_continue_outbound: float,
        reward_continue_outtime: float,
        reward_continue_arrived: float,
        reward_continue_collided: float,
        outtime_grace_steps: int,
        outtime_force_rs_dist: float,
    ) -> None:
        self.map = map_obj
        self.max_steps = int(max_steps)
        self.sampler = PoseSampler(map_obj, goal_from_list=bool(goal_from_list))
        self.planner = HOPEPlanner(
            map_obj,
            max_curvature=max_curvature,
            step_len=step_len,
            curvature_samples=curvature_samples,
            allow_reverse=allow_reverse,
            mask_horizon=mask_horizon,
            sim_substeps=sim_substeps,
            timeout=1.0,
            max_iter=1,
        )
        self.primitive_lengths = sorted(set(float(v) for v in primitive_lengths if float(v) > 0.0))
        if len(self.primitive_lengths) == 0:
            self.primitive_lengths = [1.0]
        if all(abs(v - 1.0) > 1e-6 for v in self.primitive_lengths):
            self.primitive_lengths.append(1.0)
            self.primitive_lengths = sorted(self.primitive_lengths)
        # Replace planner action set with short-segment primitives (kappa, signed segment-multiplier).
        self.actions = build_action_space(
            max_curvature=max_curvature,
            curvature_samples=curvature_samples,
            allow_reverse=allow_reverse,
            primitive_lengths=self.primitive_lengths,
        )
        self.planner.actions = list(self.actions)

        self.state: Pose = (0.0, 0.0, 0.0)
        self.goal: Pose = (0.0, 0.0, 0.0)
        self.steps = 0
        self.prev_dist = 0.0

        self.use_rs_assist = bool(use_rs_assist)
        self.rs_trigger_dist = float(rs_trigger_dist)
        self.rs_every_steps = max(1, int(rs_every_steps))
        self.rs_action_queue: List[int] = []

        self.use_curriculum = bool(use_curriculum)
        self.curriculum_episodes = max(1, int(curriculum_episodes))
        self.curriculum_mode = str(curriculum_mode).strip().lower()
        if self.curriculum_mode not in ("linear", "performance"):
            self.curriculum_mode = "performance"
        self.curriculum_gate_thresholds = np.asarray(curriculum_gate_thresholds, dtype=np.float32).reshape(-1)
        if self.curriculum_gate_thresholds.size < 4:
            pad = np.full((4 - self.curriculum_gate_thresholds.size,), float(self.curriculum_gate_thresholds[-1] if self.curriculum_gate_thresholds.size > 0 else 0.7), dtype=np.float32)
            self.curriculum_gate_thresholds = np.concatenate([self.curriculum_gate_thresholds, pad], axis=0)
        self.curriculum_gate_thresholds = self.curriculum_gate_thresholds[:4]
        self.curriculum_target_sr = np.asarray(curriculum_target_sr, dtype=np.float32).reshape(-1)
        if self.curriculum_target_sr.size < 4:
            pad = np.full(
                (4 - self.curriculum_target_sr.size,),
                float(self.curriculum_target_sr[-1] if self.curriculum_target_sr.size > 0 else 0.7),
                dtype=np.float32,
            )
            self.curriculum_target_sr = np.concatenate([self.curriculum_target_sr, pad], axis=0)
        self.curriculum_target_sr = self.curriculum_target_sr[:4]
        self.curriculum_gate_min_episodes = max(20, int(curriculum_gate_min_episodes))
        self.episode_count = 0
        self.curriculum_bins = [
            {"name": "easy", "max_dist": 18.0, "max_yaw": np.deg2rad(40.0)},
            {"name": "normal", "max_dist": 34.0, "max_yaw": np.deg2rad(80.0)},
            {"name": "hard", "max_dist": 54.0, "max_yaw": np.deg2rad(130.0)},
            {"name": "extreme", "max_dist": 84.0, "max_yaw": np.deg2rad(180.0)},
        ]
        self.curriculum_history = 250
        self.curriculum_scene_record: List[int] = []
        self.curriculum_success_record: Dict[int, List[int]] = {i: [] for i in range(len(self.curriculum_bins))}
        self._curriculum_last_bin = 0
        self.curriculum_active_bin = 0
        self.traj: List[Pose] = []
        self.train_case_pool = train_case_pool if train_case_pool is not None else []
        probs = np.asarray(train_bin_sampling_probs, dtype=np.float32).reshape(-1)
        if probs.size < len(self.curriculum_bins):
            pad = np.full(
                (len(self.curriculum_bins) - probs.size,),
                float(probs[-1] if probs.size > 0 else 1.0),
                dtype=np.float32,
            )
            probs = np.concatenate([probs, pad], axis=0)
        probs = probs[: len(self.curriculum_bins)]
        probs = np.clip(probs, 0.0, None)
        ps = float(np.sum(probs))
        if ps <= 1e-12:
            probs = np.ones_like(probs, dtype=np.float32) / float(len(probs))
        else:
            probs = probs / ps
        self.train_bin_sampling_probs = probs
        self.train_case_pool_by_bin: Dict[int, List[Tuple[Pose, Pose]]] = {i: [] for i in range(len(self.curriculum_bins))}
        for item in self.train_case_pool:
            try:
                b = int(item["bucket_idx"])
                s = tuple(float(v) for v in item["start"])
                g = tuple(float(v) for v in item["goal"])
            except Exception:
                continue
            if b not in self.train_case_pool_by_bin:
                continue
            self.train_case_pool_by_bin[b].append((s, g))

        self.viz_live = bool(viz_live)
        self.viz_every_steps = max(1, int(viz_every_steps))
        self.viz_max_points = max(20, int(viz_max_points))
        self._viz_started = False

        self.lidar_num = max(16, int(lidar_num))
        self.lidar_range = float(lidar_range)
        self.lidar_step = float(lidar_step)
        self.reward_ratio = float(reward_ratio)
        self.reward_w_time_cost = float(reward_w_time_cost)
        self.reward_w_rs_dist = float(reward_w_rs_dist)
        self.reward_w_dist = float(reward_w_dist)
        self.reward_w_angle = float(reward_w_angle)
        self.reward_w_box_union = float(reward_w_box_union)
        self.reward_continue_outbound = float(reward_continue_outbound)
        self.reward_continue_outtime = float(reward_continue_outtime)
        self.reward_continue_arrived = float(reward_continue_arrived)
        self.reward_continue_collided = float(reward_continue_collided)
        # Near-goal timeout rescue: allow limited extra steps only when RS can still close.
        self.outtime_grace_steps = max(0, int(outtime_grace_steps))
        self.outtime_force_rs_dist = float(outtime_force_rs_dist)
        self._outtime_grace_remaining = self.outtime_grace_steps
        self.initial_dist = 1.0
        self.accum_arrive_reward = 0.0
        self.goal_box_poly: Optional[Polygon] = None

    def _is_goal(self, s: Pose) -> bool:
        d = np.hypot(self.goal[0] - s[0], self.goal[1] - s[1])
        yaw = abs(normalize_angle(self.goal[2] - s[2]))
        return d <= self.planner.goal_xy_tol and yaw <= self.planner.goal_yaw_tol

    def _make_obs(self) -> Dict:
        mask = self.planner._action_mask(self.state).astype(np.float32)
        obs = build_policy_obs(
            self.map,
            self.state,
            self.goal,
            action_mask=mask,
            lidar_num=self.lidar_num,
            lidar_range=self.lidar_range,
            lidar_step=self.lidar_step,
        )
        # keep for compatibility / debugging
        obs["state"] = self.state
        obs["goal"] = self.goal
        return obs

    def _sample_start_goal(self) -> Tuple[Pose, Pose]:
        if not self.use_curriculum:
            if len(self.train_case_pool) > 0:
                avail_bins = [b for b in range(len(self.curriculum_bins)) if len(self.train_case_pool_by_bin.get(b, [])) > 0]
                if len(avail_bins) > 0:
                    w = np.asarray([float(self.train_bin_sampling_probs[b]) for b in avail_bins], dtype=np.float32)
                    ws = float(np.sum(w))
                    if ws <= 1e-12:
                        b_pick = int(random.choice(avail_bins))
                    else:
                        w = w / ws
                        b_pick = int(np.random.choice(np.asarray(avail_bins, dtype=np.int32), p=w))
                    s, g = random.choice(self.train_case_pool_by_bin[b_pick])
                    return s, g
                c = random.choice(self.train_case_pool)
                return c["start"], c["goal"]
            return self.sampler.sample_start_and_goal()

        if self.curriculum_mode == "performance":
            max_bin = int(self.curriculum_active_bin)
        else:
            p = min(1.0, len(self.curriculum_scene_record) / float(self.curriculum_episodes))
            max_bin = min(len(self.curriculum_bins) - 1, int(np.floor(p * len(self.curriculum_bins))))

        candidate_bins = np.arange(max_bin + 1)
        if len(self.curriculum_scene_record) < self.curriculum_history:
            cnt = np.zeros(len(candidate_bins), dtype=np.int32)
            for sid in self.curriculum_scene_record:
                if int(sid) <= max_bin:
                    cnt[int(sid)] += 1
            chosen_bin = int(candidate_bins[int(np.argmin(cnt))])
        elif np.random.random() > 0.5:
            sr = []
            for i in candidate_bins:
                rec = self.curriculum_success_record[int(i)][-min(self.curriculum_history, len(self.curriculum_success_record[int(i)])) :]
                sr.append(float(np.mean(rec)) if len(rec) > 0 else 0.0)
            local_target = self.curriculum_target_sr[candidate_bins]
            fail_rate = local_target - np.asarray(sr, dtype=np.float32)
            fail_rate = np.clip(fail_rate, 0.01, 1.0)
            fail_rate = fail_rate / float(np.sum(fail_rate))
            chosen_bin = int(np.random.choice(candidate_bins, p=fail_rate))
        else:
            cnt = np.zeros((len(candidate_bins),), dtype=np.int32)
            for sid in self.curriculum_scene_record[-self.curriculum_history :]:
                ss = int(sid)
                if ss <= max_bin:
                    cnt[ss] += 1
            chosen_bin = int(candidate_bins[int(np.argmin(cnt))])

        if len(self.train_case_pool_by_bin.get(int(chosen_bin), [])) > 0:
            s, g = random.choice(self.train_case_pool_by_bin[int(chosen_bin)])
            self._curriculum_last_bin = int(chosen_bin)
            self.curriculum_scene_record.append(int(chosen_bin))
            return s, g

        conf = self.curriculum_bins[int(chosen_bin)]
        for _ in range(300):
            s, g = self.sampler.sample_start_and_goal()
            d = np.hypot(g[0] - s[0], g[1] - s[1])
            yaw_d = abs(normalize_angle(g[2] - s[2]))
            if d <= conf["max_dist"] and yaw_d <= conf["max_yaw"]:
                self._curriculum_last_bin = int(chosen_bin)
                self.curriculum_scene_record.append(int(chosen_bin))
                return s, g

        self._curriculum_last_bin = int(chosen_bin)
        self.curriculum_scene_record.append(int(chosen_bin))
        return self.sampler.sample_start_and_goal()

    def _update_curriculum_result(self, success: bool) -> None:
        if not self.use_curriculum:
            return
        sid = int(self._curriculum_last_bin)
        self.curriculum_success_record[sid].append(1 if success else 0)
        if self.curriculum_mode == "performance" and self.curriculum_active_bin < (len(self.curriculum_bins) - 1):
            active = int(self.curriculum_active_bin)
            rec = self.curriculum_success_record[active][-self.curriculum_gate_min_episodes :]
            if len(rec) >= self.curriculum_gate_min_episodes:
                sr = float(np.mean(rec))
                gate = float(self.curriculum_gate_thresholds[min(active, len(self.curriculum_gate_thresholds) - 1)])
                if sr >= gate:
                    self.curriculum_active_bin += 1
                    print(
                        f"[Curriculum] promote active_bin -> {self.curriculum_active_bin} "
                        f"(bin={self.curriculum_bins[active]['name']}, sr={sr:.3f}, gate={gate:.3f})"
                    )

    def reset(self) -> Dict:
        self.episode_count += 1
        self.state, self.goal = self._sample_start_goal()
        self.steps = 0
        self.rs_action_queue = []
        self.prev_dist = float(np.hypot(self.goal[0] - self.state[0], self.goal[1] - self.state[1]))
        self.initial_dist = max(self.prev_dist, 1.0)
        self.accum_arrive_reward = 0.0
        self._outtime_grace_remaining = self.outtime_grace_steps
        try:
            self.goal_box_poly = Polygon(self.map.vehicle.create_vehicle_box(self.goal[0], self.goal[1], self.goal[2]))
        except Exception:
            self.goal_box_poly = None
        self.traj = [self.state]
        self._viz_update(force=True)
        return self._make_obs()

    def reset_to(self, start: Pose, goal: Pose) -> Dict:
        self.episode_count += 1
        self.state = (float(start[0]), float(start[1]), float(start[2]))
        self.goal = (float(goal[0]), float(goal[1]), float(goal[2]))
        self.steps = 0
        self.rs_action_queue = []
        self.prev_dist = float(np.hypot(self.goal[0] - self.state[0], self.goal[1] - self.state[1]))
        self.initial_dist = max(self.prev_dist, 1.0)
        self.accum_arrive_reward = 0.0
        self._outtime_grace_remaining = self.outtime_grace_steps
        try:
            self.goal_box_poly = Polygon(self.map.vehicle.create_vehicle_box(self.goal[0], self.goal[1], self.goal[2]))
        except Exception:
            self.goal_box_poly = None
        self.traj = [self.state]
        self._viz_update(force=True)
        return self._make_obs()

    def _angle_diff_like_original(self, angle1: float, angle2: float) -> float:
        angle_dif = math.acos(math.cos(float(angle1) - float(angle2)))
        return angle_dif if angle_dif < math.pi / 2.0 else math.pi - angle_dif

    def _box_union_reward_increment(self) -> float:
        if self.goal_box_poly is None:
            return 0.0
        try:
            vehicle_poly = Polygon(self.map.vehicle.create_vehicle_box(self.state[0], self.state[1], self.state[2]))
            dest_area = max(self.goal_box_poly.area, 1e-6)
            union_area = vehicle_poly.intersection(self.goal_box_poly).area
            box_union_reward = float(union_area / max(1e-6, (2.0 * dest_area - union_area)))
            if box_union_reward < self.accum_arrive_reward:
                return 0.0
            prev = self.accum_arrive_reward
            self.accum_arrive_reward = box_union_reward
            return float(box_union_reward - prev)
        except Exception:
            return 0.0

    def _continue_reward(self, prev_dist: float, dist: float, prev_yaw: float, yaw: float) -> float:
        # Closer to original HOPE reward_info design:
        # time_cost, rs_dist_reward, dist_reward, angle_reward, box_union_reward.
        time_cost = -math.tanh(float(self.steps) / max(1.0, 10.0 * float(self.max_steps)))
        dist_norm_ratio = max(float(self.initial_dist), 10.0)
        dist_reward = float(prev_dist / dist_norm_ratio - dist / dist_norm_ratio)
        prev_angle_diff = self._angle_diff_like_original(prev_yaw, self.goal[2])
        angle_diff = self._angle_diff_like_original(yaw, self.goal[2])
        angle_reward = float(prev_angle_diff / math.pi - angle_diff / math.pi)
        box_union_reward = self._box_union_reward_increment()
        if abs(self.reward_w_rs_dist) > 1e-12:
            rs_norm = max(float(self.initial_dist), 1e-6)
            rs_dist_reward = float(math.exp(-dist / rs_norm) - math.exp(-prev_dist / rs_norm))
        else:
            rs_dist_reward = 0.0
        reward = (
            self.reward_w_time_cost * time_cost
            + self.reward_w_rs_dist * rs_dist_reward
            + self.reward_w_dist * dist_reward
            + self.reward_w_angle * angle_reward
            + self.reward_w_box_union * box_union_reward
        )
        return float(reward) * self.reward_ratio

    def _viz_update(self, force: bool = False) -> None:
        if not self.viz_live:
            return
        if (not force) and (self.steps % self.viz_every_steps != 0):
            return
        if not self._viz_started and hasattr(self.map, "show_map_live_begin"):
            try:
                self.map.show_map_live_begin(viz=True)
                self._viz_started = True
            except Exception:
                return
        if hasattr(self.map, "show_map_live_update"):
            try:
                pts = self.traj[-self.viz_max_points :]
                self.map.show_map_live_update(pts)
            except Exception:
                pass

    def close(self) -> None:
        if self.viz_live and self._viz_started and hasattr(self.map, "show_map_live_end"):
            try:
                self.map.show_map_live_end(block=False)
            except Exception:
                pass

    def _action_from_transition(self, s: Pose, sn: Pose) -> Optional[int]:
        dx = sn[0] - s[0]
        dy = sn[1] - s[1]
        ds = np.hypot(dx, dy)
        if ds <= 1e-6:
            return None

        along = dx * np.cos(s[2]) + dy * np.sin(s[2])
        sign = 1.0 if along >= 0.0 else -1.0

        dyaw = normalize_angle(sn[2] - s[2])
        travel = sign * max(self.planner.step_len, 1e-6)
        kappa = dyaw / travel
        kappa = float(np.clip(kappa, -self.planner.kappa_max, self.planner.kappa_max))

        # RS path discretization is based on 1-step motion, so first map to unit primitives.
        best_i = None
        best_err = 1e9
        for i, a in enumerate(self.actions):
            if a[1] * sign <= 0:
                continue
            if abs(abs(a[1]) - 1.0) > 1e-6:
                continue
            err = abs(a[0] - kappa)
            if err < best_err:
                best_err = err
                best_i = i

        if best_i is None:
            arr = np.asarray(self.actions, dtype=np.float64)
            target = np.array([kappa, sign * 1.0], dtype=np.float64)
            d2 = np.sum((arr - target.reshape(1, 2)) ** 2, axis=1)
            best_i = int(np.argmin(d2))
        return int(best_i)

    def _build_rs_queue(self) -> bool:
        rs_path = plan_rs_path(
            self.map,
            self.state,
            self.goal,
            maxc=self.planner.kappa_max,
            step_size=self.planner.step_len,
            penalty_weight=self.planner.penalty_weight,
        )
        if not rs_path or len(rs_path) < 2:
            return False

        q: List[int] = []
        for i in range(len(rs_path) - 1):
            aidx = self._action_from_transition(rs_path[i], rs_path[i + 1])
            if aidx is not None:
                q.append(aidx)

        if len(q) == 0:
            return False

        self.rs_action_queue = q[: max(1, self.max_steps // 2)]
        return True

    def _rollout_once_with_reason(self, s: Pose, action: Tuple[float, float]) -> Tuple[Optional[Pose], Optional[str]]:
        x, y, yaw = s
        kappa, sign = action
        travel = sign * self.planner.step_len
        for i in range(1, self.planner.sim_substeps + 1):
            t = i / self.planner.sim_substeps
            ds = travel * t
            dth = kappa * ds
            xi = x + ds * math.cos(yaw + 0.5 * dth)
            yi = y + ds * math.sin(yaw + 0.5 * dth)
            yiaw = self.planner._normalize_angle(yaw + dth)
            if not self.planner._in_bounds(xi, yi):
                return None, "outbound"
            if not self.planner._is_pose_free(xi, yi, yiaw):
                return None, "collided"
        return self.planner._propagate(x, y, yaw, kappa, travel), None

    def step(self, action_idx: int) -> StepResult:
        used_rs = False
        chosen_idx = int(action_idx)

        if self.use_rs_assist:
            if len(self.rs_action_queue) > 0:
                used_rs = True
                chosen_idx = int(self.rs_action_queue.pop(0))
            else:
                dist_goal = np.hypot(self.goal[0] - self.state[0], self.goal[1] - self.state[1])
                if dist_goal <= self.rs_trigger_dist and (self.steps % self.rs_every_steps == 0):
                    if self._build_rs_queue() and len(self.rs_action_queue) > 0:
                        used_rs = True
                        chosen_idx = int(self.rs_action_queue.pop(0))

        a = self.actions[int(chosen_idx)]
        # Macro primitive: keep timeout accounting close to physical segments.
        primitive_span = max(1, int(round(abs(float(a[1])))))
        self.steps += primitive_span
        prev_state = self.state
        ns, fail_reason = self._rollout_once_with_reason(self.state, a)

        if ns is None:
            self._update_curriculum_result(False)
            terminal_reward = (
                self.reward_continue_outbound if fail_reason == "outbound" else self.reward_continue_collided
            )
            return StepResult(
                obs=self._make_obs(),
                reward=float(terminal_reward * self.reward_ratio),
                done=True,
                success=False,
                action_idx=chosen_idx,
                used_rs=used_rs,
                end_reason=str(fail_reason if fail_reason is not None else "collided"),
            )

        self.state = ns
        self.traj.append(self.state)
        dist = float(np.hypot(self.goal[0] - self.state[0], self.goal[1] - self.state[1]))
        reward = self._continue_reward(
            prev_dist=self.prev_dist,
            dist=dist,
            prev_yaw=float(prev_state[2]),
            yaw=float(self.state[2]),
        )
        self.prev_dist = dist

        success = self._is_goal(self.state)
        if success:
            reward = float(self.reward_continue_arrived * self.reward_ratio)
            self._update_curriculum_result(True)
            self._viz_update(force=True)
            return StepResult(
                obs=self._make_obs(),
                reward=float(reward),
                done=True,
                success=True,
                action_idx=chosen_idx,
                used_rs=used_rs,
                end_reason="arrived",
            )

        if self.steps >= self.max_steps:
            # If close enough to goal, allow a small RS-guided grace window before timeout.
            if self._outtime_grace_remaining > 0:
                dist_goal = np.hypot(self.goal[0] - self.state[0], self.goal[1] - self.state[1])
                if self.use_rs_assist and dist_goal <= self.outtime_force_rs_dist:
                    if len(self.rs_action_queue) == 0:
                        self._build_rs_queue()
                    if len(self.rs_action_queue) > 0:
                        self._outtime_grace_remaining -= 1
                        self._viz_update(force=False)
                        return StepResult(
                            obs=self._make_obs(),
                            reward=float(reward),
                            done=False,
                            success=False,
                            action_idx=chosen_idx,
                            used_rs=used_rs,
                            end_reason="continue",
                        )
            reward = float(self.reward_continue_outtime * self.reward_ratio)
            self._update_curriculum_result(False)
            self._viz_update(force=True)
            return StepResult(
                obs=self._make_obs(),
                reward=float(reward),
                done=True,
                success=False,
                action_idx=chosen_idx,
                used_rs=used_rs,
                end_reason="outtime",
            )

        self._viz_update(force=False)
        return StepResult(
            obs=self._make_obs(),
            reward=float(reward),
            done=False,
            success=False,
            action_idx=chosen_idx,
            used_rs=used_rs,
            end_reason="continue",
        )


class RolloutBuffer:
    def __init__(self) -> None:
        self.lidar: List[np.ndarray] = []
        self.target: List[np.ndarray] = []
        self.action_mask: List[np.ndarray] = []
        self.actions: List[np.ndarray] = []
        self.log_probs: List[float] = []
        self.rewards: List[float] = []
        self.dones: List[float] = []
        self.values: List[float] = []
        self.used_rs: List[float] = []

    def add(
        self,
        obs: Dict,
        action_vec: np.ndarray,
        logp: float,
        rew: float,
        done: float,
        val: float,
        used_rs: float,
    ) -> None:
        self.lidar.append(np.asarray(obs["lidar"], dtype=np.float32))
        self.target.append(np.asarray(obs["target"], dtype=np.float32))
        self.action_mask.append(np.asarray(obs["action_mask"], dtype=np.float32))
        self.actions.append(np.asarray(action_vec, dtype=np.float32))
        self.log_probs.append(float(logp))
        self.rewards.append(float(rew))
        self.dones.append(float(done))
        self.values.append(float(val))
        self.used_rs.append(float(used_rs))

    def clear(self) -> None:
        self.__init__()


class BCReplayBuffer:
    """Replay buffer for behavior-cloning samples from successful trajectories."""

    def __init__(self, capacity: int) -> None:
        self.capacity = max(1, int(capacity))
        self.lidar: deque = deque(maxlen=self.capacity)
        self.target: deque = deque(maxlen=self.capacity)
        self.action_mask: deque = deque(maxlen=self.capacity)
        self.actions: deque = deque(maxlen=self.capacity)
        self.used_rs: deque = deque(maxlen=self.capacity)

    def __len__(self) -> int:
        return len(self.actions)

    def add(self, obs: Dict[str, np.ndarray], action_vec: np.ndarray, used_rs: bool) -> None:
        self.lidar.append(np.asarray(obs["lidar"], dtype=np.float32).copy())
        self.target.append(np.asarray(obs["target"], dtype=np.float32).copy())
        self.action_mask.append(np.asarray(obs["action_mask"], dtype=np.float32).copy())
        self.actions.append(np.asarray(action_vec, dtype=np.float32).copy())
        self.used_rs.append(1.0 if used_rs else 0.0)

    def sample(self, batch_size: int, device: torch.device):
        n = len(self)
        m = min(max(1, int(batch_size)), n)
        idx = np.random.randint(0, n, size=m)
        obs = {
            "lidar": torch.from_numpy(np.asarray([self.lidar[i] for i in idx], dtype=np.float32)).to(device),
            "target": torch.from_numpy(np.asarray([self.target[i] for i in idx], dtype=np.float32)).to(device),
            "action_mask": torch.from_numpy(np.asarray([self.action_mask[i] for i in idx], dtype=np.float32)).to(device),
        }
        action = torch.from_numpy(np.asarray([self.actions[i] for i in idx], dtype=np.float32)).to(device)
        used_rs = torch.from_numpy(np.asarray([self.used_rs[i] for i in idx], dtype=np.float32)).to(device)
        return obs, action, used_rs


def compute_gae(rewards, dones, values, gamma: float, lam: float, last_value: float):
    n = len(rewards)
    adv = np.zeros(n, dtype=np.float32)
    gae = 0.0
    next_value = float(last_value)
    for t in reversed(range(n)):
        non_terminal = 1.0 - float(dones[t])
        delta = float(rewards[t]) + gamma * next_value * non_terminal - float(values[t])
        gae = delta + gamma * lam * non_terminal * gae
        adv[t] = gae
        next_value = float(values[t])
    ret = adv + np.asarray(values, dtype=np.float32)
    return adv, ret


def train(args) -> None:
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    if device.type == "cuda":
        print(f"[Device] Using GPU: {torch.cuda.get_device_name(device)} ({device})")
    else:
        print(f"[Device] Using CPU: {device}")

    writer = None
    if not args.no_tb:
        if SummaryWriter is None:
            print("[TB] TensorBoard is unavailable. Install with: pip install tensorboard")
        else:
            run_name = args.tb_run_name if args.tb_run_name else time.strftime("run_%Y%m%d_%H%M%S")
            tb_dir = os.path.join(args.tb_logdir, run_name)
            writer = SummaryWriter(log_dir=tb_dir)
            print(f"[TB] logging to: {tb_dir}")

    mp = MapBase(
        args.map,
        transform_width=args.map_width,
        transform_height=args.map_height,
        vehicle_length=args.vehicle_length,
        vehicle_width=args.vehicle_width,
        enable_dual_inflation=args.enable_dual_inflation,
    )
    primitive_lengths = parse_primitive_lengths(args.primitive_lengths)
    curriculum_thresholds = parse_curriculum_thresholds(args.curriculum_gate_thresholds, n_bins=4)
    curriculum_target_sr = parse_curriculum_thresholds(args.curriculum_target_sr, n_bins=4)
    train_bin_probs = parse_bin_sampling_probs(args.train_bin_sampling_probs, n_bins=4)
    train_case_pool = load_case_pool_from_json(
        path=args.train_cases_file,
        min_solvers=args.train_case_min_solvers,
        require_solvability=args.train_cases_require_solvability,
    )
    if args.train_cases_file:
        print(
            f"[TrainCase] loaded={len(train_case_pool)} from {args.train_cases_file} "
            f"(min_solvers={args.train_case_min_solvers}, require={args.train_cases_require_solvability})"
        )

    env = HopeParkingEnv(
        map_obj=mp,
        max_curvature=args.max_curvature,
        step_len=args.step_len,
        curvature_samples=args.curvature_samples,
        primitive_lengths=primitive_lengths,
        allow_reverse=args.allow_reverse,
        mask_horizon=args.mask_horizon,
        sim_substeps=args.sim_substeps,
        max_steps=args.max_steps,
        goal_from_list=args.goal_from_list,
        use_rs_assist=args.use_rs_assist,
        rs_trigger_dist=args.rs_trigger_dist,
        rs_every_steps=args.rs_every_steps,
        use_curriculum=(not args.no_curriculum),
        curriculum_episodes=args.curriculum_episodes,
        curriculum_mode=args.curriculum_mode,
        curriculum_gate_thresholds=curriculum_thresholds,
        curriculum_target_sr=curriculum_target_sr,
        curriculum_gate_min_episodes=args.curriculum_gate_min_episodes,
        train_case_pool=train_case_pool,
        train_bin_sampling_probs=train_bin_probs,
        viz_live=args.viz_train,
        viz_every_steps=args.viz_every_steps,
        viz_max_points=args.viz_max_points,
        lidar_num=args.lidar_num,
        lidar_range=args.lidar_range,
        lidar_step=args.lidar_step,
        reward_ratio=args.reward_ratio,
        reward_w_time_cost=args.reward_w_time_cost,
        reward_w_rs_dist=args.reward_w_rs_dist,
        reward_w_dist=args.reward_w_dist,
        reward_w_angle=args.reward_w_angle,
        reward_w_box_union=args.reward_w_box_union,
        reward_continue_outbound=args.reward_outbound,
        reward_continue_outtime=args.reward_outtime,
        reward_continue_arrived=args.reward_arrived,
        reward_continue_collided=args.reward_collided,
        outtime_grace_steps=args.outtime_grace_steps,
        outtime_force_rs_dist=args.outtime_force_rs_dist,
    )
    eval_env = HopeParkingEnv(
        map_obj=mp,
        max_curvature=args.max_curvature,
        step_len=args.step_len,
        curvature_samples=args.curvature_samples,
        primitive_lengths=primitive_lengths,
        allow_reverse=args.allow_reverse,
        mask_horizon=args.mask_horizon,
        sim_substeps=args.sim_substeps,
        max_steps=args.max_steps,
        goal_from_list=args.goal_from_list,
        # Evaluate the full HOPE pipeline by default (RL + RS).
        use_rs_assist=(not args.eval_no_rs),
        rs_trigger_dist=args.rs_trigger_dist,
        rs_every_steps=args.rs_every_steps,
        use_curriculum=False,
        curriculum_episodes=args.curriculum_episodes,
        curriculum_mode=args.curriculum_mode,
        curriculum_gate_thresholds=curriculum_thresholds,
        curriculum_target_sr=curriculum_target_sr,
        curriculum_gate_min_episodes=args.curriculum_gate_min_episodes,
        train_case_pool=None,
        train_bin_sampling_probs=train_bin_probs,
        viz_live=False,
        viz_every_steps=args.viz_every_steps,
        viz_max_points=args.viz_max_points,
        lidar_num=args.lidar_num,
        lidar_range=args.lidar_range,
        lidar_step=args.lidar_step,
        reward_ratio=args.reward_ratio,
        reward_w_time_cost=args.reward_w_time_cost,
        reward_w_rs_dist=args.reward_w_rs_dist,
        reward_w_dist=args.reward_w_dist,
        reward_w_angle=args.reward_w_angle,
        reward_w_box_union=args.reward_w_box_union,
        reward_continue_outbound=args.reward_outbound,
        reward_continue_outtime=args.reward_outtime,
        reward_continue_arrived=args.reward_arrived,
        reward_continue_collided=args.reward_collided,
        outtime_grace_steps=args.outtime_grace_steps,
        outtime_force_rs_dist=args.outtime_force_rs_dist,
    )

    actions = build_action_space(
        args.max_curvature,
        args.curvature_samples,
        args.allow_reverse,
        primitive_lengths=primitive_lengths,
    )
    obs0 = env.reset()
    action_mask_dim = len(actions)
    speed_max = max(abs(float(a[1])) for a in actions) if len(actions) > 0 else 1.0

    net = MultiModalGaussianActorCritic(
        lidar_dim=args.lidar_num,
        target_dim=5,
        action_mask_dim=action_mask_dim,
        hidden_dim=args.hidden_dim,
        kappa_max=args.max_curvature,
        speed_max=speed_max,
    ).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    obs_norm = RunningObsNorm(enabled=(not args.no_state_norm))

    buffer = RolloutBuffer()
    bc_buffer = BCReplayBuffer(capacity=args.bc_buffer_size)
    obs = obs0
    episode = 0
    ep_return = 0.0
    ep_len = 0
    succ_window: List[int] = []
    rs_step_window: List[int] = []
    timeout_window: List[int] = []
    arrived_window: List[int] = []
    collided_window: List[int] = []
    outbound_window: List[int] = []
    outtime_window: List[int] = []
    # Keep one full running path; only successful episodes are imported into BC replay.
    ep_transitions: List[Tuple[Dict[str, np.ndarray], np.ndarray, bool]] = []

    total_updates = max(1, args.total_steps // args.rollout_steps)
    global_step = 0
    start_update = 1
    best_sr = -1.0
    best_eval_sr = -1.0
    bad_eval_count = 0
    rollback_count = 0
    best_ckpt_path = args.best_save_path if args.best_save_path else (os.path.splitext(args.save_path)[0] + "_best.pt")

    # Fixed validation set: stable benchmark prevents moving-window metric from hiding regressions.
    eval_cases: List[Dict[str, Any]] = []
    if args.eval_cases_file and os.path.exists(args.eval_cases_file):
        eval_pool = load_case_pool_from_json(
            path=args.eval_cases_file,
            min_solvers=args.eval_case_min_solvers,
            require_solvability=args.eval_cases_require_solvability,
        )
        for c in eval_pool:
            eval_cases.append(
                {
                    "start": c["start"],
                    "goal": c["goal"],
                    "bucket_idx": int(c.get("bucket_idx", -1)),
                }
            )
        if len(eval_cases) > int(args.eval_cases):
            eval_cases = eval_cases[: int(args.eval_cases)]
        print(
            f"[EvalCase] loaded {len(eval_cases)} cases from {args.eval_cases_file} "
            f"(min_solvers={args.eval_case_min_solvers}, require={args.eval_cases_require_solvability})"
        )
    else:
        py_state = random.getstate()
        np_state = np.random.get_state()
        random.seed(int(args.eval_seed))
        np.random.seed(int(args.eval_seed))
        for _ in range(args.eval_cases):
            s, g = eval_env.sampler.sample_start_and_goal()
            eval_cases.append({"start": s, "goal": g, "bucket_idx": -1})
        random.setstate(py_state)
        np.random.set_state(np_state)
        if args.eval_cases_file:
            print(f"[EvalCase] file not found: {args.eval_cases_file}, fallback to random fixed set.")
    best_model_state = deepcopy(net.state_dict())
    best_optimizer_state = deepcopy(opt.state_dict())
    best_obs_norm_state = deepcopy(obs_norm.state_dict())

    if args.resume_path:
        ckpt = torch.load(args.resume_path, map_location=device)
        ckpt_actions = ckpt.get("action_space", None)
        if ckpt_actions is not None and len(ckpt_actions) != len(actions):
            print(
                f"[Resume][Warn] action space size mismatch: ckpt={len(ckpt_actions)} current={len(actions)}. "
                f"Please ensure --primitive-lengths is consistent."
            )
        net.load_state_dict(ckpt["model_state"])
        if "optimizer_state" in ckpt:
            opt.load_state_dict(ckpt["optimizer_state"])
        global_step = int(ckpt.get("global_step", 0))
        episode = int(ckpt.get("episode", 0))
        env.episode_count = int(ckpt.get("env_episode_count", episode))
        succ_window = [int(v) for v in ckpt.get("succ_window", [])][-100:]
        rs_step_window = [int(v) for v in ckpt.get("rs_step_window", [])][-2000:]
        timeout_window = [int(v) for v in ckpt.get("timeout_window", [])][-100:]
        arrived_window = [int(v) for v in ckpt.get("arrived_window", [])][-100:]
        collided_window = [int(v) for v in ckpt.get("collided_window", [])][-100:]
        outbound_window = [int(v) for v in ckpt.get("outbound_window", [])][-100:]
        outtime_window = [int(v) for v in ckpt.get("outtime_window", [])][-100:]
        start_update = int(ckpt.get("update_idx", 0)) + 1
        best_sr = float(ckpt.get("best_sr", -1.0))
        best_eval_sr = float(ckpt.get("best_eval_sr", -1.0))
        bad_eval_count = int(ckpt.get("bad_eval_count", 0))
        rollback_count = int(ckpt.get("rollback_count", 0))
        if "obs_norm_state" in ckpt:
            obs_norm.load_state_dict(ckpt["obs_norm_state"])
        if "eval_cases" in ckpt:
            eval_cases = []
            for item in ckpt["eval_cases"]:
                s = tuple(float(v) for v in item["start"])
                g = tuple(float(v) for v in item["goal"])
                eval_cases.append(
                    {
                        "start": s,
                        "goal": g,
                        "bucket_idx": int(item.get("bucket_idx", -1)),
                    }
                )
        if "best_model_state" in ckpt and "best_optimizer_state" in ckpt and "best_obs_norm_state" in ckpt:
            best_model_state = ckpt["best_model_state"]
            best_optimizer_state = ckpt["best_optimizer_state"]
            best_obs_norm_state = ckpt["best_obs_norm_state"]
        print(f"[Resume] loaded {args.resume_path}: update={start_update-1}, episode={episode}, step={global_step}")

    if start_update > total_updates:
        print(
            f"[Train] nothing to do: start_update={start_update} > total_updates={total_updates}. "
            f"Increase --total-steps or lower --rollout-steps."
        )
        env.close()
        if writer is not None:
            writer.close()
        return

    print(
        f"[Train] total_steps={args.total_steps}, rollout_steps={args.rollout_steps}, "
        f"updates={total_updates}, start_update={start_update}, minibatch={args.minibatch_size}, "
        f"epochs/update={args.update_epochs}, bc={'on' if args.use_bc else 'off'}, "
        f"primitive_lengths={primitive_lengths}, action_dim={len(actions)}, "
        f"curriculum={args.curriculum_mode}, train_case_pool={len(train_case_pool)}, "
        f"target_sr={curriculum_target_sr}, gate={curriculum_thresholds}, bin_probs={train_bin_probs}"
    )
    train_start_time = time.time()

    def save_checkpoint(update_idx: int) -> None:
        ckpt = {
            "model_type": "multimodal_gaussian_v1",
            "model_state": net.state_dict(),
            "optimizer_state": opt.state_dict(),
            "hidden_dim": args.hidden_dim,
            "max_curvature": args.max_curvature,
            "curvature_samples": args.curvature_samples,
            "allow_reverse": args.allow_reverse,
            "action_space": actions,
            "primitive_lengths": primitive_lengths,
            "speed_max": float(speed_max),
            "lidar_num": args.lidar_num,
            "lidar_range": args.lidar_range,
            "lidar_step": args.lidar_step,
            "global_step": int(global_step),
            "episode": int(episode),
            "env_episode_count": int(env.episode_count),
            "succ_window": succ_window,
            "rs_step_window": rs_step_window,
            "timeout_window": timeout_window,
            "arrived_window": arrived_window,
            "collided_window": collided_window,
            "outbound_window": outbound_window,
            "outtime_window": outtime_window,
            "update_idx": int(update_idx),
            "best_sr": float(best_sr),
            "best_eval_sr": float(best_eval_sr),
            "bad_eval_count": int(bad_eval_count),
            "rollback_count": int(rollback_count),
            "obs_norm_state": obs_norm.state_dict(),
            "best_model_state": best_model_state,
            "best_optimizer_state": best_optimizer_state,
            "best_obs_norm_state": best_obs_norm_state,
            "eval_cases": [
                {"start": list(c["start"]), "goal": list(c["goal"]), "bucket_idx": int(c.get("bucket_idx", -1))}
                for c in eval_cases
            ],
            "args": vars(args),
        }
        torch.save(ckpt, args.save_path)

    def evaluate_fixed_set() -> Tuple[float, float, float, Dict[str, Dict[str, float]]]:
        if len(eval_cases) == 0:
            return 0.0, 0.0, 0.0, {}
        bucket_name = {0: "easy", 1: "normal", 2: "hard", 3: "extreme"}
        per_bucket: Dict[str, Dict[str, float]] = {
            name: {"n": 0.0, "succ": 0.0, "timeout": 0.0, "len_sum": 0.0}
            for name in bucket_name.values()
        }
        succ = 0
        timeout = 0
        ep_len_sum = 0.0
        for case_item in eval_cases:
            s = case_item["start"]
            g = case_item["goal"]
            bidx = int(case_item.get("bucket_idx", -1))
            bname = bucket_name.get(bidx, None)
            obs_eval = eval_env.reset_to(s, g)
            done = False
            local_len = 0
            for _ in range(max(1, int(args.eval_max_steps))):
                norm_obs_eval = obs_norm.normalize_obs(obs_eval, update=False)
                obs_t_eval = obs_to_torch(norm_obs_eval, device)
                with torch.no_grad():
                    mean_e, std_e, _ = net(obs_t_eval)
                mean_np_e = mean_e.squeeze(0).cpu().numpy()
                std_np_e = std_e.squeeze(0).cpu().numpy()
                # Deterministic eval on fixed set: track policy quality without exploration noise.
                aidx = greedy_masked_action_from_gaussian(
                    mean=mean_np_e,
                    std=std_np_e,
                    actions=eval_env.actions,
                    action_mask=obs_eval["action_mask"],
                )
                step_eval = eval_env.step(aidx)
                obs_eval = step_eval.obs
                local_len += 1
                if step_eval.done:
                    done = True
                    if step_eval.success:
                        succ += 1
                        if bname is not None:
                            per_bucket[bname]["succ"] += 1.0
                    elif step_eval.end_reason == "outtime":
                        timeout += 1
                        if bname is not None:
                            per_bucket[bname]["timeout"] += 1.0
                    break
            if not done:
                timeout += 1
                if bname is not None:
                    per_bucket[bname]["timeout"] += 1.0
            ep_len_sum += float(local_len)
            if bname is not None:
                per_bucket[bname]["n"] += 1.0
                per_bucket[bname]["len_sum"] += float(local_len)
        n_eval = float(len(eval_cases))
        bucket_metrics: Dict[str, Dict[str, float]] = {}
        for name, raw in per_bucket.items():
            n = float(raw["n"])
            if n <= 0.0:
                continue
            bucket_metrics[name] = {
                "n": n,
                "sr": float(raw["succ"] / n),
                "timeout": float(raw["timeout"] / n),
                "len": float(raw["len_sum"] / n),
            }
        return succ / n_eval, timeout / n_eval, ep_len_sum / n_eval, bucket_metrics

    for update_idx in range(start_update, total_updates + 1):
        update_start_time = time.time()
        buffer.clear()
        bc_success_paths = 0
        bc_added_samples = 0

        progress_u = float(update_idx) / float(max(1, total_updates))
        update_epochs_eff = int(args.update_epochs)
        lr_eff = float(args.lr)
        if progress_u >= float(args.late_phase_start):
            # Late phase: lower update aggressiveness to reduce policy collapse.
            update_epochs_eff = max(1, int(args.late_phase_update_epochs))
            lr_eff = max(float(args.min_lr), float(args.lr) * float(args.late_phase_lr_scale))
        for pg in opt.param_groups:
            pg["lr"] = float(lr_eff)

        for _ in range(args.rollout_steps):
            norm_obs = obs_norm.normalize_obs(obs, update=False)
            obs_t = obs_to_torch(norm_obs, device)
            with torch.no_grad():
                mean_t, std_t, value_t = net(obs_t)
                mean_np = mean_t.squeeze(0).cpu().numpy()
                std_np = std_t.squeeze(0).cpu().numpy()

            sampled_idx, _, _ = sample_masked_action_from_gaussian(
                mean=mean_np,
                std=std_np,
                actions=env.actions,
                action_mask=obs["action_mask"],
            )

            step = env.step(sampled_idx)
            rs_step_window.append(1 if step.used_rs else 0)
            if len(rs_step_window) > 2000:
                rs_step_window.pop(0)

            executed_action = np.asarray(env.actions[int(step.action_idx)], dtype=np.float32)
            log_prob = gaussian_log_prob_np(mean_np, std_np, executed_action)
            ep_transitions.append(
                (
                    {
                        "lidar": np.asarray(norm_obs["lidar"], dtype=np.float32).copy(),
                        "target": np.asarray(norm_obs["target"], dtype=np.float32).copy(),
                        "action_mask": np.asarray(norm_obs["action_mask"], dtype=np.float32).copy(),
                    },
                    executed_action.copy(),
                    bool(step.used_rs),
                )
            )

            buffer.add(
                obs=norm_obs,
                action_vec=executed_action,
                logp=log_prob,
                rew=step.reward,
                done=float(step.done),
                val=float(value_t.item()),
                used_rs=1.0 if step.used_rs else 0.0,
            )

            obs_norm.normalize_obs(step.obs, update=True)
            obs = step.obs
            ep_return += step.reward
            ep_len += 1
            global_step += 1

            if step.done:
                succ_window.append(1 if step.success else 0)
                if len(succ_window) > 100:
                    succ_window.pop(0)
                is_arrived = 1 if step.end_reason == "arrived" else 0
                is_collided = 1 if step.end_reason == "collided" else 0
                is_outbound = 1 if step.end_reason == "outbound" else 0
                is_outtime = 1 if step.end_reason == "outtime" else 0
                arrived_window.append(is_arrived)
                collided_window.append(is_collided)
                outbound_window.append(is_outbound)
                outtime_window.append(is_outtime)
                if len(arrived_window) > 100:
                    arrived_window.pop(0)
                if len(collided_window) > 100:
                    collided_window.pop(0)
                if len(outbound_window) > 100:
                    outbound_window.pop(0)
                if len(outtime_window) > 100:
                    outtime_window.pop(0)
                timeout_window.append(is_outtime)
                if len(timeout_window) > 100:
                    timeout_window.pop(0)
                episode += 1

                sr = float(np.mean(succ_window)) if succ_window else 0.0
                rs_ratio = float(np.mean(rs_step_window)) if rs_step_window else 0.0
                timeout_ratio = float(np.mean(timeout_window)) if timeout_window else 0.0
                arrived_ratio = float(np.mean(arrived_window)) if arrived_window else 0.0
                collided_ratio = float(np.mean(collided_window)) if collided_window else 0.0
                outbound_ratio = float(np.mean(outbound_window)) if outbound_window else 0.0
                outtime_ratio = float(np.mean(outtime_window)) if outtime_window else 0.0
                if episode % max(1, args.log_every_episodes) == 0:
                    print(
                        f"ep={episode} step={global_step} return={ep_return:.3f} len={ep_len} "
                        f"success_rate100={sr:.3f} rs_ratio={rs_ratio:.3f} timeout100={timeout_ratio:.3f} "
                        f"arrived100={arrived_ratio:.3f} collided100={collided_ratio:.3f} "
                        f"outbound100={outbound_ratio:.3f} outtime100={outtime_ratio:.3f}"
                    )
                if writer is not None:
                    writer.add_scalar("train/episode_return", float(ep_return), episode)
                    writer.add_scalar("train/episode_len", float(ep_len), episode)
                    writer.add_scalar("train/episode_success", 1.0 if step.success else 0.0, episode)
                    writer.add_scalar("train/success_rate100", sr, episode)
                    writer.add_scalar("train/rs_ratio", rs_ratio, episode)
                    writer.add_scalar("train/timeout_rate100", timeout_ratio, episode)
                    writer.add_scalar("train/arrived_rate100", arrived_ratio, episode)
                    writer.add_scalar("train/collided_rate100", collided_ratio, episode)
                    writer.add_scalar("train/outbound_rate100", outbound_ratio, episode)
                    writer.add_scalar("train/outtime_rate100", outtime_ratio, episode)

                if step.success and args.use_bc:
                    bc_success_paths += 1
                    for bc_obs, bc_action, bc_used_rs in ep_transitions:
                        if args.bc_source == "rs" and (not bc_used_rs):
                            continue
                        if args.bc_source == "policy" and bc_used_rs:
                            continue
                        bc_buffer.add(bc_obs, bc_action, bc_used_rs)
                        bc_added_samples += 1
                ep_transitions.clear()
                obs = env.reset()
                ep_return = 0.0
                ep_len = 0

        with torch.no_grad():
            last_obs = obs_norm.normalize_obs(obs, update=False)
            last_obs_t = obs_to_torch(last_obs, device)
            _, _, last_v_t = net(last_obs_t)
            last_v = float(last_v_t.item())

        adv, ret = compute_gae(
            buffer.rewards,
            buffer.dones,
            buffer.values,
            gamma=args.gamma,
            lam=args.gae_lambda,
            last_value=last_v,
        )
        adv = (adv - adv.mean()) / (adv.std() + 1e-6)

        batch_obs = {
            "lidar": torch.from_numpy(np.asarray(buffer.lidar, dtype=np.float32)).to(device),
            "target": torch.from_numpy(np.asarray(buffer.target, dtype=np.float32)).to(device),
            "action_mask": torch.from_numpy(np.asarray(buffer.action_mask, dtype=np.float32)).to(device),
        }
        action_t = torch.from_numpy(np.asarray(buffer.actions, dtype=np.float32)).to(device)
        old_logp_t = torch.from_numpy(np.asarray(buffer.log_probs, dtype=np.float32)).to(device)
        adv_t = torch.from_numpy(adv).to(device)
        ret_t = torch.from_numpy(ret).to(device)
        used_rs_t = torch.from_numpy(np.asarray(buffer.used_rs, dtype=np.float32)).to(device)

        n = action_t.shape[0]
        actor_losses: List[float] = []
        critic_losses: List[float] = []
        entropy_values: List[float] = []
        bc_losses: List[float] = []
        ids = np.arange(n)
        bc_progress = min(1.0, max(0.0, float(update_idx) / max(1, int(args.bc_coef_decay_updates))))
        bc_coef = float(args.bc_coef + (args.bc_coef_final - args.bc_coef) * bc_progress)
        enable_bc_update = (
            bool(args.use_bc)
            and update_idx >= int(args.bc_start_after_updates)
            and len(bc_buffer) >= int(args.bc_min_samples)
            and bc_coef > 0.0
        )

        for _ in range(update_epochs_eff):
            np.random.shuffle(ids)
            for st in range(0, n, args.minibatch_size):
                mb = ids[st : st + args.minibatch_size]
                if len(mb) == 0:
                    continue

                mb_obs = {k: v[mb] for k, v in batch_obs.items()}
                mean_b, std_b, value_b = net(mb_obs)
                dist_b = Normal(mean_b, std_b)

                logp_b = dist_b.log_prob(action_t[mb]).sum(dim=-1)
                entropy_b = dist_b.entropy().sum(dim=-1).mean()

                ratio = torch.exp(logp_b - old_logp_t[mb])
                s1 = ratio * adv_t[mb]
                s2 = torch.clamp(ratio, 1.0 - args.clip_eps, 1.0 + args.clip_eps) * adv_t[mb]
                raw_actor_loss = -torch.min(s1, s2)
                mb_rs = used_rs_t[mb]
                # RS-guided transitions can bias actor toward planner behavior, so we down-weight them.
                actor_w = torch.where(
                    mb_rs > 0.5,
                    torch.full_like(mb_rs, float(args.actor_rs_weight)),
                    torch.ones_like(mb_rs),
                )
                actor_loss = (raw_actor_loss * actor_w).sum() / (actor_w.sum() + 1e-8)
                critic_loss = F.mse_loss(value_b, ret_t[mb])
                bc_loss = torch.zeros((), dtype=torch.float32, device=device)
                if enable_bc_update:
                    bc_total = torch.zeros((), dtype=torch.float32, device=device)
                    for _ in range(max(1, int(args.bc_updates_per_minibatch))):
                        bc_obs_b, bc_action_b, bc_used_rs_b = bc_buffer.sample(args.bc_batch_size, device=device)
                        mean_bc, std_bc, _ = net(bc_obs_b)
                        dist_bc = Normal(mean_bc, std_bc)
                        bc_nll = -dist_bc.log_prob(bc_action_b).sum(dim=-1)
                        if args.bc_source == "all" and args.bc_rs_weight != 1.0:
                            w = torch.where(
                                bc_used_rs_b > 0.5,
                                torch.full_like(bc_used_rs_b, float(args.bc_rs_weight)),
                                torch.ones_like(bc_used_rs_b),
                            )
                            bc_nll = (bc_nll * w).sum() / (w.sum() + 1e-8)
                        else:
                            bc_nll = bc_nll.mean()
                        bc_total = bc_total + bc_nll
                    bc_loss = bc_total / float(max(1, int(args.bc_updates_per_minibatch)))
                loss = actor_loss + args.value_coef * critic_loss - args.entropy_coef * entropy_b + bc_coef * bc_loss

                actor_losses.append(float(actor_loss.detach().cpu().item()))
                critic_losses.append(float(critic_loss.detach().cpu().item()))
                entropy_values.append(float(entropy_b.detach().cpu().item()))
                bc_losses.append(float(bc_loss.detach().cpu().item()))

                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), args.max_grad_norm)
                opt.step()

        sr = float(np.mean(succ_window)) if succ_window else 0.0
        rs_ratio = float(np.mean(rs_step_window)) if rs_step_window else 0.0
        timeout_ratio = float(np.mean(timeout_window)) if timeout_window else 0.0
        arrived_ratio_u = float(np.mean(arrived_window)) if arrived_window else 0.0
        collided_ratio_u = float(np.mean(collided_window)) if collided_window else 0.0
        outbound_ratio_u = float(np.mean(outbound_window)) if outbound_window else 0.0
        outtime_ratio_u = float(np.mean(outtime_window)) if outtime_window else 0.0
        actor_mean = float(np.mean(actor_losses)) if actor_losses else float("nan")
        critic_mean = float(np.mean(critic_losses)) if critic_losses else float("nan")
        entropy_mean = float(np.mean(entropy_values)) if entropy_values else float("nan")
        bc_mean = float(np.mean(bc_losses)) if bc_losses else 0.0
        elapsed = time.time() - train_start_time
        progress = update_idx / max(1, total_updates)
        eta = (elapsed / progress) - elapsed if progress > 0 else 0.0

        print(
            f"[Update {update_idx}/{total_updates} | {progress*100:.1f}%] "
            f"step={global_step} ep={episode} sr100={sr:.3f} rs_ratio={rs_ratio:.3f} "
            f"timeout100={timeout_ratio:.3f} collided100={collided_ratio_u:.3f} "
            f"outbound100={outbound_ratio_u:.3f} outtime100={outtime_ratio_u:.3f} "
            f"actor={actor_mean:.4f} critic={critic_mean:.4f} ent={entropy_mean:.4f} "
            f"bc={bc_mean:.4f} bc_coef={bc_coef:.4f} bc_buf={len(bc_buffer)} "
            f"epochs={update_epochs_eff} lr={opt.param_groups[0]['lr']:.2e} active_bin={env.curriculum_active_bin} "
            f"dt={time.time()-update_start_time:.1f}s eta={eta:.1f}s"
        )

        if writer is not None:
            writer.add_scalar("train/actor_loss", actor_mean, update_idx)
            writer.add_scalar("train/critic_loss", critic_mean, update_idx)
            writer.add_scalar("train/entropy", entropy_mean, update_idx)
            writer.add_scalar("train/success_rate100_update", sr, update_idx)
            writer.add_scalar("train/rs_ratio_update", rs_ratio, update_idx)
            writer.add_scalar("train/timeout_rate100_update", timeout_ratio, update_idx)
            writer.add_scalar("train/arrived_rate100_update", arrived_ratio_u, update_idx)
            writer.add_scalar("train/collided_rate100_update", collided_ratio_u, update_idx)
            writer.add_scalar("train/outbound_rate100_update", outbound_ratio_u, update_idx)
            writer.add_scalar("train/outtime_rate100_update", outtime_ratio_u, update_idx)
            writer.add_scalar("train/global_step", float(global_step), update_idx)
            writer.add_scalar("train/lr", float(opt.param_groups[0]["lr"]), update_idx)
            writer.add_scalar("train/update_epochs_eff", float(update_epochs_eff), update_idx)
            writer.add_scalar("train/curriculum_active_bin", float(env.curriculum_active_bin), update_idx)
            writer.add_scalar("train/obs_norm_lidar_count", float(obs_norm.count.get("lidar", 0)), update_idx)
            writer.add_scalar("train/actor_rs_fraction_rollout", float(np.mean(buffer.used_rs)) if len(buffer.used_rs) > 0 else 0.0, update_idx)
            writer.add_scalar("train/bc_loss", bc_mean, update_idx)
            writer.add_scalar("train/bc_coef", bc_coef, update_idx)
            writer.add_scalar("train/bc_buffer_size", float(len(bc_buffer)), update_idx)
            writer.add_scalar("train/bc_success_paths_update", float(bc_success_paths), update_idx)
            writer.add_scalar("train/bc_added_samples_update", float(bc_added_samples), update_idx)

        if update_idx % max(1, args.eval_every_updates) == 0:
            eval_sr, eval_timeout, eval_len, eval_bucket_metrics = evaluate_fixed_set()
            if writer is not None:
                writer.add_scalar("eval/success_rate_fixed", eval_sr, update_idx)
                writer.add_scalar("eval/timeout_rate_fixed", eval_timeout, update_idx)
                writer.add_scalar("eval/episode_len_fixed", eval_len, update_idx)
                for bn, bm in eval_bucket_metrics.items():
                    writer.add_scalar(f"eval/sr_{bn}", float(bm["sr"]), update_idx)
                    writer.add_scalar(f"eval/timeout_{bn}", float(bm["timeout"]), update_idx)
                    writer.add_scalar(f"eval/len_{bn}", float(bm["len"]), update_idx)
                    writer.add_scalar(f"eval/n_{bn}", float(bm["n"]), update_idx)
            bucket_text = " ".join(
                [
                    f"{bn}:sr={bm['sr']:.3f},to={bm['timeout']:.3f},n={int(bm['n'])}"
                    for bn, bm in eval_bucket_metrics.items()
                ]
            )
            print(
                f"[Eval] update={update_idx} fixed_sr={eval_sr:.3f} fixed_timeout={eval_timeout:.3f} "
                f"fixed_len={eval_len:.1f} best_fixed_sr={best_eval_sr:.3f} "
                f"mode={'no_rs' if args.eval_no_rs else 'rl+rs'} "
                f"{bucket_text}"
            )
            if eval_sr > best_eval_sr:
                best_eval_sr = float(eval_sr)
                bad_eval_count = 0
                best_model_state = deepcopy(net.state_dict())
                best_optimizer_state = deepcopy(opt.state_dict())
                best_obs_norm_state = deepcopy(obs_norm.state_dict())
                best_ckpt = {
                    "model_type": "multimodal_gaussian_v1",
                    "model_state": best_model_state,
                    "optimizer_state": best_optimizer_state,
                    "hidden_dim": args.hidden_dim,
                    "max_curvature": args.max_curvature,
                    "curvature_samples": args.curvature_samples,
                    "allow_reverse": args.allow_reverse,
                    "action_space": actions,
                    "primitive_lengths": primitive_lengths,
                    "speed_max": float(speed_max),
                    "lidar_num": args.lidar_num,
                    "lidar_range": args.lidar_range,
                    "lidar_step": args.lidar_step,
                    "global_step": int(global_step),
                    "episode": int(episode),
                    "env_episode_count": int(env.episode_count),
                    "succ_window": succ_window,
                    "rs_step_window": rs_step_window,
                    "timeout_window": timeout_window,
                    "arrived_window": arrived_window,
                    "collided_window": collided_window,
                    "outbound_window": outbound_window,
                    "outtime_window": outtime_window,
                    "update_idx": int(update_idx),
                    "best_sr": float(best_sr),
                    "best_eval_sr": float(best_eval_sr),
                    "bad_eval_count": int(bad_eval_count),
                    "rollback_count": int(rollback_count),
                    "obs_norm_state": best_obs_norm_state,
                    "best_model_state": best_model_state,
                    "best_optimizer_state": best_optimizer_state,
                    "best_obs_norm_state": best_obs_norm_state,
                    "eval_cases": [
                        {"start": list(c["start"]), "goal": list(c["goal"]), "bucket_idx": int(c.get("bucket_idx", -1))}
                        for c in eval_cases
                    ],
                    "args": vars(args),
                }
                torch.save(best_ckpt, best_ckpt_path)
                print(f"[BestEval] new best fixed_sr={best_eval_sr:.4f}, saved: {best_ckpt_path}")
            else:
                bad_eval_count += 1
                if bad_eval_count >= max(1, args.rollback_patience):
                    # Roll back to best fixed-set model when policy drift is detected.
                    net.load_state_dict(best_model_state)
                    opt.load_state_dict(best_optimizer_state)
                    obs_norm.load_state_dict(best_obs_norm_state)
                    for pg in opt.param_groups:
                        pg["lr"] = max(args.min_lr, float(pg["lr"]) * float(args.rollback_lr_decay))
                    rollback_count += 1
                    bad_eval_count = 0
                    print(
                        f"[Rollback] restore best fixed_sr={best_eval_sr:.4f}, "
                        f"new_lr={opt.param_groups[0]['lr']:.2e}, rollback_count={rollback_count}"
                    )
                    if writer is not None:
                        writer.add_scalar("train/rollback_count", float(rollback_count), update_idx)

        if sr > best_sr:
            best_sr = sr
            best_ckpt = {
                "model_type": "multimodal_gaussian_v1",
                "model_state": net.state_dict(),
                "optimizer_state": opt.state_dict(),
                "hidden_dim": args.hidden_dim,
                "max_curvature": args.max_curvature,
                "curvature_samples": args.curvature_samples,
                "allow_reverse": args.allow_reverse,
                "action_space": actions,
                "primitive_lengths": primitive_lengths,
                "speed_max": float(speed_max),
                "lidar_num": args.lidar_num,
                "lidar_range": args.lidar_range,
                "lidar_step": args.lidar_step,
                "global_step": int(global_step),
                "episode": int(episode),
                "env_episode_count": int(env.episode_count),
                "succ_window": succ_window,
                "rs_step_window": rs_step_window,
                "timeout_window": timeout_window,
                "arrived_window": arrived_window,
                "collided_window": collided_window,
                "outbound_window": outbound_window,
                "outtime_window": outtime_window,
                "update_idx": int(update_idx),
                "best_sr": float(best_sr),
                "best_eval_sr": float(best_eval_sr),
                "bad_eval_count": int(bad_eval_count),
                "rollback_count": int(rollback_count),
                "obs_norm_state": obs_norm.state_dict(),
                "best_model_state": best_model_state,
                "best_optimizer_state": best_optimizer_state,
                "best_obs_norm_state": best_obs_norm_state,
                "eval_cases": [
                    {"start": list(c["start"]), "goal": list(c["goal"]), "bucket_idx": int(c.get("bucket_idx", -1))}
                    for c in eval_cases
                ],
                "args": vars(args),
            }
            # Keep moving-window best as diagnostic; rollback control uses fixed-set best above.
            torch.save(best_ckpt, best_ckpt_path + ".train_window")
            print(f"[BestTrain] new best success_rate100_update={best_sr:.4f}, saved: {best_ckpt_path}.train_window")
            if writer is not None:
                writer.add_scalar("train/best_success_rate100_update", best_sr, update_idx)

        if update_idx % max(1, args.save_every_updates) == 0:
            save_checkpoint(update_idx)
            print(f"saved checkpoint: {args.save_path} (update={update_idx}/{total_updates})")

    save_checkpoint(total_updates)
    final_sr = float(np.mean(succ_window)) if succ_window else 0.0
    print(
        f"[Done] training finished in {time.time()-train_start_time:.1f}s, "
        f"episodes={episode}, steps={global_step}, final_sr100={final_sr:.3f}"
    )
    print(f"[Done] checkpoint saved to: {args.save_path}")

    env.close()
    eval_env.close()
    if writer is not None:
        writer.flush()
        writer.close()


def parse_args():
    p = argparse.ArgumentParser(description="Train HOPE-style PPO prior with multi-modal observation")
    p.add_argument("--map", type=str, default="./SIM.png")
    p.add_argument("--map-width", type=float, default=100.0)
    p.add_argument("--map-height", type=float, default=100.0)
    p.add_argument("--vehicle-length", type=float, default=12.3)
    p.add_argument("--vehicle-width", type=float, default=7.0)
    p.add_argument("--enable-dual-inflation", action="store_true", default=True)
    p.add_argument("--goal-from-list", action="store_true", default=True)

    p.add_argument("--max-curvature", type=float, default=0.05)
    p.add_argument("--step-len", type=float, default=2.0)
    p.add_argument("--curvature-samples", type=int, default=11)
    p.add_argument(
        "--primitive-lengths",
        type=str,
        default="1,2",
        help="comma-separated segment multipliers for macro-action primitives, e.g. '1,2' or '1,2,3'",
    )
    p.add_argument("--allow-reverse", action="store_true", default=True)
    p.add_argument("--mask-horizon", type=int, default=8)
    p.add_argument("--sim-substeps", type=int, default=6)
    p.add_argument("--max-steps", type=int, default=220)

    p.add_argument("--lidar-num", type=int, default=120)
    p.add_argument("--lidar-range", type=float, default=20.0)
    p.add_argument("--lidar-step", type=float, default=0.5)

    p.add_argument("--use-rs-assist", action="store_true", default=True)
    p.add_argument("--rs-trigger-dist", type=float, default=32.0)
    p.add_argument("--rs-every-steps", type=int, default=6)

    p.add_argument("--no-curriculum", action="store_true")
    p.add_argument("--curriculum-episodes", type=int, default=4000)
    p.add_argument(
        "--curriculum-mode",
        type=str,
        default="performance",
        choices=["linear", "performance"],
        help="linear: episode-based progression; performance: gate by success rate before unlocking harder bins",
    )
    p.add_argument(
        "--curriculum-gate-thresholds",
        type=str,
        default="0.75,0.70,0.60,0.55",
        help="comma-separated success-rate gates for easy,normal,hard,extreme in performance curriculum",
    )
    p.add_argument(
        "--curriculum-target-sr",
        type=str,
        default="0.95,0.90,0.80,0.70",
        help="comma-separated target success rates for easy,normal,hard,extreme curriculum sampling",
    )
    p.add_argument("--curriculum-gate-min-episodes", type=int, default=120, help="minimum recent episodes for gate decision")
    p.add_argument("--train-cases-file", type=str, default="", help="optional JSON case pool for training sampling")
    p.add_argument(
        "--train-bin-sampling-probs",
        type=str,
        default="1,1,1,1",
        help="sampling prior for easy,normal,hard,extreme when drawing from train case pool",
    )
    p.add_argument("--train-case-min-solvers", type=int, default=2, help="keep cases with at least this many planner successes if available")
    p.add_argument(
        "--train-cases-require-solvability",
        action="store_true",
        help="drop training cases without solver metadata when --train-case-min-solvers > 0",
    )

    p.add_argument("--viz-train", action="store_true", help="show live RL exploration trajectory")
    p.add_argument("--viz-every-steps", type=int, default=2, help="live plot refresh interval in env steps")
    p.add_argument("--viz-max-points", type=int, default=350, help="max trajectory points rendered each refresh")

    p.add_argument("--total-steps", type=int, default=200000)
    p.add_argument("--rollout-steps", type=int, default=8192)
    p.add_argument("--update-epochs", type=int, default=4)
    p.add_argument("--minibatch-size", type=int, default=1024)
    p.add_argument("--gamma", type=float, default=0.98)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--clip-eps", type=float, default=0.2)
    p.add_argument("--value-coef", type=float, default=0.5)
    p.add_argument("--entropy-coef", type=float, default=0.005)
    p.add_argument("--max-grad-norm", type=float, default=0.5)
    p.add_argument("--hidden-dim", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-5)

    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--save-path", type=str, default="./hope_policy_ppo.pt")
    p.add_argument("--best-save-path", type=str, default="./hope_policy_ppo_best.pt", help="best checkpoint path; default: <save-path>_best.pt")
    p.add_argument("--resume-path", type=str, default=None, help="checkpoint path to continue training")
    p.add_argument("--save-every-updates", type=int, default=10)
    p.add_argument("--log-every-episodes", type=int, default=10)

    p.add_argument("--no-tb", action="store_true", help="disable TensorBoard logging")
    p.add_argument("--tb-logdir", type=str, default="./runs", help="TensorBoard log root directory")
    p.add_argument("--tb-run-name", type=str, default="", help="TensorBoard run name")
    p.add_argument("--no-state-norm", action="store_true", help="disable running state normalization for lidar/target")
    p.add_argument("--actor-rs-weight", type=float, default=0.2, help="actor loss weight for RS-assisted samples")
    p.add_argument("--use-bc", action="store_true", help="enable PPO+BC joint optimization")
    p.add_argument("--bc-source", type=str, default="all", choices=["all", "rs", "policy"], help="which successful transitions enter BC replay")
    p.add_argument("--bc-buffer-size", type=int, default=200000, help="capacity of BC replay buffer")
    p.add_argument("--bc-batch-size", type=int, default=512, help="batch size of BC updates")
    p.add_argument("--bc-updates-per-minibatch", type=int, default=1, help="number of BC updates per PPO minibatch")
    p.add_argument("--bc-min-samples", type=int, default=2048, help="minimum BC samples before enabling BC loss")
    p.add_argument("--bc-start-after-updates", type=int, default=1, help="start BC after this PPO update index")
    p.add_argument("--bc-coef", type=float, default=0.08, help="initial BC loss weight")
    p.add_argument("--bc-coef-final", type=float, default=0.005, help="final BC loss weight after decay")
    p.add_argument("--bc-coef-decay-updates", type=int, default=60, help="linear decay horizon for BC coefficient")
    p.add_argument("--bc-rs-weight", type=float, default=1.0, help="extra weight for RS samples inside BC when bc-source=all")
    p.add_argument("--eval-every-updates", type=int, default=5, help="run fixed-set validation every N updates")
    p.add_argument("--eval-cases", type=int, default=32, help="number of fixed validation start-goal pairs")
    p.add_argument("--eval-cases-file", type=str, default="", help="load fixed eval cases from json file")
    p.add_argument("--eval-case-min-solvers", type=int, default=0, help="optional solver-count filter when loading eval cases file")
    p.add_argument(
        "--eval-cases-require-solvability",
        action="store_true",
        help="drop eval cases without solver metadata when --eval-case-min-solvers > 0",
    )
    p.add_argument("--eval-no-rs", action="store_true", help="disable RS in fixed eval (default: evaluate full RL+RS)")
    p.add_argument("--eval-seed", type=int, default=123, help="seed for fixed validation set construction")
    p.add_argument("--eval-max-steps", type=int, default=220, help="max steps per fixed-set eval episode")
    p.add_argument("--rollback-patience", type=int, default=3, help="rollback after this many non-improving evals")
    p.add_argument("--rollback-lr-decay", type=float, default=0.7, help="lr multiplier applied after rollback")
    p.add_argument("--min-lr", type=float, default=1e-6, help="floor of learning rate after repeated rollbacks")
    p.add_argument("--late-phase-start", type=float, default=0.70, help="fraction of training after which conservative update schedule starts")
    p.add_argument("--late-phase-lr-scale", type=float, default=0.5, help="lr scale in late-phase conservative schedule")
    p.add_argument("--late-phase-update-epochs", type=int, default=2, help="update epochs per PPO update in late phase")
    # Reward defaults are aligned to original HOPE:
    # CONTINUE uses weighted reward_info; ARRIVED/COLLIDED/OUTTIME use fixed terminal values, then * reward_ratio.
    p.add_argument("--reward-ratio", type=float, default=0.1, help="global reward scale factor")
    p.add_argument("--reward-w-time-cost", type=float, default=1.0, help="weight for time_cost")
    p.add_argument("--reward-w-rs-dist", type=float, default=0.0, help="weight for rs_dist_reward")
    p.add_argument("--reward-w-dist", type=float, default=5.0, help="weight for dist_reward")
    p.add_argument("--reward-w-angle", type=float, default=0.0, help="weight for angle_reward")
    p.add_argument("--reward-w-box-union", type=float, default=10.0, help="weight for box_union_reward")
    p.add_argument("--reward-arrived", type=float, default=50.0, help="terminal reward before reward_ratio for ARRIVED")
    p.add_argument("--reward-collided", type=float, default=-50.0, help="terminal reward before reward_ratio for COLLIDED")
    p.add_argument("--reward-outbound", type=float, default=-50.0, help="terminal reward before reward_ratio for OUTBOUND")
    p.add_argument("--reward-outtime", type=float, default=-1.0, help="terminal reward before reward_ratio for OUTTIME")
    p.add_argument("--outtime-grace-steps", type=int, default=20, help="extra near-goal RS rescue steps before hard timeout")
    p.add_argument("--outtime-force-rs-dist", type=float, default=16.0, help="enable timeout grace only within this goal distance")
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
