import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

Pose = Tuple[float, float, float]
Action = Tuple[float, float]


def normalize_angle(th: float) -> float:
    return (th + math.pi) % (2.0 * math.pi) - math.pi


def build_action_space(
    max_curvature: float,
    curvature_samples: int,
    allow_reverse: bool,
    primitive_lengths: Optional[Sequence[float]] = None,
) -> List[Action]:
    n = max(3, int(curvature_samples))
    if n % 2 == 0:
        n += 1
    ks = np.linspace(-float(max_curvature), float(max_curvature), n)
    lengths: List[float] = []
    if primitive_lengths is None:
        lengths = [1.0]
    else:
        for v in primitive_lengths:
            lv = float(v)
            if lv > 0.0:
                lengths.append(lv)
    if len(lengths) == 0:
        lengths = [1.0]
    lengths = sorted(set(lengths))

    actions: List[Action] = []
    for L in lengths:
        actions.extend((float(k), float(L)) for k in ks)
    if allow_reverse:
        for L in lengths:
            actions.extend((float(k), -float(L)) for k in ks)
    return actions


def build_target_repr(state: Pose, goal: Pose) -> np.ndarray:
    sx, sy, syaw = float(state[0]), float(state[1]), float(state[2])
    gx, gy, gyaw = float(goal[0]), float(goal[1]), float(goal[2])
    dx = gx - sx
    dy = gy - sy
    rel_dist = math.hypot(dx, dy)
    rel_angle = normalize_angle(math.atan2(dy, dx) - syaw)
    rel_goal_yaw = normalize_angle(gyaw - syaw)
    return np.array(
        [
            rel_dist,
            math.cos(rel_angle),
            math.sin(rel_angle),
            math.cos(rel_goal_yaw),
            math.sin(rel_goal_yaw),
        ],
        dtype=np.float32,
    )


def simulate_lidar(
    map_obj,
    state: Pose,
    lidar_num: int = 120,
    lidar_range: float = 20.0,
    lidar_step: float = 0.5,
) -> np.ndarray:
    """Simple ray-marching lidar in world frame, aligned to vehicle heading."""
    try:
        from shapely.geometry import Point
    except Exception:
        return np.ones((int(lidar_num),), dtype=np.float32) * float(lidar_range)

    x, y, yaw = float(state[0]), float(state[1]), float(state[2])
    n = max(8, int(lidar_num))
    max_r = float(lidar_range)
    step = max(0.05, float(lidar_step))

    W = float(getattr(map_obj, "transform_width", 100.0))
    H = float(getattr(map_obj, "transform_height", 100.0))
    obst = getattr(map_obj, "obstacle_polygons", None)
    if obst is None:
        return np.ones((n,), dtype=np.float32) * max_r

    out = np.ones((n,), dtype=np.float32) * max_r
    for i in range(n):
        ang = yaw + (2.0 * math.pi * i / n)
        r = step
        hit = max_r
        while r <= max_r:
            px = x + r * math.cos(ang)
            py = y + r * math.sin(ang)
            if px < 0.0 or py < 0.0 or px > W or py > H:
                hit = min(hit, r)
                break
            p = Point(px, py)
            if obst.contains(p) or obst.touches(p):
                hit = r
                break
            r += step
        out[i] = float(min(hit, max_r))
    return out


def build_policy_obs(
    map_obj,
    state: Pose,
    goal: Pose,
    action_mask: np.ndarray,
    lidar_num: int,
    lidar_range: float,
    lidar_step: float,
) -> Dict[str, np.ndarray]:
    return {
        "target": build_target_repr(state, goal),
        "lidar": simulate_lidar(map_obj, state, lidar_num=lidar_num, lidar_range=lidar_range, lidar_step=lidar_step),
        "action_mask": np.asarray(action_mask, dtype=np.float32).reshape(-1),
    }


class MultiModalGaussianActorCritic(nn.Module):
    """Closer to original HOPE style: multi-modal encoder + Gaussian actor + value head."""

    def __init__(
        self,
        lidar_dim: int,
        target_dim: int,
        action_mask_dim: int,
        hidden_dim: int = 256,
        kappa_max: float = 0.05,
        speed_max: float = 1.0,
    ) -> None:
        super().__init__()
        self.kappa_max = float(kappa_max)
        self.speed_max = max(1.0, float(speed_max))

        self.lidar_encoder = nn.Sequential(
            nn.Linear(int(lidar_dim), 128),
            nn.Tanh(),
            nn.Linear(128, 128),
            nn.Tanh(),
        )
        self.target_encoder = nn.Sequential(
            nn.Linear(int(target_dim), 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
        )
        self.mask_encoder = nn.Sequential(
            nn.Linear(int(action_mask_dim), 128),
            nn.Tanh(),
            nn.Linear(128, 128),
            nn.Tanh(),
        )

        fusion_in = 128 + 64 + 128
        self.fusion = nn.Sequential(
            nn.Linear(fusion_in, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
        )

        self.actor_head = nn.Linear(hidden_dim, 2)
        self.value_head = nn.Linear(hidden_dim, 1)
        # Global std parameter (close to original PPO impl idea).
        self.log_std = nn.Parameter(
            torch.tensor([math.log(0.015), math.log(0.35 * self.speed_max)], dtype=torch.float32)
        )

    def _encode(self, obs: Dict[str, torch.Tensor]) -> torch.Tensor:
        lidar = self.lidar_encoder(obs["lidar"])
        target = self.target_encoder(obs["target"])
        mask = self.mask_encoder(obs["action_mask"])
        return self.fusion(torch.cat([lidar, target, mask], dim=-1))

    def forward(self, obs: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self._encode(obs)
        raw_mean = torch.tanh(self.actor_head(h))
        action_scale = torch.tensor([self.kappa_max, self.speed_max], dtype=torch.float32, device=raw_mean.device).view(1, 2)
        mean = raw_mean * action_scale
        std = torch.exp(self.log_std).view(1, 2).expand_as(mean)
        std = torch.clamp(std, min=1e-3)
        value = self.value_head(h).squeeze(-1)
        return mean, std, value


def obs_to_torch(obs: Dict[str, np.ndarray], device: torch.device) -> Dict[str, torch.Tensor]:
    out: Dict[str, torch.Tensor] = {}
    for k in ["lidar", "target", "action_mask"]:
        arr = np.asarray(obs[k], dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[None, :]
        out[k] = torch.from_numpy(arr).to(device)
    return out


def gaussian_log_prob_np(mean: np.ndarray, std: np.ndarray, action: np.ndarray) -> float:
    m = np.asarray(mean, dtype=np.float64).reshape(-1)
    s = np.clip(np.asarray(std, dtype=np.float64).reshape(-1), 1e-6, None)
    a = np.asarray(action, dtype=np.float64).reshape(-1)
    z = (a - m) / s
    logp = -0.5 * np.sum(z * z) - np.sum(np.log(np.sqrt(2.0 * math.pi) * s))
    return float(logp)


def sample_masked_action_from_gaussian(
    mean: np.ndarray,
    std: np.ndarray,
    actions: Sequence[Action],
    action_mask: np.ndarray,
) -> Tuple[int, np.ndarray, np.ndarray]:
    arr = np.asarray(actions, dtype=np.float64)
    m = np.asarray(mean, dtype=np.float64).reshape(1, 2)
    s = np.clip(np.asarray(std, dtype=np.float64).reshape(1, 2), 1e-6, None)

    z = (arr - m) / s
    logp = -0.5 * np.sum(z * z, axis=1) - np.sum(np.log(np.sqrt(2.0 * math.pi) * s))
    logp = np.clip(logp, -60.0, 60.0)

    mask = np.clip(np.asarray(action_mask, dtype=np.float64).reshape(-1), 0.0, 1.0)
    p = np.exp(logp - np.max(logp)) * mask
    ps = float(np.sum(p))
    if ps <= 1e-12:
        p = np.clip(mask, 1e-6, None)
        ps = float(np.sum(p))
    p = p / ps

    idx = int(np.random.choice(np.arange(len(arr)), p=p))
    return idx, arr[idx].astype(np.float32), p.astype(np.float32)


def discrete_probs_to_gaussian_params(probs: np.ndarray, actions: Sequence[Action]) -> Tuple[np.ndarray, np.ndarray]:
    # Kept for backward compatibility with older checkpoints/adapters.
    p = np.asarray(probs, dtype=np.float64).reshape(-1)
    p = np.clip(p, 1e-12, None)
    p /= np.sum(p)
    arr = np.asarray(actions, dtype=np.float64)

    mean = np.sum(arr * p.reshape(-1, 1), axis=0)
    diff = arr - mean.reshape(1, 2)
    var = np.sum((diff * diff) * p.reshape(-1, 1), axis=0)
    std = np.sqrt(np.clip(var, 1e-4, None))
    mean[1] = 1.0 if mean[1] >= 0.0 else -1.0
    return mean.astype(np.float64), std.astype(np.float64)


class DiscreteActorCritic(nn.Module):
    # Backward compatibility for old checkpoints.
    def __init__(self, input_dim: int, action_dim: int, hidden_dim: int = 256) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
        )
        self.pi = nn.Linear(hidden_dim, action_dim)
        self.v = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.body(x)
        logits = self.pi(h)
        value = self.v(h).squeeze(-1)
        return logits, value


def obs_to_feature(obs: Dict) -> np.ndarray:
    # Backward compatibility for old discrete model path.
    s = obs["state"]
    g = obs["goal"]
    mask = np.asarray(obs["action_mask"], dtype=np.float32).reshape(-1)
    dx = float(g[0] - s[0])
    dy = float(g[1] - s[1])
    dist = math.hypot(dx, dy)
    heading_to_goal = math.atan2(dy, dx)
    heading_err = normalize_angle(heading_to_goal - float(s[2]))
    goal_yaw_err = normalize_angle(float(g[2]) - float(s[2]))
    base = np.array(
        [
            dx,
            dy,
            dist,
            math.sin(float(s[2])),
            math.cos(float(s[2])),
            math.sin(float(g[2])),
            math.cos(float(g[2])),
            heading_err,
            goal_yaw_err,
        ],
        dtype=np.float32,
    )
    return np.concatenate([base, mask], axis=0)
