from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from hope_policy import (
    DiscreteActorCritic,
    MultiModalGaussianActorCritic,
    build_policy_obs,
    build_target_repr,
    discrete_probs_to_gaussian_params,
    obs_to_feature,
    obs_to_torch,
)


class TorchPolicyFn:
    def __init__(self, ckpt_path: str, map_obj=None, device: str = "cpu") -> None:
        self.device = torch.device(device)
        self.map_obj = map_obj
        ckpt = torch.load(ckpt_path, map_location=self.device)

        self.model_type = ckpt.get("model_type", "discrete_v0")
        self.actions = [tuple(map(float, a)) for a in ckpt["action_space"]]

        if self.model_type == "multimodal_gaussian_v1":
            self.lidar_num = int(ckpt.get("lidar_num", 120))
            self.lidar_range = float(ckpt.get("lidar_range", 20.0))
            self.lidar_step = float(ckpt.get("lidar_step", 0.5))
            hidden_dim = int(ckpt.get("hidden_dim", 256))
            kappa_max = float(ckpt.get("max_curvature", 0.05))
            self.net = MultiModalGaussianActorCritic(
                lidar_dim=self.lidar_num,
                target_dim=5,
                action_mask_dim=len(self.actions),
                hidden_dim=hidden_dim,
                kappa_max=kappa_max,
            ).to(self.device)
            self.net.load_state_dict(ckpt["model_state"])
            self.net.eval()
        else:
            # old discrete model fallback
            input_dim = int(ckpt["input_dim"])
            hidden_dim = int(ckpt["hidden_dim"])
            action_dim = len(self.actions)
            self.net = DiscreteActorCritic(input_dim=input_dim, action_dim=action_dim, hidden_dim=hidden_dim).to(self.device)
            self.net.load_state_dict(ckpt["model_state"])
            self.net.eval()

    @torch.no_grad()
    def __call__(self, obs: Dict) -> Tuple[Sequence[float], Sequence[float]]:
        if self.model_type == "multimodal_gaussian_v1":
            mask = np.asarray(obs["action_mask"], dtype=np.float32).reshape(-1)
            state = obs["state"]
            goal = obs["goal"]

            if self.map_obj is not None:
                m_obs = build_policy_obs(
                    map_obj=self.map_obj,
                    state=state,
                    goal=goal,
                    action_mask=mask,
                    lidar_num=self.lidar_num,
                    lidar_range=self.lidar_range,
                    lidar_step=self.lidar_step,
                )
            else:
                m_obs = {
                    "target": build_target_repr(state, goal),
                    "lidar": np.ones((self.lidar_num,), dtype=np.float32) * self.lidar_range,
                    "action_mask": mask,
                }

            t_obs = obs_to_torch(m_obs, self.device)
            mean_t, std_t, _ = self.net(t_obs)
            mean = mean_t.squeeze(0).cpu().numpy().astype(np.float64)
            std = std_t.squeeze(0).cpu().numpy().astype(np.float64)
            return mean, std

        # old discrete model fallback
        feat = obs_to_feature(obs).astype(np.float32)
        ft = torch.from_numpy(feat).unsqueeze(0).to(self.device)
        logits, _ = self.net(ft)
        probs = F.softmax(logits, dim=-1).squeeze(0).cpu().numpy()

        mask = np.asarray(obs["action_mask"], dtype=np.float64).reshape(-1)
        probs = probs * np.clip(mask, 0.0, 1.0)
        if float(np.sum(probs)) <= 1e-12:
            probs = np.clip(mask, 1e-6, None)
        probs = probs / float(np.sum(probs))

        mean, std = discrete_probs_to_gaussian_params(probs, self.actions)
        return mean, std


def load_policy_fn(ckpt_path: str, map_obj=None, device: str = "cpu") -> TorchPolicyFn:
    return TorchPolicyFn(ckpt_path=ckpt_path, map_obj=map_obj, device=device)
