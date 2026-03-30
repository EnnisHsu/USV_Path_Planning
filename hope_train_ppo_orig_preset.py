import argparse
import copy
import sys
from typing import Any

import hope_train_ppo as base


def _base_default_args() -> Any:
    old_argv = copy.deepcopy(sys.argv)
    try:
        sys.argv = [old_argv[0]]
        return base.parse_args()
    finally:
        sys.argv = old_argv


def parse_args() -> Any:
    p = argparse.ArgumentParser(
        description="Original-style HOPE training preset (compatible with hope_original_style planner)"
    )
    p.add_argument("--map", type=str, default="./SIM.png")
    p.add_argument("--save-path", type=str, default="./hope_policy_ppo_orig_preset.pt")
    p.add_argument("--best-save-path", type=str, default="./hope_policy_ppo_orig_preset_best.pt")
    p.add_argument("--resume-path", type=str, default=None)
    p.add_argument("--total-steps", type=int, default=300000)
    p.add_argument("--rollout-steps", type=int, default=8192)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--no-tb", action="store_true")
    p.add_argument("--tb-run-name", type=str, default="hope_orig_preset")
    p.add_argument("--train-cases-file", type=str, default="")
    p.add_argument("--eval-cases-file", type=str, default="")
    p.add_argument("--eval-cases", type=int, default=32)
    p.add_argument("--eval-every-updates", type=int, default=5)
    return p.parse_args()


def build_preset_args(cli_args: Any) -> Any:
    args = _base_default_args()

    # Basic IO / runtime.
    args.map = cli_args.map
    args.save_path = cli_args.save_path
    args.best_save_path = cli_args.best_save_path
    args.resume_path = cli_args.resume_path
    args.total_steps = cli_args.total_steps
    args.rollout_steps = cli_args.rollout_steps
    args.seed = cli_args.seed
    args.cpu = bool(cli_args.cpu)
    args.no_tb = bool(cli_args.no_tb)
    args.tb_run_name = cli_args.tb_run_name

    # Optional fixed case files.
    if cli_args.train_cases_file:
        args.train_cases_file = cli_args.train_cases_file
    if cli_args.eval_cases_file:
        args.eval_cases_file = cli_args.eval_cases_file
    args.eval_cases = int(cli_args.eval_cases)
    args.eval_every_updates = int(cli_args.eval_every_updates)

    # Original-style aligned action space and dynamics (matches hope_original_style.py defaults).
    args.max_curvature = 0.05
    args.step_len = 2.0
    args.curvature_samples = 21
    args.primitive_lengths = "1"
    args.allow_reverse = True
    args.mask_horizon = 8
    args.sim_substeps = 6
    args.max_steps = 220

    # PPO closer to original HOPE settings.
    args.hidden_dim = 256
    args.lr = 5e-6
    args.update_epochs = 10
    args.minibatch_size = 1024
    args.gamma = 0.98
    args.gae_lambda = 0.95
    args.clip_eps = 0.2
    args.value_coef = 0.5
    args.entropy_coef = 0.01
    args.max_grad_norm = 0.5

    # Keep training pure PPO by default; avoid BC coupling.
    args.use_bc = False
    args.bc_source = "all"
    args.bc_coef = 0.0
    args.bc_coef_final = 0.0

    # Keep RS assist in env interaction (same HOPE spirit), but reduce overfitting to RS steps.
    args.use_rs_assist = True
    args.actor_rs_weight = 0.2
    args.rs_trigger_dist = 14.0
    args.rs_every_steps = 6

    # Reward defaults aligned with HOPE paper/code baseline.
    args.reward_ratio = 0.1
    args.reward_w_time_cost = 1.0
    args.reward_w_rs_dist = 0.0
    args.reward_w_dist = 5.0
    args.reward_w_angle = 0.0
    args.reward_w_box_union = 10.0
    args.reward_arrived = 50.0
    args.reward_collided = -50.0
    args.reward_outbound = -50.0
    args.reward_outtime = -1.0

    # Keep state normalization and curriculum.
    args.no_state_norm = False
    args.no_curriculum = False
    args.curriculum_mode = "performance"
    args.curriculum_gate_thresholds = "0.75,0.70,0.60,0.55"
    args.curriculum_target_sr = "0.95,0.90,0.80,0.70"
    args.curriculum_gate_min_episodes = 120

    return args


def main() -> None:
    cli_args = parse_args()
    args = build_preset_args(cli_args)
    print(
        "[Preset] action_dim=42, primitive_lengths=1, "
        f"lr={args.lr}, update_epochs={args.update_epochs}, entropy_coef={args.entropy_coef}"
    )
    base.train(args)


if __name__ == "__main__":
    main()
