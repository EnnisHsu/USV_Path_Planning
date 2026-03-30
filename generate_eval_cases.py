import argparse
import json
import math
import os
import random
from datetime import datetime
from typing import Dict, List, Tuple

import numpy as np

from map import MapBase, PoseSampler

Pose = Tuple[float, float, float]


def normalize_angle(th: float) -> float:
    return (th + math.pi) % (2.0 * math.pi) - math.pi


def classify_case(distance: float, yaw_deg: float) -> str:
    if distance <= 20.0 and yaw_deg <= 40.0:
        return "easy"
    if distance <= 40.0 and yaw_deg <= 90.0:
        return "medium"
    if distance <= 60.0 and yaw_deg <= 140.0:
        return "hard"
    return "extreme"


def generate_cases(
    sampler: PoseSampler,
    targets: Dict[str, int],
    max_trials: int,
    seed: int,
) -> List[dict]:
    random.seed(seed)
    np.random.seed(seed)

    bins: Dict[str, List[dict]] = {k: [] for k in targets.keys()}
    trials = 0
    while trials < max_trials:
        trials += 1
        start, goal = sampler.sample_start_and_goal()
        d = float(np.hypot(goal[0] - start[0], goal[1] - start[1]))
        yaw_deg = float(np.degrees(abs(normalize_angle(goal[2] - start[2]))))
        bucket = classify_case(d, yaw_deg)
        if bucket not in bins:
            continue
        if len(bins[bucket]) >= targets[bucket]:
            if all(len(bins[k]) >= targets[k] for k in targets.keys()):
                break
            continue
        bins[bucket].append(
            {
                "bucket": bucket,
                "start": [float(start[0]), float(start[1]), float(start[2])],
                "goal": [float(goal[0]), float(goal[1]), float(goal[2])],
                "distance": d,
                "yaw_deg": yaw_deg,
            }
        )
        if all(len(bins[k]) >= targets[k] for k in targets.keys()):
            break

    merged: List[dict] = []
    for k in ["easy", "medium", "hard", "extreme"]:
        if k not in bins:
            continue
        merged.extend(bins[k][: targets[k]])
    for i, c in enumerate(merged):
        c["case_id"] = i
    return merged


def main() -> None:
    p = argparse.ArgumentParser(description="Generate stratified fixed-eval cases for HOPE PPO")
    p.add_argument("--map", type=str, default="./SIM.png")
    p.add_argument("--map-width", type=float, default=100.0)
    p.add_argument("--map-height", type=float, default=100.0)
    p.add_argument("--vehicle-length", type=float, default=12.3)
    p.add_argument("--vehicle-width", type=float, default=7.0)
    p.add_argument("--enable-dual-inflation", action="store_true", default=True)
    p.add_argument("--goal-from-list", action="store_true", default=True)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--max-trials", type=int, default=20000)
    p.add_argument("--easy", type=int, default=16)
    p.add_argument("--medium", type=int, default=20)
    p.add_argument("--hard", type=int, default=20)
    p.add_argument("--extreme", type=int, default=8)
    p.add_argument("--out", type=str, default="./eval_cases_stratified.json")
    args = p.parse_args()

    mp = MapBase(
        args.map,
        transform_width=args.map_width,
        transform_height=args.map_height,
        vehicle_length=args.vehicle_length,
        vehicle_width=args.vehicle_width,
        enable_dual_inflation=args.enable_dual_inflation,
    )
    sampler = PoseSampler(mp, goal_from_list=bool(args.goal_from_list))

    targets = {
        "easy": int(args.easy),
        "medium": int(args.medium),
        "hard": int(args.hard),
        "extreme": int(args.extreme),
    }
    cases = generate_cases(sampler, targets=targets, max_trials=int(args.max_trials), seed=int(args.seed))

    bucket_counts: Dict[str, int] = {k: 0 for k in targets.keys()}
    for c in cases:
        bucket_counts[c["bucket"]] += 1

    payload = {
        "version": 1,
        "created_at": datetime.utcnow().isoformat() + "Z",
        "map": args.map,
        "seed": int(args.seed),
        "targets": targets,
        "counts": bucket_counts,
        "cases": cases,
    }

    out_dir = os.path.dirname(os.path.abspath(args.out))
    if out_dir and not os.path.exists(out_dir):
        os.makedirs(out_dir, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print(f"saved {len(cases)} cases to {args.out}")
    print("counts:", bucket_counts)
    for k in targets.keys():
        if bucket_counts[k] < targets[k]:
            print(f"[WARN] bucket '{k}' insufficient: target={targets[k]}, got={bucket_counts[k]}")


if __name__ == "__main__":
    main()
