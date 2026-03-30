import argparse
import csv
import json
import math
import os
import random
import time
from datetime import datetime
from statistics import mean
from typing import Callable, Dict, List, Optional, Tuple

from shapely.geometry import Polygon

from astar import AStarPlanner
from kpiece import KPIECEPlanner
from KinodynamicRRT import KinodynamicRRTPlanner
from map import MapBase, PoseSampler
from rs_astar import RSAStarPlanner
from rs_astar_staged import RSAStar3StagePlanner


Pose = Tuple[float, float, float]


def _normalize_angle(th: float) -> float:
    return (th + math.pi) % (2.0 * math.pi) - math.pi


def _segment_length(p0: Pose, p1: Pose) -> float:
    return math.hypot(p1[0] - p0[0], p1[1] - p0[1])


def _path_length(path: List[Pose]) -> float:
    if path is None or len(path) < 2:
        return 0.0
    return sum(_segment_length(path[i], path[i + 1]) for i in range(len(path) - 1))


def _infer_motion_dirs(path: List[Pose]) -> List[int]:
    dirs: List[int] = []
    if path is None or len(path) < 2:
        return dirs
    for i in range(len(path) - 1):
        x0, y0, yaw0 = path[i]
        x1, y1, _ = path[i + 1]
        dx = x1 - x0
        dy = y1 - y0
        ds = math.hypot(dx, dy)
        if ds < 1e-6:
            continue
        forward = dx * math.cos(yaw0) + dy * math.sin(yaw0)
        dirs.append(1 if forward >= 0.0 else -1)
    return dirs


def _gear_switches(path: List[Pose]) -> int:
    dirs = _infer_motion_dirs(path)
    if len(dirs) <= 1:
        return 0
    switches = 0
    for i in range(1, len(dirs)):
        if dirs[i] != dirs[i - 1]:
            switches += 1
    return switches


def _yaw_change_rate(path: List[Pose]) -> float:
    if path is None or len(path) < 2:
        return float("nan")
    total_abs_dyaw = 0.0
    total_len = 0.0
    for i in range(len(path) - 1):
        p0 = path[i]
        p1 = path[i + 1]
        dyaw = abs(_normalize_angle(p1[2] - p0[2]))
        seg_len = _segment_length(p0, p1)
        total_abs_dyaw += dyaw
        total_len += seg_len
    if total_len < 1e-6:
        return float("nan")
    return total_abs_dyaw / total_len


def _min_safety_distance(mp: MapBase, path: List[Pose], dense_step: float = 0.5) -> float:
    if path is None or len(path) == 0:
        return float("nan")

    min_d = float("inf")
    for i in range(len(path) - 1):
        x0, y0, yaw0 = path[i]
        x1, y1, yaw1 = path[i + 1]
        seg_len = math.hypot(x1 - x0, y1 - y0)
        n = max(2, int(math.ceil(seg_len / max(0.1, dense_step))))

        for k in range(n + 1):
            a = k / n
            x = x0 * (1.0 - a) + x1 * a
            y = y0 * (1.0 - a) + y1 * a
            yaw = _normalize_angle(yaw0 + _normalize_angle(yaw1 - yaw0) * a)
            try:
                ring = mp.vehicle.create_vehicle_box(x, y, yaw)
                if mp.check_collision(ring):
                    return 0.0
                d = Polygon(ring).distance(mp.obstacle_polygons)
                if d < min_d:
                    min_d = d
            except Exception:
                return 0.0

    if min_d == float("inf"):
        return float("nan")
    return float(min_d)


def _success_and_terminal_error(path: Optional[List[Pose]], goal: Pose, goal_xy_tol: float, goal_yaw_tol: float) -> Tuple[bool, float, float]:
    if not path:
        return False, float("nan"), float("nan")
    end = path[-1]
    pos_err = math.hypot(end[0] - goal[0], end[1] - goal[1])
    yaw_err = abs(_normalize_angle(end[2] - goal[2]))
    ok = (pos_err <= goal_xy_tol) and (yaw_err <= goal_yaw_tol)
    return ok, float(pos_err), float(yaw_err)


def _run_one(
    planner_name: str,
    planner_call: Callable[[Pose, Pose], Optional[List[Pose]]],
    start: Pose,
    goal: Pose,
    mp: MapBase,
    img_path: str,
    goal_xy_tol: float,
    goal_yaw_tol: float,
) -> Dict[str, object]:
    t0 = time.time()
    err_text = ""
    path: Optional[List[Pose]] = None
    try:
        path = planner_call(start, goal)
    except Exception as e:
        err_text = f"{type(e).__name__}: {e}"
    dt = time.time() - t0

    success, pos_err, yaw_err = _success_and_terminal_error(path, goal, goal_xy_tol, goal_yaw_tol)

    row: Dict[str, object] = {
        "method": planner_name,
        "success": int(success),
        "terminal_pos_err": pos_err,
        "terminal_yaw_err": yaw_err,
        "min_safety_dist": float("nan"),
        "path_length": float("nan"),
        "compute_time_sec": float(dt),
        "yaw_change_rate": float("nan"),
        "gear_switches": float("nan"),
        "error": err_text,
        "fig_path": "",
    }

    if path is not None and len(path) >= 2:
        row["min_safety_dist"] = _min_safety_distance(mp, path)
        row["path_length"] = _path_length(path)
        row["yaw_change_rate"] = _yaw_change_rate(path)
        row["gear_switches"] = _gear_switches(path)
        if img_path:
            try:
                mp.show_map(path, viz=False, save_fig=True, fig_name=img_path)
                row["fig_path"] = img_path
            except Exception as e:
                row["error"] = (row["error"] + " | " if row["error"] else "") + f"save_fig_failed: {type(e).__name__}: {e}"

    return row


def _mean_ignore_nan(values: List[float]) -> float:
    vv = [float(v) for v in values if not (isinstance(v, float) and math.isnan(v))]
    if not vv:
        return float("nan")
    return float(mean(vv))


def _write_csv(path: str, rows: List[Dict[str, object]], columns: List[str]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=columns)
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in columns})


def _write_markdown(path: str, summary_rows: List[Dict[str, object]]) -> None:
    headers = [
        "method", "trials", "success_rate", "mean_pos_err", "mean_yaw_err",
        "mean_min_safety", "mean_path_len", "mean_time_sec", "mean_yaw_change_rate", "mean_gear_switches"
    ]
    with open(path, "w", encoding="utf-8") as f:
        f.write("# Planner Benchmark Summary\n\n")
        f.write("| " + " | ".join(headers) + " |\n")
        f.write("|" + "|".join(["---"] * len(headers)) + "|\n")
        for r in summary_rows:
            vals = []
            for h in headers:
                v = r.get(h, "")
                if isinstance(v, float):
                    vals.append(f"{v:.6f}")
                else:
                    vals.append(str(v))
            f.write("| " + " | ".join(vals) + " |\n")


def _load_cases_from_json(path: str) -> List[Dict[str, object]]:
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    out: List[Dict[str, object]] = []
    for i, c in enumerate(payload.get("cases", []), start=1):
        start_raw = c.get("start")
        goal_raw = c.get("goal")
        if start_raw is None or goal_raw is None:
            continue
        if len(start_raw) != 3 or len(goal_raw) != 3:
            continue
        start: Pose = (float(start_raw[0]), float(start_raw[1]), float(start_raw[2]))
        goal: Pose = (float(goal_raw[0]), float(goal_raw[1]), float(goal_raw[2]))
        out.append(
            {
                "case_id": int(c.get("case_id", i)),
                "bucket": str(c.get("bucket", "")),
                "start": start,
                "goal": goal,
            }
        )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark astar / rsastar / KinodynamicRRT / kpiece")
    parser.add_argument("--num-cases", type=int, default=20, help="闅忔満璧风偣鏍锋湰鏁伴噺")
    parser.add_argument("--seed", type=int, default=1, help="闅忔満绉嶅瓙")
    parser.add_argument("--map", type=str, default="./SIM.png", help="鍦板浘鏂囦欢")
    parser.add_argument("--goal-from-list", action="store_true", default=True, help="goal 浠?PoseSampler 鍐呯疆鍒楄〃閲囨牱")
    parser.add_argument("--cases-file", type=str, default="", help="Load fixed cases from JSON (e.g., eval_cases_stratified.json)")
    parser.add_argument(
        "--sample-cases-randomly",
        action="store_true",
        help="When using --cases-file and --num-cases<N, randomly sample N cases (seeded by --seed)",
    )
    parser.add_argument("--out-dir", type=str, default="./benchmark", help="缁撴灉杈撳嚭鐩綍")
    parser.add_argument("--enable-dual-inflation", action="store_true", default=True, help="鍚敤鍙屽眰鑶ㄨ儉")
    parser.add_argument("--astar-timeout", type=float, default=60.0, help="A* timeout in seconds")
    parser.add_argument("--rsastar-timeout", type=float, default=60.0, help="RS-A* timeout in seconds")
    parser.add_argument("--enable-rsastar3", action="store_true", help="Enable 3-stage RS-A* planner")
    parser.add_argument("--rsastar3-timeout", type=float, default=60.0, help="3-stage RS-A* total timeout in seconds")
    parser.add_argument("--save-figs", action="store_true", help="save per-case path figures")
    args = parser.parse_args()

    random.seed(args.seed)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(args.out_dir, f"run_{ts}")
    fig_dir = os.path.join(run_dir, "figs")
    os.makedirs(fig_dir, exist_ok=True)

    mp = MapBase(
        args.map,
        vehicle_length=12.3,
        vehicle_width=7.0,
        enable_dual_inflation=bool(args.enable_dual_inflation),
    )
    sampler = PoseSampler(mp, goal_from_list=bool(args.goal_from_list))

    # 涓庡悇瑙勫垝鍣ㄩ粯璁ゅ垽瀹氫繚鎸佷竴鑷寸殑璇勪及闃堝€?
    goal_xy_tol = 3.0
    goal_yaw_tol = math.radians(12.0)

    planners: Dict[str, Callable[[Pose, Pose], Optional[List[Pose]]]] = {
        "astar": lambda s, g: AStarPlanner(
            mp,
            max_curvature=0.05,
            step_len=3.0,
            goal_xy_tol=goal_xy_tol,
            goal_yaw_tol=goal_yaw_tol,
            penalty_weight=0.5,
            allow_reverse=True,
            use_rs_heuristic=True,
            viz_live=False,
            timeout=float(args.astar_timeout),
        ).plan(s, g),
        "rsastar": lambda s, g: RSAStarPlanner(
            mp,
            max_curvature=0.05,
            step_len=3.0,
            yaw_bins=48,
            goal_xy_tol=goal_xy_tol,
            goal_yaw_tol=goal_yaw_tol,
            reverse_penalty=1.0,
            rs_connect_alpha=2,
            rs_connect_every=5,
            penalty_weight=0.5,
            gear_switch_penalty=1.0,
            allow_reverse=True,
            use_rs_heuristic=True,
            viz_live=False,
            timeout=float(args.rsastar_timeout),
        ).plan(s, g),
        "KinodynamicRRT": lambda s, g: KinodynamicRRTPlanner(
            mp,
            max_curvature=0.05,
            step_len=3.0,
            goal_xy_tol=goal_xy_tol,
            goal_yaw_tol=goal_yaw_tol,
            max_iter=4000,
            goal_sample_rate=0.12,
            penalty_weight=0.5,
            allow_reverse=True,
            viz_live=False,
            seed=args.seed,
        ).plan(s, g),
        "kpiece": lambda s, g: KPIECEPlanner(
            mp,
            max_curvature=0.05,
            step_len=3.0,
            goal_xy_tol=goal_xy_tol,
            goal_yaw_tol=goal_yaw_tol,
            max_iter=6000,
            goal_sample_rate=0.10,
            penalty_weight=0.5,
            allow_reverse=True,
            viz_live=False,
            seed=args.seed,
        ).plan(s, g),
    }
    if bool(args.enable_rsastar3):
        rsastar3 = RSAStar3StagePlanner(
            mp,
            max_curvature=0.05,
            goal_xy_tol=goal_xy_tol,
            goal_yaw_tol=goal_yaw_tol,
            penalty_weight=0.5,
            allow_reverse=True,
            use_rs_heuristic=True,
            total_timeout_sec=float(args.rsastar3_timeout),
        )
        planners["rsastar3"] = lambda s, g: rsastar3.plan(s, g)

    detailed_rows: List[Dict[str, object]] = []
    case_rows: List[Dict[str, object]] = []
    case_infos: List[Dict[str, object]] = []
    if args.cases_file and os.path.exists(args.cases_file):
        loaded = _load_cases_from_json(args.cases_file)
        if len(loaded) == 0:
            raise RuntimeError(f"No valid cases found in: {args.cases_file}")
        if int(args.num_cases) > 0 and int(args.num_cases) < len(loaded):
            if bool(args.sample_cases_randomly):
                loaded = random.sample(loaded, int(args.num_cases))
            else:
                loaded = loaded[: int(args.num_cases)]
        case_infos = loaded
        sample_mode = "random" if bool(args.sample_cases_randomly) else "sequential"
        print(f"Loaded {len(case_infos)} cases from {args.cases_file} (sample_mode={sample_mode}, seed={args.seed})")
    else:
        for i in range(max(1, int(args.num_cases))):
            start, goal = sampler.sample_start_and_goal()
            case_infos.append({"case_id": i + 1, "bucket": "", "start": start, "goal": goal})

    for case_i, ci in enumerate(case_infos, start=1):
        case_id = int(ci["case_id"])
        bucket = str(ci.get("bucket", ""))
        start = ci["start"]
        goal = ci["goal"]
        print(f"[Case {case_i}/{len(case_infos)} | id={case_id} bucket={bucket}] start={start}, goal={goal}")
        case_result = {
            "case_id": case_id,
            "bucket": bucket,
            "start_x": start[0],
            "start_y": start[1],
            "start_yaw": start[2],
            "goal_x": goal[0],
            "goal_y": goal[1],
            "goal_yaw": goal[2],
        }
        for name, fn in planners.items():
            img_name = f"case_{case_id:03d}_{name}.png"
            img_path = os.path.join(fig_dir, img_name) if args.save_figs else ""
            row = _run_one(
                planner_name=name,
                planner_call=fn,
                start=start,
                goal=goal,
                mp=mp,
                img_path=img_path,
                goal_xy_tol=goal_xy_tol,
                goal_yaw_tol=goal_yaw_tol,
            )
            row["case_id"] = case_id
            row["bucket"] = bucket
            row["start_x"], row["start_y"], row["start_yaw"] = start
            row["goal_x"], row["goal_y"], row["goal_yaw"] = goal
            detailed_rows.append(row)
            case_result[f"{name}_success"] = int(row["success"])
            print(
                f"  - {name:<15} success={row['success']} "
                f"time={row['compute_time_sec']:.3f}s "
                f"len={row['path_length']} err={row['error']}"
            )
        case_rows.append(case_result)
        print(
            "    success_matrix:",
            f"astar={case_result.get('astar_success', 0)}",
            f"rsastar={case_result.get('rsastar_success', 0)}",
            f"rsastar3={case_result.get('rsastar3_success', 0)}",
            f"KinodynamicRRT={case_result.get('KinodynamicRRT_success', 0)}",
            f"kpiece={case_result.get('kpiece_success', 0)}",
        )

    summary_rows: List[Dict[str, object]] = []
    method_names = list(planners.keys())
    for name in method_names:
        rows = [r for r in detailed_rows if r["method"] == name]
        success_values = [int(r["success"]) for r in rows]
        summary_rows.append(
            {
                "method": name,
                "trials": len(rows),
                "success_rate": (sum(success_values) / len(success_values)) if success_values else float("nan"),
                "mean_pos_err": _mean_ignore_nan([float(r["terminal_pos_err"]) for r in rows]),
                "mean_yaw_err": _mean_ignore_nan([float(r["terminal_yaw_err"]) for r in rows]),
                "mean_min_safety": _mean_ignore_nan([float(r["min_safety_dist"]) for r in rows]),
                "mean_path_len": _mean_ignore_nan([float(r["path_length"]) for r in rows]),
                "mean_time_sec": _mean_ignore_nan([float(r["compute_time_sec"]) for r in rows]),
                "mean_yaw_change_rate": _mean_ignore_nan([float(r["yaw_change_rate"]) for r in rows]),
                "mean_gear_switches": _mean_ignore_nan([float(r["gear_switches"]) for r in rows]),
            }
        )

    detailed_csv = os.path.join(run_dir, "benchmark_details.csv")
    summary_csv = os.path.join(run_dir, "benchmark_summary.csv")
    case_matrix_csv = os.path.join(run_dir, "benchmark_case_matrix.csv")
    summary_md = os.path.join(run_dir, "benchmark_summary.md")

    detail_cols = [
        "case_id", "method", "success", "start_x", "start_y", "start_yaw", "goal_x", "goal_y", "goal_yaw",
        "bucket",
        "terminal_pos_err", "terminal_yaw_err", "min_safety_dist", "path_length", "compute_time_sec",
        "yaw_change_rate", "gear_switches", "fig_path", "error"
    ]
    matrix_cols = [
        "case_id", "bucket", "start_x", "start_y", "start_yaw", "goal_x", "goal_y", "goal_yaw",
        "astar_success", "rsastar_success", "rsastar3_success", "KinodynamicRRT_success", "kpiece_success",
    ]
    summary_cols = [
        "method", "trials", "success_rate", "mean_pos_err", "mean_yaw_err", "mean_min_safety",
        "mean_path_len", "mean_time_sec", "mean_yaw_change_rate", "mean_gear_switches"
    ]

    _write_csv(detailed_csv, detailed_rows, detail_cols)
    _write_csv(summary_csv, summary_rows, summary_cols)
    _write_csv(case_matrix_csv, case_rows, matrix_cols)
    _write_markdown(summary_md, summary_rows)

    print("\nBenchmark finished:")
    print(f"- Detailed table: {detailed_csv}")
    print(f"- Summary table : {summary_csv}")
    print(f"- Case matrix   : {case_matrix_csv}")
    print(f"- Summary markdown: {summary_md}")
    print(f"- Figures dir   : {fig_dir}")


if __name__ == "__main__":
    main()
