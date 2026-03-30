import time
from dataclasses import dataclass
from typing import List, Optional, Tuple

from map import MapBase
from rs_astar import RSAStarPlanner


Pose = Tuple[float, float, float]


@dataclass
class RSStageConfig:
    step_len: float
    yaw_bins: int
    reverse_penalty: float
    rs_connect_alpha: float
    rs_connect_every: int
    rs_heuristic_trigger_ratio: float
    timeout_sec: float


class RSAStar3StagePlanner:
    """
    Coarse-to-fine multi-stage RSA* wrapper with a hard total timeout budget.
    """

    def __init__(
        self,
        map_obj: MapBase,
        max_curvature: float = 0.05,
        goal_xy_tol: float = 3.0,
        goal_yaw_tol: float = 0.20943951023931956,  # 12 deg
        penalty_weight: float = 0.5,
        allow_reverse: bool = True,
        use_rs_heuristic: bool = True,
        total_timeout_sec: float = 60.0,
        stage_configs: Optional[List[RSStageConfig]] = None,
    ) -> None:
        self.map = map_obj
        self.max_curvature = float(max_curvature)
        self.goal_xy_tol = float(goal_xy_tol)
        self.goal_yaw_tol = float(goal_yaw_tol)
        self.penalty_weight = float(penalty_weight)
        self.allow_reverse = bool(allow_reverse)
        self.use_rs_heuristic = bool(use_rs_heuristic)
        self.total_timeout_sec = float(total_timeout_sec)

        if stage_configs is None:
            stage_configs = [
                RSStageConfig(
                    step_len=3.0,
                    yaw_bins=36,
                    reverse_penalty=1.0,
                    rs_connect_alpha=2.0,
                    rs_connect_every=5,
                    rs_heuristic_trigger_ratio=1.0,
                    timeout_sec=10.0,
                ),
                RSStageConfig(
                    step_len=2.5,
                    yaw_bins=48,
                    reverse_penalty=1.0,
                    rs_connect_alpha=2.0,
                    rs_connect_every=5,
                    rs_heuristic_trigger_ratio=1.0,
                    timeout_sec=20.0,
                ),
                RSStageConfig(
                    step_len=2.0,
                    yaw_bins=72,
                    reverse_penalty=1.0,
                    rs_connect_alpha=2.0,
                    rs_connect_every=3,
                    rs_heuristic_trigger_ratio=1.0,
                    timeout_sec=30.0,
                ),
            ]
        self.stage_configs = stage_configs

    def plan(self, start: Pose, goal: Pose) -> Optional[List[Pose]]:
        t0 = time.time()
        for stage in self.stage_configs:
            elapsed = time.time() - t0
            remain = self.total_timeout_sec - elapsed
            if remain <= 1e-3:
                break
            stage_timeout = max(1.0, min(float(stage.timeout_sec), remain))
            planner = RSAStarPlanner(
                self.map,
                max_curvature=self.max_curvature,
                step_len=stage.step_len,
                yaw_bins=stage.yaw_bins,
                allow_reverse=self.allow_reverse,
                reverse_penalty=stage.reverse_penalty,
                rs_connect_alpha=stage.rs_connect_alpha,
                timeout=stage_timeout,
                use_rs_heuristic=self.use_rs_heuristic,
                rs_heuristic_trigger_ratio=stage.rs_heuristic_trigger_ratio,
                rs_connect_every=stage.rs_connect_every,
                goal_xy_tol=self.goal_xy_tol,
                goal_yaw_tol=self.goal_yaw_tol,
                penalty_weight=self.penalty_weight,
                viz_live=False,
            )
            path = planner.plan(start, goal)
            if path:
                return path
        return None
