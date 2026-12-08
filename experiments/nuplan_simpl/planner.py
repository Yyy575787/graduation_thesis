"""Minimal SIMPL Top-1 planner for nuPlan simulation."""

from collections.abc import Mapping
from typing import Optional, Type

import numpy as np
import torch

from nuplan.planning.simulation.observation.observation_type import DetectionsTracks, Observation
from nuplan.planning.simulation.planner.abstract_planner import AbstractPlanner, PlannerInitialization, PlannerInput
from nuplan.planning.simulation.trajectory.abstract_trajectory import AbstractTrajectory

from .model import apply_lane_ablation, build_model, ego_bezier_predictions, pack
from .trajectory import _time_grid, bezier_to_interpolated_trajectory, build_stopping_fallback_trajectory
from .vectorizer import scene_to_simpl


class NuPlanSimplPlanner(AbstractPlanner):
    """Bridge packed features to a nuPlan trajectory without consuming scenario futures."""

    requires_scenario = False

    def __init__(
        self, checkpoint_path: Optional[str] = None, ablation_mode: str = "B1",
        device: str = "cpu", horizon_s: float = 4.0, step_interval_s: float = 0.1,
        min_heading_speed_mps: float = 0.2, seed: int = 0,
    ):
        if ablation_mode not in ("B1", "B2", "B3"):
            raise ValueError(f"Unsupported ablation_mode: {ablation_mode}")
        if not np.isfinite(horizon_s) or horizon_s < 1.0:
            raise ValueError("horizon_s must cover the default LQR 1.0 s lookahead")
        _time_grid(horizon_s, step_interval_s)
        if not np.isfinite(min_heading_speed_mps) or min_heading_speed_mps < 0:
            raise ValueError("min_heading_speed_mps must be nonnegative and finite")

        self._checkpoint_path = checkpoint_path
        self._ablation_mode = ablation_mode
        self._torch_device = torch.device(device)
        self._horizon_s = horizon_s
        self._step_interval_s = step_interval_s
        self._min_heading_speed_mps = min_heading_speed_mps
        self._seed = seed
        self._model = None
        self._initialization = None
        self.fallback_count = 0
        self.last_fallback_reason = None
        self.last_selected_mode = None
        self.mode_top1_hist = []

    def name(self) -> str:
        return f"NuPlanSimplPlanner_{self._ablation_mode}"

    def observation_type(self) -> Type[Observation]:
        return DetectionsTracks

    def initialize(self, initialization: PlannerInitialization) -> None:
        with torch.random.fork_rng(devices=[]):
            # Layers initialize on CPU before build_model moves them to the target device.
            torch.random.default_generator.manual_seed(self._seed)
            model = build_model(self._torch_device).eval()
        if self._checkpoint_path:
            # PyTorch 1.9 deserializes via pickle; only load trusted checkpoints.
            state = torch.load(self._checkpoint_path, map_location=self._torch_device)
            if isinstance(state, Mapping):
                for key in ("model_state_dict", "state_dict"):
                    if key in state:
                        state = state[key]
                        break
            model.load_state_dict(state, strict=True)

        self._initialization = initialization
        self._model = model
        self.fallback_count = 0
        self.last_fallback_reason = None
        self.last_selected_mode = None
        self.mode_top1_hist = [0] * model.pred_net.num_modes

    def compute_planner_trajectory(self, current_input: PlannerInput) -> AbstractTrajectory:
        if self._initialization is None or self._model is None:
            raise RuntimeError("NuPlanSimplPlanner must be initialized before computing a trajectory")
        current_ego_state = current_input.history.ego_states[-1]
        if current_ego_state.time_us != current_input.iteration.time_point.time_us:
            raise ValueError("current ego history and planner iteration timestamps must match")

        scene = scene_to_simpl(self._initialization, current_input)
        batch = apply_lane_ablation(pack([scene]), self._ablation_mode)
        with torch.inference_mode():
            control_points, probs = ego_bezier_predictions(self._model, batch)

        if not (torch.isfinite(control_points).all() and torch.isfinite(probs).all()):
            self.fallback_count += 1
            self.last_fallback_reason = "non_finite_prediction"
            self.last_selected_mode = None
            return build_stopping_fallback_trajectory(
                current_ego_state, horizon_s=self._horizon_s, step_interval_s=self._step_interval_s,
            )

        best_mode = int(probs[0].argmax().item())
        trajectory = bezier_to_interpolated_trajectory(
            current_ego_state, control_points[0, best_mode].detach().cpu().numpy(),
            horizon_s=self._horizon_s, step_interval_s=self._step_interval_s,
            min_heading_speed_mps=self._min_heading_speed_mps,
        )
        self.last_selected_mode = best_mode
        self.mode_top1_hist[best_mode] += 1
        self.last_fallback_reason = None
        return trajectory
