"""Deterministic trajectory, tracker and planner interface tests."""

import pickle
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

from nuplan.common.actor_state.ego_state import EgoState
from nuplan.common.actor_state.state_representation import StateSE2, StateVector2D, TimePoint
from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
from nuplan.common.maps.maps_datatypes import TrafficLightStatusType
from nuplan.planning.simulation.controller.motion_model.kinematic_bicycle import KinematicBicycleModel
from nuplan.planning.simulation.controller.tracker.lqr import LQRTracker
from nuplan.planning.simulation.observation.observation_type import DetectionsTracks
from nuplan.planning.simulation.simulation_time_controller.simulation_iteration import SimulationIteration
from nuplan.planning.simulation.trajectory.interpolated_trajectory import InterpolatedTrajectory

from .model import apply_lane_ablation, ego_bezier_predictions, ego_predictions, pack
from .planner import NuPlanSimplPlanner
from .smoke import memory_inputs
from .trajectory import (
    bezier_to_interpolated_trajectory,
    build_ego_interpolated_trajectory,
    evaluate_quintic_bezier,
    kinematics_from_local_waypoints,
)
from .vectorizer import scene_to_simpl, world_to_local


_ANCHOR_US = 20_000_000
_STEP_US = 100_000
_VEHICLE = get_pacifica_parameters()


def _state(pose, speed, steering=0.0):
    return EgoState.build_from_rear_axle(
        StateSE2(*pose), StateVector2D(speed, 0), StateVector2D(0, 0),
        steering, TimePoint(_ANCHOR_US), _VEHICLE,
    )


def _tracker():
    return LQRTracker(
        q_longitudinal=np.array([10.0]), r_longitudinal=np.array([1.0]),
        q_lateral=np.array([1.0, 10.0, 0.0]), r_lateral=np.array([1.0]),
        discretization_time=0.1, tracking_horizon=10,
        jerk_penalty=1e-4, curvature_rate_penalty=1e-2,
        stopping_proportional_gain=0.5, stopping_velocity=0.2, vehicle=_VEHICLE,
    )


def _pose_delta(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


def _linear_states(trajectory):
    return np.asarray([state.to_split_state().linear_states for state in trajectory.get_sampled_trajectory()])


def test_quintic_bezier_derivatives_match_finite_difference():
    control_points = np.random.default_rng(88).normal(size=(2, 6, 6, 2))
    horizon_s, dt = 4.0, 1e-3
    u = np.linspace(0.05, 0.95, 31)
    xy, vel, acc = evaluate_quintic_bezier(control_points, u, horizon_s=horizon_s)
    before = evaluate_quintic_bezier(control_points, u - dt / horizon_s, horizon_s=horizon_s)[0]
    after = evaluate_quintic_bezier(control_points, u + dt / horizon_s, horizon_s=horizon_s)[0]
    np.testing.assert_allclose(vel, (after - before) / (2 * dt), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(acc, (after - 2 * xy + before) / dt**2, rtol=1e-4, atol=1e-4)
    print(f"Bezier FD: velocity max_abs={np.max(np.abs(vel - (after - before) / (2 * dt))):.9g} m/s, "
          f"acceleration max_abs={np.max(np.abs(acc - (after - 2 * xy + before) / dt**2)):.9g} m/s^2")
    # Degree-five representation of 6 m/s straight motion over four seconds.
    straight = np.column_stack((np.linspace(0, 24, 6), np.zeros(6)))
    _, velocity, acceleration = evaluate_quintic_bezier(straight, np.array([0, 0.5, 1]))
    np.testing.assert_allclose(velocity, [[6, 0]] * 3, atol=1e-12)
    np.testing.assert_allclose(acceleration, 0, atol=1e-12)


def test_coordinate_and_body_velocity_roundtrip():
    origin = np.array([125.0, -340.0, 1.15])
    ego = _state(origin, 4.0)
    t = 0.1 * np.arange(1, 41)
    radius, rate = 5.0, 1.1
    angle = origin[2] + rate * t
    world_xy = origin[:2] + radius * np.column_stack((
        np.sin(angle) - np.sin(origin[2]), np.cos(origin[2]) - np.cos(angle),
    ))
    local_xy = world_to_local(world_xy, origin)
    local_velocity = radius * rate * np.column_stack((np.cos(rate * t), np.sin(rate * t)))
    local_acceleration = radius * rate**2 * np.column_stack((-np.sin(rate * t), np.cos(rate * t)))
    trajectory = build_ego_interpolated_trajectory(ego, local_xy, local_velocity, local_acceleration)
    sampled = trajectory.get_sampled_trajectory()
    assert sampled[0] is ego
    assert all(state.car_footprint.vehicle_parameters is _VEHICLE for state in sampled)
    np.testing.assert_array_equal(np.diff([state.time_us for state in sampled]), _STEP_US)
    queried = trajectory.get_state_at_times([state.time_point for state in sampled[1:]])
    actual_xy = np.stack([state.rear_axle.array for state in queried])
    np.testing.assert_allclose(actual_xy, world_xy, rtol=0, atol=1e-6)
    np.testing.assert_allclose(
        [state.dynamic_car_state.rear_axle_velocity_2d.array for state in queried],
        np.tile([radius * rate, 0], (40, 1)), rtol=0, atol=1e-12,
    )
    np.testing.assert_allclose(
        [state.dynamic_car_state.rear_axle_acceleration_2d.array for state in queried],
        np.tile([0, radius * rate**2], (40, 1)), rtol=0, atol=1e-12,
    )
    np.testing.assert_allclose(_pose_delta([state.rear_axle.heading for state in queried] - angle), 0, atol=1e-12)
    assert all(-np.pi <= state.rear_axle.heading < np.pi for state in sampled)
    print(f"Rear-axle XY roundtrip max_abs={np.max(np.abs(actual_xy - world_xy)):.9g} m")


def _reference(kind, t):
    if kind == "straight":
        return np.stack((6 * t, np.zeros_like(t)), axis=-1), np.zeros_like(t)
    if kind == "turn":
        angle = t / 4
        return 20 * np.stack((np.sin(angle), 1 - np.cos(angle)), axis=-1), angle
    moving = np.minimum(t, 2.0)
    return np.stack((4 * moving - moving**2, np.zeros_like(t)), axis=-1), np.zeros_like(t)


@pytest.mark.parametrize("kind", ["straight", "turn", "stop"])
def test_lqr_closed_loop_tracking_on_straight_turn_and_stop(kind):
    tracker, model = _tracker(), KinematicBicycleModel(_VEHICLE)
    speed = {"straight": 6, "turn": 5, "stop": 4}[kind]
    steering = np.arctan(_VEHICLE.wheel_base / 20) if kind == "turn" else 0.0
    ego = _state([0, 0, 0], speed, steering)
    lateral_errors, heading_errors, stationary_heading_changes = [], [], []
    dt = TimePoint(_STEP_US)
    for i in range(40):
        # Keep the world expert fixed; transform its future window into ego's current frame.
        future_t = (i + np.arange(1, 9) * 5) / 10
        future_xy, _ = _reference(kind, future_t)
        xy, vel, acc = kinematics_from_local_waypoints(world_to_local(future_xy, np.asarray(ego.rear_axle.serialize())))
        trajectory = build_ego_interpolated_trajectory(ego, xy, vel, acc)
        if kind == "stop":
            steps = np.arange(1, 41)
            settled = (i + steps >= 25) & (steps >= 5)  # exclude the segment from the live anchor
            assert (vel[settled] == 0).all() and (acc[settled] == 0).all()
            headings = np.array([s.rear_axle.heading for s in trajectory.get_sampled_trajectory()[1:]])
            stationary_heading_changes.extend(np.abs(_pose_delta(np.diff(headings[settled]))))
        current = SimulationIteration(ego.time_point, i)
        following = SimulationIteration(ego.time_point + dt, i + 1)
        command = tracker.track_trajectory(current, following, ego, trajectory)
        ego = model.propagate_state(ego, command, dt)
        exact_xy, exact_heading = _reference(kind, (i + 1) / 10)
        dx, dy = ego.rear_axle.array - exact_xy
        lateral_errors.append(abs(-dx * np.sin(exact_heading) + dy * np.cos(exact_heading)))
        heading_errors.append(abs(_pose_delta(ego.rear_axle.heading - exact_heading)))

    lateral, heading = max(lateral_errors), max(heading_errors)
    final_speed = abs(ego.dynamic_car_state.rear_axle_velocity_2d.x)
    stationary_change = max(stationary_heading_changes, default=0.0)
    print(f"LQR {kind}: lateral={lateral:.9g} m, heading={heading:.9g} rad, "
          f"final_speed={final_speed:.9g} m/s, static_heading_step={stationary_change:.9g} rad")
    assert lateral < (0.35 if kind == "turn" else 0.05)
    if kind == "stop":
        assert stationary_change < 1e-6
        assert final_speed < 0.25
    else:
        assert heading < (0.08 if kind == "turn" else 0.02)


def test_planner_ablation_checkpoint_and_fallback(tmp_path):
    initialization, planner_input = memory_inputs(with_static=True)
    no_route = replace(initialization, route_roadblock_ids=[])
    green = replace(planner_input.traffic_light_data[0], status=TrafficLightStatusType.GREEN)
    new_light = replace(planner_input, traffic_light_data=[green])
    current = planner_input.history.ego_states[-1]
    following = SimulationIteration(TimePoint(_ANCHOR_US + _STEP_US), 1)
    tracker = _tracker()
    batch = pack([scene_to_simpl(initialization, planner_input)])
    lane_input = batch["LANES"].clone()
    assert apply_lane_ablation(batch)["LANES"] is not batch["LANES"]
    assert torch.equal(apply_lane_ablation(batch, "B1")["LANES"][..., 7:], torch.zeros_like(lane_input[..., 7:]))
    assert torch.equal(apply_lane_ablation(batch, "B2")["LANES"][..., 7], lane_input[..., 7])
    assert torch.equal(apply_lane_ablation(batch, "B2")["LANES"][..., 8:], torch.zeros_like(lane_input[..., 8:]))
    assert torch.equal(batch["LANES"], lane_input)

    old_threads = torch.get_num_threads()
    torch.set_num_threads(min(old_threads, 4))
    try:
        for mode in ("B1", "B2", "B3"):
            planner = NuPlanSimplPlanner(ablation_mode=mode)
            planner.initialize(initialization)
            baseline = planner.compute_planner_trajectory(planner_input)
            changed_light = planner.compute_planner_trajectory(new_light)
            planner.initialize(no_route)
            changed_route = planner.compute_planner_trajectory(planner_input)
            assert isinstance(baseline, InterpolatedTrajectory)
            assert len(baseline.get_sampled_trajectory()) == 41
            assert baseline.get_sampled_trajectory()[0] is current
            assert (baseline.start_time.time_us, baseline.end_time.time_us) == (20_000_000, 24_000_000)
            command = tracker.track_trajectory(planner_input.iteration, following, current, baseline)
            assert np.isfinite([command.rear_axle_acceleration_2d.x, command.tire_steering_rate]).all()
            assert planner.fallback_count == 0 and planner.last_selected_mode in range(6)
            assert np.array_equal(_linear_states(baseline), _linear_states(changed_light)) == (mode != "B3")
            assert np.array_equal(_linear_states(baseline), _linear_states(changed_route)) == (mode == "B1")

        source = NuPlanSimplPlanner(seed=11)
        source.initialize(initialization)
        expected = source.compute_planner_trajectory(planner_input)
        with torch.inference_mode():
            packed = apply_lane_ablation(batch, "B1")
            controls, probs = ego_bezier_predictions(source._model, packed)
            legacy_xy, legacy_probs = ego_predictions(source._model, packed)
            assert controls.shape == (1, 6, 6, 2) and probs.shape == (1, 6)
            assert torch.equal(probs, legacy_probs)
            dense_xy, _, _ = evaluate_quintic_bezier(controls.numpy(), np.linspace(0, 1, 8))
            np.testing.assert_allclose(dense_xy, legacy_xy.numpy(), rtol=1e-6, atol=1e-7)
        np.testing.assert_array_equal(
            _linear_states(expected),
            _linear_states(bezier_to_interpolated_trajectory(current, controls[0, int(probs[0].argmax())].numpy())),
        )
        for wrapper in (None, "model_state_dict", "state_dict"):
            checkpoint = tmp_path / f"{wrapper or 'raw'}.pt"
            state = source._model.state_dict()
            torch.save({wrapper: state} if wrapper else state, checkpoint)
            reloaded = NuPlanSimplPlanner(checkpoint_path=str(checkpoint))
            reloaded.initialize(initialization)
            np.testing.assert_array_equal(_linear_states(reloaded.compute_planner_trajectory(planner_input)),
                                          _linear_states(expected))
            assert reloaded.last_selected_mode == source.last_selected_mode
            assert sum(reloaded.mode_top1_hist) == 1
            assert reloaded.mode_top1_hist[reloaded.last_selected_mode] == 1

        with torch.no_grad():
            reloaded._model.pred_net.reg[-1].weight.fill_(float("nan"))
        fallback = reloaded.compute_planner_trajectory(planner_input)
        assert reloaded.last_fallback_reason == "non_finite_prediction"
        assert reloaded.fallback_count == 1 and reloaded.last_selected_mode is None
        assert sum(reloaded.mode_top1_hist) == 1
        states = fallback.get_sampled_trajectory()
        speed = [state.dynamic_car_state.rear_axle_velocity_2d.x for state in states]
        np.testing.assert_allclose(speed, np.maximum(0.0, 4.0 - 2.0 * np.arange(41) / 10), atol=1e-12)
        position = world_to_local(np.stack([state.rear_axle.array for state in states]), np.asarray(current.rear_axle.serialize()))
        t_move = np.minimum(np.arange(41) / 10, 2.0)
        np.testing.assert_allclose(position[:, 0], 4.0 * t_move - t_move**2, atol=1e-12)
        np.testing.assert_allclose(position[:, 1], 0.0, atol=1e-12)
    finally:
        torch.set_num_threads(old_threads)


def test_hydra_planner_config_instantiation():
    config_path = Path(__file__).parent / "config/planner/nuplan_simpl_planner.yaml"
    cfg = OmegaConf.load(config_path)
    planner = pickle.loads(pickle.dumps(instantiate(cfg.nuplan_simpl_planner)))
    assert isinstance(planner, NuPlanSimplPlanner)
    assert planner.name() == "NuPlanSimplPlanner_B1"
    assert planner.observation_type() is DetectionsTracks
    assert planner._model is None


def test_waypoints_stay_flat_and_bad_time_grids_are_rejected():
    local_xy = np.array([[1., 0], [2., 0], [2., 0], [2., 0]])
    xy, vel, acc = kinematics_from_local_waypoints(local_xy, initial_local_velocity=np.array([2.0, 0.0]))
    assert np.all(np.diff(xy[:, 0]) >= 0) and np.max(xy[:, 0]) == 2.0
    np.testing.assert_array_equal(xy[19:], np.broadcast_to(local_xy[-1], (21, 2)))
    np.testing.assert_array_equal(vel[19:], 0)
    np.testing.assert_array_equal(acc[19:], 0)
    with pytest.raises(ValueError, match="integer multiple"):
        kinematics_from_local_waypoints(local_xy, out_step_s=0.3)
    with pytest.raises(ValueError, match="microseconds"):
        NuPlanSimplPlanner(step_interval_s=1e-8)


def test_low_speed_noisy_tangent_preserves_heading_and_body_components():
    ego = _state([5.0, 10.0, 2.9], 3.0)
    v = np.array([1.0, 1.0])
    xy = np.array([[0.1, 0.1], [0.099, 0.1], [0.099, 0.1]])
    trajectory = build_ego_interpolated_trajectory(ego, xy, np.stack([v, -0.01 * v, [0, 0]]))
    states = trajectory.get_sampled_trajectory()[1:]
    heading = _pose_delta(2.9 + np.pi / 4)
    np.testing.assert_allclose([state.rear_axle.heading for state in states], heading, atol=1e-12)
    velocity = [state.dynamic_car_state.rear_axle_velocity_2d.array for state in states]
    np.testing.assert_allclose(velocity, [[np.sqrt(2), 0], [-0.01 * np.sqrt(2), 0], [0, 0]], atol=1e-12)
