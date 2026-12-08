"""Bridge local rear-axle trajectories to nuPlan absolute-time EgoStates."""

from math import comb
from typing import Optional

import numpy as np
from scipy.interpolate import CubicHermiteSpline, PchipInterpolator

from nuplan.common.actor_state.ego_state import EgoState
from nuplan.common.actor_state.state_representation import StateSE2, StateVector2D, TimePoint
from nuplan.planning.simulation.trajectory.interpolated_trajectory import InterpolatedTrajectory

from .vectorizer import _rotation, local_to_world


def _step_microseconds(step_s: float) -> int:
    if not np.isfinite(step_s) or step_s <= 0:
        raise ValueError("step interval must be positive and finite")
    microseconds = step_s * 1_000_000
    step_us = round(microseconds)
    if step_us < 1 or not np.isclose(microseconds, step_us, rtol=0, atol=1e-6):
        raise ValueError("step interval must be representable in whole microseconds")
    return step_us


def _time_grid(horizon_s: float, step_s: float) -> tuple[int, int]:
    """Validate that the curve's physical horizon matches the integer timestamp grid."""
    step_us = _step_microseconds(step_s)
    if not np.isfinite(horizon_s) or horizon_s <= 0:
        raise ValueError("horizon_s must be positive and finite")
    num_steps = round(horizon_s * 1_000_000 / step_us)
    if num_steps < 1 or not np.isclose(horizon_s, num_steps * step_us / 1_000_000, rtol=0, atol=1e-12):
        raise ValueError("horizon_s must be an integer multiple of the step interval")
    return num_steps, step_us


def evaluate_quintic_bezier(
    control_points: np.ndarray, u: np.ndarray, *, horizon_s: float = 4.0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate [..., 6, 2] control points at M times, returning [..., M, 2] in m, m/s and m/s²."""
    points, u = np.asarray(control_points, dtype=np.float64), np.asarray(u, dtype=np.float64)
    if points.shape[-2:] != (6, 2) or not np.isfinite(points).all():
        raise ValueError("control_points must be finite with shape (..., 6, 2)")
    if not np.isfinite(horizon_s) or horizon_s <= 0:
        raise ValueError("horizon_s must be positive and finite")
    if u.ndim != 1 or not np.isfinite(u).all() or np.any((u < 0) | (u > 1)):
        raise ValueError("u must be a finite vector in [0, 1]")

    def basis(order: int) -> np.ndarray:
        return np.stack([comb(order, i) * (1 - u) ** (order - i) * u**i for i in range(order + 1)], axis=-1)

    return (
        basis(5) @ points,
        basis(4) @ (5 * np.diff(points, axis=-2)) / horizon_s,
        basis(3) @ (20 * np.diff(points, n=2, axis=-2)) / horizon_s**2,
    )


def kinematics_from_local_waypoints(
    local_xy: np.ndarray, *, horizon_s: float = 4.0, out_step_s: float = 0.1,
    initial_local_velocity: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Resample equally spaced future waypoints from a local (0, 0) anchor.

    Use component-wise PCHIP to keep flat segments stationary. An optional initial
    velocity is limited by the first secant to retain shape preservation.
    """
    future = np.asarray(local_xy, dtype=np.float64)
    if future.ndim != 2 or future.shape[1] != 2 or not len(future) or not np.isfinite(future).all():
        raise ValueError("local_xy must be finite with shape (N, 2), N >= 1")
    num_steps, _ = _time_grid(horizon_s, out_step_s)
    knots = np.linspace(0, horizon_s, len(future) + 1)
    xy = np.vstack((np.zeros(2), future))
    spline = PchipInterpolator(knots, xy, axis=0)
    if initial_local_velocity is not None:
        velocity = np.asarray(initial_local_velocity, dtype=np.float64)
        if velocity.shape != (2,) or not np.isfinite(velocity).all():
            raise ValueError("initial_local_velocity must be finite with shape (2,)")
        slopes = spline(knots, nu=1)
        first_secant = xy[1] / knots[1]
        slopes[0] = np.clip(velocity, np.minimum(0, 3 * first_secant), np.maximum(0, 3 * first_secant))
        spline = CubicHermiteSpline(knots, xy, slopes, axis=0)
    times = np.linspace(0, horizon_s, num_steps + 1)[1:]
    return spline(times), spline(times, nu=1), spline(times, nu=2)


def build_ego_interpolated_trajectory(
    current_ego_state: EgoState, local_xy: np.ndarray, local_vel: np.ndarray,
    local_acc: Optional[np.ndarray] = None, *, step_interval_s: float = 0.1,
    min_heading_speed_mps: float = 0.2,
) -> InterpolatedTrajectory:
    """Build world rear-axle poses with per-state body-frame velocity and acceleration."""
    xy, vel = np.asarray(local_xy, dtype=np.float64), np.asarray(local_vel, dtype=np.float64)
    if xy.ndim != 2 or xy.shape[1] != 2 or not len(xy):
        raise ValueError("local_xy must have shape (M, 2), M >= 1")
    acc = np.zeros_like(xy) if local_acc is None else np.asarray(local_acc, dtype=np.float64)
    if any(values.shape != xy.shape or not np.isfinite(values).all() for values in (xy, vel, acc)):
        raise ValueError("local_xy, local_vel and local_acc must share shape (M, 2) and be finite")
    step_us = _step_microseconds(step_interval_s)
    if not np.isfinite(min_heading_speed_mps) or min_heading_speed_mps < 0:
        raise ValueError("min_heading_speed_mps must be nonnegative and finite")

    origin = np.asarray(current_ego_state.rear_axle.serialize(), dtype=np.float64)
    if not np.isfinite(origin).all():
        raise ValueError("current rear-axle pose must be finite")
    world_xy = local_to_world(xy, origin)
    displacements = np.diff(xy, axis=0, prepend=np.zeros((1, 2)))
    local_heading = 0.0
    states = [current_ego_state]
    for k, (world_position, delta, v, a) in enumerate(zip(world_xy, displacements, vel, acc), start=1):
        speed, displacement = np.linalg.norm(v), np.linalg.norm(delta)
        if not (speed < min_heading_speed_mps and displacement < min_heading_speed_mps * step_interval_s):
            tangent = v if speed > 0.0 else delta
            if np.any(tangent):
                local_heading = np.arctan2(tangent[1], tangent[0])
        world_heading = (origin[2] + local_heading + np.pi) % (2 * np.pi) - np.pi
        rotation = _rotation(local_heading)
        states.append(EgoState.build_from_rear_axle(
            rear_axle_pose=StateSE2(*world_position, world_heading),
            rear_axle_velocity_2d=StateVector2D(*(v @ rotation)),
            rear_axle_acceleration_2d=StateVector2D(*(a @ rotation)),
            tire_steering_angle=0.0,
            time_point=TimePoint(current_ego_state.time_us + k * step_us),
            vehicle_parameters=current_ego_state.car_footprint.vehicle_parameters,
            is_in_auto_mode=True,
        ))
    return InterpolatedTrajectory(states)


def bezier_to_interpolated_trajectory(
    current_ego_state: EgoState, control_points: np.ndarray, *, horizon_s: float = 4.0,
    step_interval_s: float = 0.1, min_heading_speed_mps: float = 0.2,
) -> InterpolatedTrajectory:
    """Sample one selected quintic over (0, horizon_s] and prepend the true current state."""
    num_steps, _ = _time_grid(horizon_s, step_interval_s)
    u = np.arange(1, num_steps + 1, dtype=np.float64) / num_steps
    xy, vel, acc = evaluate_quintic_bezier(control_points, u, horizon_s=horizon_s)
    return build_ego_interpolated_trajectory(
        current_ego_state, xy, vel, acc,
        step_interval_s=step_interval_s, min_heading_speed_mps=min_heading_speed_mps,
    )


def build_stopping_fallback_trajectory(
    current_ego_state: EgoState, *, horizon_s: float = 4.0,
    step_interval_s: float = 0.1, decel_mps2: float = 2.0,
) -> InterpolatedTrajectory:
    """Make a forward constant-deceleration reference, not a collision-checked stop."""
    num_steps, step_us = _time_grid(horizon_s, step_interval_s)
    if not np.isfinite(decel_mps2) or decel_mps2 <= 0:
        raise ValueError("decel_mps2 must be positive and finite")
    v0 = float(current_ego_state.dynamic_car_state.rear_axle_velocity_2d.x)
    v0 = max(0.0, v0) if np.isfinite(v0) else 0.0
    times = np.arange(1, num_steps + 1, dtype=np.float64) * step_us / 1_000_000
    stop_time = v0 / decel_mps2
    moving_time = np.minimum(times, stop_time)
    xy, vel, acc = (np.zeros((num_steps, 2)) for _ in range(3))
    xy[:, 0] = moving_time * (v0 - 0.5 * decel_mps2 * moving_time)
    vel[:, 0] = np.maximum(0.0, v0 - decel_mps2 * times)
    acc[:, 0] = np.where(times < stop_time, -decel_mps2, 0.0)
    return build_ego_interpolated_trajectory(current_ego_state, xy, vel, acc, step_interval_s=step_interval_s)
