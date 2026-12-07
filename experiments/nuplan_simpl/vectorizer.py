"""Convert a nuPlan planner tick into fixed-size SIMPL scene features."""

from dataclasses import dataclass, replace
from math import ceil
from typing import Optional

import numpy as np
from shapely.geometry import LineString, Point, box

from nuplan.common.actor_state.tracked_objects_types import AGENT_TYPES, STATIC_OBJECT_TYPES, TrackedObjectType
from nuplan.common.maps.maps_datatypes import SemanticMapLayer, TrafficLightStatusType
from nuplan.planning.simulation.observation.observation_type import DetectionsTracks
from nuplan.planning.simulation.planner.abstract_planner import PlannerInitialization, PlannerInput

HISTORY_STEPS = 20
HISTORY_STEP_US = 100_000
MAX_SAMPLE_AGE_US = 50_000
LANE_STEPS = 10
# Explicit order keeps the one-hot channels stable; the devkit groups are sets.
ACTOR_TYPES = (
    TrackedObjectType.VEHICLE, TrackedObjectType.PEDESTRIAN, TrackedObjectType.BICYCLE, TrackedObjectType.EGO,
)
STATIC_TYPES = (
    TrackedObjectType.TRAFFIC_CONE, TrackedObjectType.BARRIER,
    TrackedObjectType.CZONE_SIGN, TrackedObjectType.GENERIC_OBJECT,
)
assert set(ACTOR_TYPES) == AGENT_TYPES and set(STATIC_TYPES) == STATIC_OBJECT_TYPES
LIGHT_STATES = (
    TrafficLightStatusType.RED, TrafficLightStatusType.YELLOW,
    TrafficLightStatusType.GREEN, TrafficLightStatusType.UNKNOWN,
)
ACTOR_CHANNELS = (
    "dx", "dy", "vx", "vy", "heading_cos", "heading_sin", "length", "width",
    *(kind.name.lower() for kind in ACTOR_TYPES), "observed", "step_valid", "velocity_valid",
)
STATIC_CHANNELS = ("length", "width", *(kind.name.lower() for kind in STATIC_TYPES))
LANE_CHANNELS = (
    "mid_x", "mid_y", "unit_dx", "unit_dy", "length", "lane", "lane_connector", "is_on_route",
    *(state.name.lower() for state in LIGHT_STATES), "light_valid",
)
_ACTOR_TYPE_FEATURES = np.eye(len(ACTOR_TYPES), dtype=np.float32)
_STATIC_TYPE_FEATURES = np.eye(len(STATIC_TYPES), dtype=np.float32)
_LIGHT_FEATURES = np.eye(len(LIGHT_STATES), dtype=np.float32)


@dataclass(frozen=True)
class VectorizerConfig:
    radius_m: float = 100.0
    lane_chunk_m: float = 30.0
    max_actors: int = 32
    max_lanes: int = 128
    max_statics: int = 64

    def __post_init__(self):
        if not np.isfinite(self.radius_m) or self.radius_m <= 0:
            raise ValueError("radius_m must be positive and finite")
        if not np.isfinite(self.lane_chunk_m) or self.lane_chunk_m <= 0:
            raise ValueError("lane_chunk_m must be positive and finite")
        if self.max_actors < 1 or self.max_lanes < 0 or self.max_statics < 0:
            raise ValueError("max_actors must include ego; max_lanes and max_statics must be nonnegative")


@dataclass(frozen=True)
class SceneFeatures:
    actors: np.ndarray
    lanes: np.ndarray
    actor_mask: np.ndarray
    lane_mask: np.ndarray
    actor_centers: np.ndarray
    actor_directions: np.ndarray
    lane_centers: np.ndarray
    lane_directions: np.ndarray
    origin: np.ndarray
    anchor_time_us: int
    config: VectorizerConfig
    actor_ids: tuple[str, ...]
    lane_keys: tuple[tuple[str, str, int], ...]
    statics: np.ndarray
    static_mask: np.ndarray
    static_centers: np.ndarray
    static_directions: np.ndarray
    static_ids: tuple[str, ...]


@dataclass(frozen=True)
class _ActorSample:
    xy: np.ndarray
    heading: float
    velocity: Optional[np.ndarray]
    dimensions: tuple[float, float]
    kind: TrackedObjectType


def _rotation(heading: float) -> np.ndarray:
    c, s = np.cos(heading), np.sin(heading)
    return np.array([[c, -s], [s, c]])


def world_to_local(xy: np.ndarray, origin: np.ndarray) -> np.ndarray:
    """Transform row vectors using an origin given as [x, y, heading]."""
    return (xy - origin[:2]) @ _rotation(origin[2])


def local_to_world(xy: np.ndarray, origin: np.ndarray) -> np.ndarray:
    return xy @ _rotation(origin[2]).T + origin[:2]


def _ego_sample(state) -> Optional[_ActorSample]:
    pose = state.rear_axle
    if not np.isfinite([pose.x, pose.y, pose.heading]).all():
        return None
    # nuPlan ego velocity is body-relative. Tracked-agent velocity is world-relative.
    velocity = state.dynamic_car_state.rear_axle_velocity_2d.array @ _rotation(pose.heading).T
    dimensions = (state.car_footprint.length, state.car_footprint.width)
    return _ActorSample(pose.array, pose.heading, velocity, dimensions, TrackedObjectType.EGO)


def _tracked_samples(observation: DetectionsTracks, *, current: bool) -> dict:
    if not isinstance(observation, DetectionsTracks):
        raise TypeError("SIMPL requires DetectionsTracks observations")
    samples = {}
    for obj in sorted(observation.tracked_objects, key=lambda obj: obj.token):
        if obj.tracked_object_type == TrackedObjectType.EGO or obj.tracked_object_type not in ACTOR_TYPES:
            continue
        if obj.track_token is None and not current:
            continue
        key = (obj.track_token is None, obj.track_token or obj.token)
        pose = obj.center
        if key in samples or not np.isfinite([pose.x, pose.y, pose.heading]).all():
            continue
        velocity = getattr(obj, "velocity", None)
        samples[key] = _ActorSample(
            pose.array, pose.heading, velocity.array if velocity is not None else None,
            (obj.box.length, obj.box.width), obj.tracked_object_type,
        )
    return samples


def _actor_features(samples: list, times_us: np.ndarray) -> np.ndarray:
    anchor = samples[-1]
    rotation = _rotation(anchor.heading)
    features = np.zeros((HISTORY_STEPS, len(ACTOR_CHANNELS)), dtype=np.float32)
    for index, sample in enumerate(samples):
        if sample is None:
            continue
        previous = samples[index - 1] if index else None
        delta = np.zeros(2) if previous is None else (sample.xy - previous.xy) @ rotation
        velocity = sample.velocity
        if velocity is not None and np.isfinite(velocity).all():
            velocity = velocity @ rotation
        elif previous is not None:
            velocity = delta / ((times_us[index] - times_us[index - 1]) * 1e-6)
        else:
            velocity = None
        heading = sample.heading - anchor.heading
        dimensions = [value if np.isfinite(value) and value > 0 else 0 for value in sample.dimensions]
        features[index] = (
            *delta, *(velocity if velocity is not None else (0, 0)),
            np.cos(heading), np.sin(heading), *dimensions,
            *_ACTOR_TYPE_FEATURES[ACTOR_TYPES.index(sample.kind)],
            1, previous is not None, velocity is not None,
        )
    return features


def _fill_actors(scene: SceneFeatures, planner_input: PlannerInput, config: VectorizerConfig) -> tuple[str, ...]:
    states, observations = planner_input.history.ego_states, planner_input.history.observations
    times_us = np.asarray([state.time_us for state in states], dtype=np.int64)
    if np.any(np.diff(times_us) <= 0) or times_us[-1] != scene.anchor_time_us:
        raise ValueError("History timestamps must strictly increase and end at the planner iteration")
    if not np.isfinite(scene.origin).all():
        raise ValueError("Non-finite ego anchor pose")
    targets_us = scene.anchor_time_us - np.arange(HISTORY_STEPS - 1, -1, -1) * HISTORY_STEP_US
    indices = np.searchsorted(times_us, targets_us, side="right") - 1
    matched = (indices >= 0) & (targets_us - times_us[indices.clip(min=0)] <= MAX_SAMPLE_AGE_US)
    selected_times_us = times_us[indices.clip(min=0)]
    ego_history, tracks_history = [], []
    for index, valid in zip(indices, matched):
        ego_history.append(_ego_sample(states[index]) if valid else None)
        tracks_history.append(_tracked_samples(observations[index], current=index == len(states) - 1) if valid else {})

    tracks = tracks_history[-1]
    distances = {key: np.linalg.norm(sample.xy - scene.origin[:2]) for key, sample in tracks.items()}
    keys = sorted((key for key in tracks if distances[key] <= config.radius_m), key=lambda key: (distances[key], key))
    keys = keys[:config.max_actors - 1]
    actor_ids = ("ego", *(f"detection:{key[1]}" if key[0] else key[1] for key in keys))
    histories = [ego_history, *([frame.get(key) for frame in tracks_history] for key in keys)]
    for index, samples in enumerate(histories):
        anchor = samples[-1]
        scene.actors[index] = _actor_features(samples, selected_times_us)
        scene.actor_mask[index] = True
        scene.actor_centers[index] = world_to_local(anchor.xy, scene.origin)
        heading = anchor.heading - scene.origin[2]
        scene.actor_directions[index] = (np.cos(heading), np.sin(heading))
    return actor_ids


def _fill_statics(scene: SceneFeatures, planner_input: PlannerInput, config: VectorizerConfig) -> tuple[str, ...]:
    observation = planner_input.history.observations[-1]
    if not isinstance(observation, DetectionsTracks):
        raise TypeError("SIMPL requires DetectionsTracks observations")
    detections = {}
    for obj in sorted(observation.tracked_objects, key=lambda obj: obj.token):
        if obj.tracked_object_type not in STATIC_TYPES:
            continue
        key = (obj.track_token is None, obj.track_token or obj.token)
        pose = obj.center
        if key not in detections and np.isfinite([pose.x, pose.y, pose.heading]).all():
            detections[key] = (obj, pose)

    distances = {key: np.linalg.norm(pose.array - scene.origin[:2]) for key, (_, pose) in detections.items()}
    keys = sorted(
        (key for key, distance in distances.items() if distance <= config.radius_m),
        key=lambda key: (distances[key], key),
    )[:config.max_statics]
    for index, key in enumerate(keys):
        obj, pose = detections[key]
        dimensions = (value if np.isfinite(value) and value > 0 else 0.0 for value in (obj.box.length, obj.box.width))
        scene.statics[index] = (*dimensions, *_STATIC_TYPE_FEATURES[STATIC_TYPES.index(obj.tracked_object_type)])
        scene.static_mask[index] = True
        scene.static_centers[index] = world_to_local(pose.array, scene.origin)
        heading = pose.heading - scene.origin[2]
        scene.static_directions[index] = (np.cos(heading), np.sin(heading))
    return tuple(f"detection:{key[1]}" if key[0] else key[1] for key in keys)


def _line_parts(geometry):
    if isinstance(geometry, LineString):
        if geometry.length > 1e-6:
            yield geometry
    elif hasattr(geometry, "geoms"):
        for part in geometry.geoms:
            yield from _line_parts(part)


def _lane_chunks(lane, patch, chunk_size):
    points = np.asarray([(point.x, point.y) for point in lane.baseline_path.discrete_path], dtype=np.float64)
    if len(points) < 2 or not np.isfinite(points).all():
        return
    line = LineString(points)
    parts = []
    for part in _line_parts(line.intersection(patch)):
        start = line.project(Point(part.coords[0]))
        end = line.project(Point(part.coords[-1]))
        coords = list(part.coords) if start <= end else list(reversed(part.coords))
        parts.append((min(start, end), LineString(coords)))
    for _, part in sorted(parts, key=lambda item: item[0]):
        edges = np.linspace(0, part.length, ceil(part.length / chunk_size) + 1)
        for start, end in zip(edges[:-1], edges[1:]):
            samples = [part.interpolate(float(s)).coords[0] for s in np.linspace(start, end, LANE_STEPS + 1)]
            yield np.asarray(samples)


def _active_lights(planner_input: PlannerInput) -> dict:
    lights = {}
    for record in planner_input.traffic_light_data or ():
        if record.timestamp == planner_input.iteration.time_us:
            key = str(record.lane_connector_id)
            previous = lights.get(key, record.status)
            lights[key] = record.status if record.status == previous else TrafficLightStatusType.UNKNOWN
    return lights


def _fill_lanes(scene, initialization, planner_input, config) -> tuple[tuple[str, str, int], ...]:
    pose = planner_input.history.ego_states[-1].rear_axle
    layers = [SemanticMapLayer.LANE, SemanticMapLayer.LANE_CONNECTOR]
    nearby = initialization.map_api.get_proximal_map_objects(pose.point, config.radius_m, layers)
    route = {str(roadblock_id) for roadblock_id in initialization.route_roadblock_ids}
    lights = _active_lights(planner_input)
    x, y = scene.origin[:2]
    radius = config.radius_m
    patch = box(x - radius, y - radius, x + radius, y + radius)
    ego_point = Point(x, y)
    chunks = []
    for layer in layers:
        connector = layer == SemanticMapLayer.LANE_CONNECTOR
        for lane in nearby.get(layer, ()):
            status = lights.get(str(lane.id)) if connector else None
            color = TrafficLightStatusType.UNKNOWN if status is None else status
            semantics = (
                not connector, connector, str(lane.get_roadblock_id()) in route,
                *_LIGHT_FEATURES[LIGHT_STATES.index(color)], status is not None,
            )
            for chunk_id, points in enumerate(_lane_chunks(lane, patch, config.lane_chunk_m)):
                key = (layer.name, str(lane.id), chunk_id)
                chunks.append((LineString(points).distance(ego_point), key, points, semantics))

    keys = []
    tangent_order = sorted(range(LANE_STEPS), key=lambda i: abs(i + 0.5 - LANE_STEPS / 2))
    for _, key, points, semantics in sorted(chunks, key=lambda item: item[:2]):
        index = len(keys)
        if index == config.max_lanes:
            break
        center = points[LANE_STEPS // 2]
        vectors = np.diff(points, axis=0)
        lengths = np.linalg.norm(vectors, axis=1)
        tangent = next((vectors[i] for i in tangent_order if lengths[i] > 1e-8), None)
        if tangent is None:
            continue
        heading = np.arctan2(tangent[1], tangent[0])
        local_midpoints = ((points[:-1] + points[1:]) * 0.5 - center) @ _rotation(heading)
        unit_vectors = np.divide(vectors, lengths[:, None], out=np.zeros_like(vectors), where=lengths[:, None] > 1e-8)
        scene.lanes[index, :, :5] = np.column_stack((local_midpoints, unit_vectors @ _rotation(heading), lengths))
        scene.lanes[index, :, 5:] = semantics
        scene.lane_mask[index] = True
        scene.lane_centers[index] = world_to_local(center, scene.origin)
        relative_heading = heading - scene.origin[2]
        scene.lane_directions[index] = (np.cos(relative_heading), np.sin(relative_heading))
        keys.append(key)
    return tuple(keys)


def scene_to_simpl(
    initialization: PlannerInitialization, planner_input: PlannerInput, config: VectorizerConfig = VectorizerConfig(),
) -> SceneFeatures:
    """Use only planner history, local map, static route and current light records."""
    pose = planner_input.history.ego_states[-1].rear_axle
    scene = SceneFeatures(
        actors=np.zeros((config.max_actors, HISTORY_STEPS, len(ACTOR_CHANNELS)), dtype=np.float32),
        lanes=np.zeros((config.max_lanes, LANE_STEPS, len(LANE_CHANNELS)), dtype=np.float32),
        actor_mask=np.zeros(config.max_actors, dtype=bool),
        lane_mask=np.zeros(config.max_lanes, dtype=bool),
        actor_centers=np.zeros((config.max_actors, 2), dtype=np.float32),
        actor_directions=np.zeros((config.max_actors, 2), dtype=np.float32),
        lane_centers=np.zeros((config.max_lanes, 2), dtype=np.float32),
        lane_directions=np.zeros((config.max_lanes, 2), dtype=np.float32),
        origin=np.array([pose.x, pose.y, pose.heading]), anchor_time_us=planner_input.iteration.time_us,
        config=config, actor_ids=(), lane_keys=(),
        statics=np.zeros((config.max_statics, len(STATIC_CHANNELS)), dtype=np.float32),
        static_mask=np.zeros(config.max_statics, dtype=bool),
        static_centers=np.zeros((config.max_statics, 2), dtype=np.float32),
        static_directions=np.zeros((config.max_statics, 2), dtype=np.float32),
        static_ids=(),
    )
    actor_ids = _fill_actors(scene, planner_input, config)
    static_ids = _fill_statics(scene, planner_input, config)
    lane_keys = _fill_lanes(scene, initialization, planner_input, config)
    return replace(scene, actor_ids=actor_ids, static_ids=static_ids, lane_keys=lane_keys)
