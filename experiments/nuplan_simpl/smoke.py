"""Exercise the planner-to-SIMPL chain with synthetic states and lights."""

import argparse
from dataclasses import dataclass, replace
from math import atan2, cos, pi, sin
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import torch
from shapely.geometry import LineString

from nuplan.common.actor_state.agent import Agent
from nuplan.common.actor_state.ego_state import EgoState
from nuplan.common.actor_state.oriented_box import OrientedBox
from nuplan.common.actor_state.scene_object import SceneObjectMetadata
from nuplan.common.actor_state.state_representation import StateSE2, StateVector2D, TimePoint
from nuplan.common.actor_state.static_object import StaticObject
from nuplan.common.actor_state.tracked_objects import TrackedObjects
from nuplan.common.actor_state.tracked_objects_types import TrackedObjectType
from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
from nuplan.common.maps.maps_datatypes import SemanticMapLayer, TrafficLightStatusData, TrafficLightStatusType
from nuplan.common.maps.nuplan_map.map_factory import NuPlanMapFactory
from nuplan.database.maps_db.gpkg_mapsdb import GPKGMapsDB
from nuplan.planning.simulation.history.simulation_history_buffer import SimulationHistoryBuffer
from nuplan.planning.simulation.observation.observation_type import DetectionsTracks
from nuplan.planning.simulation.planner.abstract_planner import PlannerInitialization, PlannerInput
from nuplan.planning.simulation.simulation_time_controller.simulation_iteration import SimulationIteration

from .cache import load_feature_cache, save_feature_cache
from .model import build_model, ego_predictions, pack
from .vectorizer import LANE_CHANNELS, scene_to_simpl

_ANCHOR_US = 20_000_000
_LANE = SemanticMapLayer.LANE
_CONNECTOR = SemanticMapLayer.LANE_CONNECTOR


@dataclass(frozen=True)
class _MemoryLane:
    id: str
    roadblock_id: str
    baseline_path: SimpleNamespace

    def get_roadblock_id(self):
        return self.roadblock_id


class _MemoryMap:
    def __init__(self, lanes):
        self.lanes = lanes

    def get_proximal_map_objects(self, point, radius, layers):
        return {layer: list(self.lanes.get(layer, ())) for layer in layers}


class _LocalGpkgMapsDB(GPKGMapsDB):
    def _load_map_data(self) -> None:
        """Defer vector layer loading so the smoke only needs one city on disk."""


def _memory_lane(lane_id, roadblock, points):
    path = SimpleNamespace(discrete_path=[StateSE2(x, y, 0) for x, y in points])
    return _MemoryLane(lane_id, roadblock, path)


def _make_inputs(map_api, route, connector_id, ego_pose, agent_pose, *, steps=20, with_agent=True, with_static: bool = False):
    ego_states, observations = [], []
    for step in range(-steps + 1, 1):
        time_us = _ANCHOR_US + step * 100_000
        ego_states.append(EgoState.build_from_rear_axle(
            ego_pose(step * 0.1), StateVector2D(4.0, 0.0), StateVector2D(0.0, 0.0),
            0.0, TimePoint(time_us), get_pacifica_parameters(),
        ))
        objects = []
        if with_agent and step >= -7 and step not in (-4, -3):
            pose = agent_pose(step * 0.1)
            objects.append(Agent(
                TrackedObjectType.VEHICLE, OrientedBox(pose, 4.5, 1.9, 1.6),
                StateVector2D(2.0 * cos(pose.heading), 2.0 * sin(pose.heading)),
                SceneObjectMetadata(time_us, f"detection{step:+03}", 1, "vehicle-1"),
            ))
        if with_static and step == 0:
            anchor = ego_states[-1].rear_axle
            for index, (kind, longitudinal, lateral, length, width) in enumerate((
                (TrackedObjectType.TRAFFIC_CONE, 5.0, 2.4, 0.35, 0.35),
                (TrackedObjectType.BARRIER, 8.0, 2.8, 1.5, 0.4),
            )):
                pose = StateSE2(
                    anchor.x + longitudinal * cos(anchor.heading) - lateral * sin(anchor.heading),
                    anchor.y + longitudinal * sin(anchor.heading) + lateral * cos(anchor.heading),
                    anchor.heading,
                )
                token = f"static-{index}"
                objects.append(StaticObject(
                    kind, OrientedBox(pose, length, width, 0.8), SceneObjectMetadata(time_us, token, index + 2, token),
                ))
        observations.append(DetectionsTracks(TrackedObjects(objects)))
    initialization = PlannerInitialization(list(route), ego_pose(0), map_api)
    history = SimulationHistoryBuffer.initialize_from_list(steps, ego_states, observations, sample_interval=0.1)
    lights = [TrafficLightStatusData(TrafficLightStatusType.RED, int(connector_id), _ANCHOR_US)]
    return initialization, PlannerInput(SimulationIteration(TimePoint(_ANCHOR_US), 0), history, lights)


def memory_inputs(*, steps=20, with_agent=True, lane_count=2, with_static: bool = False):
    lanes = {_LANE: [], _CONNECTOR: []}
    if lane_count >= 1:
        lanes[_CONNECTOR].append(_memory_lane("101", "route", [(1000, 2003), (1000, 2023)]))
    if lane_count >= 2:
        lanes[_LANE].append(_memory_lane("101", "cross", [(990, 2012), (1010, 2012)]))
    return _make_inputs(
        _MemoryMap(lanes), ["route"], "101", lambda t: StateSE2(1000, 2000 + t * 4, pi / 2),
        lambda t: StateSE2(994 + t * 2, 2012, 0), steps=steps, with_agent=with_agent,
        with_static=with_static,
    )


def _baseline(lane):
    return LineString([(state.x, state.y) for state in lane.baseline_path.discrete_path])


def _pose_on_line(line, progress):
    xy = line.interpolate(progress)
    start = line.interpolate(max(0, progress - 0.1))
    end = line.interpolate(min(line.length, progress + 0.1))
    return StateSE2(xy.x, xy.y, atan2(end.y - start.y, end.x - start.x))


def gpkg_inputs(map_root, map_version, map_name):
    version_file = map_root / f"{map_version}.json"
    if not version_file.is_file():
        raise FileNotFoundError(f"Missing map version metadata: {version_file}")
    db = _LocalGpkgMapsDB(map_version=map_version, map_root=str(map_root))
    gpkg_file = map_root / map_name / db.get_version(map_name) / "map.gpkg"
    if not gpkg_file.is_file():
        raise FileNotFoundError(f"Missing local GPKG: {gpkg_file}")
    map_api = NuPlanMapFactory(db).build_map_from_name(map_name)
    table = db.load_vector_layer(map_name, "lane_connectors")
    signal_ids = table.loc[table["traffic_light_stop_line_fids"].fillna("").astype(bool), "fid"]
    for connector_id in sorted(map(str, signal_ids)):
        connector = map_api.get_map_object(connector_id, _CONNECTOR)
        incoming, outgoing = connector.incoming_edges[0], connector.outgoing_edges[0]
        ego_line = _baseline(incoming)
        if ego_line.length < 15:
            continue
        connector_line = _baseline(connector)
        route = [incoming.get_roadblock_id(), connector.get_roadblock_id(), outgoing.get_roadblock_id()]
        ego_progress = ego_line.length - 3.0
        anchor = _pose_on_line(ego_line, ego_progress)
        nearby = map_api.get_proximal_map_objects(anchor.point, 30, [_CONNECTOR])[_CONNECTOR]
        for crossing in sorted(nearby, key=lambda edge: edge.id):
            if crossing.get_roadblock_id() in route:
                continue
            crossing_line = _baseline(crossing)
            if crossing_line.length < 5 or not connector_line.crosses(crossing_line):
                continue
            return _make_inputs(
                map_api, route, connector_id,
                lambda t: _pose_on_line(ego_line, ego_progress + t * 4),
                lambda t: _pose_on_line(crossing_line, crossing_line.length * 0.5 + t * 2),
                with_static=True,
            )
    raise RuntimeError(f"No suitable signalized intersection found in {map_name}")


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.inference_mode()
def run_smoke(initialization, planner_input, device, cache_dir, map_identity):
    torch.manual_seed(7)
    if device.type == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 4))
    start = perf_counter()
    scene = scene_to_simpl(initialization, planner_input)
    vectorization_ms = (perf_counter() - start) * 1000
    connector_id = str(planner_input.traffic_light_data[0].lane_connector_id)
    connector_rows = [index for index, key in enumerate(scene.lane_keys) if key[:2] == (_CONNECTOR.name, connector_id)]
    assert connector_rows, f"Signalized connector {connector_id} was not packed"
    route, red, green, valid = map(LANE_CHANNELS.index, ("is_on_route", "red", "green", "light_valid"))
    assert (scene.lanes[connector_rows][:, :, [route, red, valid]] == 1).all()
    green_record = replace(planner_input.traffic_light_data[0], status=TrafficLightStatusType.GREEN)
    green_scene = scene_to_simpl(initialization, replace(planner_input, traffic_light_data=[green_record]))
    off_route = scene_to_simpl(replace(initialization, route_roadblock_ids=[]), planner_input)
    assert scene.lane_keys == green_scene.lane_keys == off_route.lane_keys
    assert (green_scene.lanes[connector_rows][:, :, [route, green, valid]] == 1).all()
    assert (off_route.lanes[connector_rows][:, :, route] == 0).all()
    assert (scene.lanes[scene.lane_mask, 0, route] == 0).any()

    start = perf_counter()
    batch = pack([scene])
    pack_ms = (perf_counter() - start) * 1000
    model = build_model(device).eval()
    lane_inputs = []
    hook = model.lane_net.register_forward_pre_hook(lambda module, args: lane_inputs.append(args[0].detach().cpu()))
    try:
        traj, prob = ego_predictions(model, batch)
        for variant in (green_scene, off_route):
            variant_batch = pack([variant])
            variant_traj, variant_prob = ego_predictions(model, variant_batch)
            assert variant_traj.isfinite().all() and variant_prob.isfinite().all()
            torch.testing.assert_close(lane_inputs[-1], variant_batch["LANES"], rtol=0, atol=0)
        torch.testing.assert_close(lane_inputs[0], batch["LANES"], rtol=0, atol=0)
    finally:
        hook.remove()
    assert traj.shape == (1, 6, 8, 2) and prob.shape == (1, 6)
    assert traj.isfinite().all() and prob.isfinite().all()
    torch.testing.assert_close(prob.sum(dim=-1), torch.ones(1, device=device))

    model_inputs = model.pre_process(batch)
    _sync(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    iterations = 10
    start = perf_counter()
    for _ in range(iterations):
        model(model_inputs)
    _sync(device)
    forward_ms = (perf_counter() - start) * 1000 / iterations
    peak = torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else None

    if cache_dir is not None:
        path = save_feature_cache(cache_dir, scene, map_identity=map_identity)
        cached = pack([load_feature_cache(path)])
        torch.testing.assert_close(cached["ACTORS"], batch["ACTORS"], rtol=0, atol=0)
        torch.testing.assert_close(cached["LANES"], batch["LANES"], rtol=0, atol=0)
        torch.testing.assert_close(cached["STATICS"], batch["STATICS"], rtol=0, atol=0)
        print(f"cache={path}")
    print(f"map={map_identity} connector={connector_id} actors={len(scene.actor_ids)} "
          f"statics={len(scene.static_ids)} lanes={len(scene.lane_keys)}")
    print(f"actors={scene.actors.shape}, statics={scene.statics.shape}, lanes={scene.lanes.shape}, "
          f"ego_xy={tuple(traj.shape)}, modes={tuple(prob.shape)}")
    print(f"device={device} vectorization_ms={vectorization_ms:.2f} pack_ms={pack_ms:.2f} forward_mean_ms={forward_ms:.2f}")
    if peak is not None:
        print(f"cuda_peak_allocated_mib={peak:.2f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map-root", type=Path, help="nuPlan maps directory containing the version JSON")
    parser.add_argument("--map-version", default="nuplan-maps-v1.0")
    parser.add_argument("--map-name", default="us-pa-pittsburgh-hazelwood")
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.map_root:
        inputs = gpkg_inputs(args.map_root, args.map_version, args.map_name)
        map_identity = f"{args.map_version}/{args.map_name}"
    else:
        inputs = memory_inputs(with_static=True)
        map_identity = "memory-intersection/v1"
    run_smoke(*inputs, torch.device(args.device), args.cache_dir, map_identity)


if __name__ == "__main__":
    main()
