from dataclasses import replace

import numpy as np
import pytest
import torch

from nuplan.common.actor_state.agent import Agent
from nuplan.common.actor_state.state_representation import StateVector2D
from nuplan.common.actor_state.tracked_objects import TrackedObjects
from nuplan.common.maps.maps_datatypes import TrafficLightStatusType
from nuplan.planning.simulation.history.simulation_history_buffer import SimulationHistoryBuffer
from nuplan.planning.simulation.observation.observation_type import DetectionsTracks

from experiments.nuplan_simpl.cache import load_feature_cache, save_feature_cache
from experiments.nuplan_simpl.model import build_model, ego_predictions, pack, scene_rpe
from experiments.nuplan_simpl.smoke import memory_inputs
from experiments.nuplan_simpl.vectorizer import (
    ACTOR_CHANNELS, LANE_CHANNELS, VectorizerConfig, local_to_world, scene_to_simpl, world_to_local,
)


def test_masked_displacement_and_coordinate_units():
    scene = scene_to_simpl(*memory_inputs())
    assert scene.actor_ids == ("ego", "vehicle-1")
    assert scene.actors.shape == (32, 20, len(ACTOR_CHANNELS))
    assert scene.lanes.shape == (128, 10, len(LANE_CHANNELS))
    assert scene.actor_mask.sum() == scene.lane_mask.sum() == 2
    observed, step, vx = map(ACTOR_CHANNELS.index, ("observed", "step_valid", "vx"))
    np.testing.assert_array_equal(scene.actors[1, :, observed], [0] * 12 + [1] * 3 + [0] * 2 + [1] * 3)
    for index in (12, 17):
        np.testing.assert_array_equal(scene.actors[1, index, :2], [0, 0])
        assert scene.actors[1, index, step] == 0
        assert scene.actors[1, index, vx] == 2.0  # native observation, independent of differencing
    np.testing.assert_allclose(scene.actors[1, 18, :2], [0.2, 0.0], atol=1e-6)
    np.testing.assert_allclose(scene.actors[0, -1, :4], [0.4, 0.0, 4.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(scene.actor_centers[:2], [[0, 0], [12, 6]], atol=1e-6)
    world = np.array([[994.0, 2012.0], [998.0, 1991.0]])
    np.testing.assert_allclose(local_to_world(world_to_local(world, scene.origin), scene.origin), world, atol=1e-10)


def test_duplicate_track_token_uses_deterministic_detection():
    init, planner_input = memory_inputs(steps=1)
    states, observations = planner_input.history.ego_states, planner_input.history.observations
    existing = next(iter(observations[-1].tracked_objects))
    duplicate = Agent(
        existing.tracked_object_type, existing.box, StateVector2D(20.0, 0.0),
        replace(existing.metadata, token="z-duplicate"),
    )
    for order in ([existing, duplicate], [duplicate, existing]):
        history = SimulationHistoryBuffer.initialize_from_list(1, states, [DetectionsTracks(TrackedObjects(order))])
        scene = scene_to_simpl(init, replace(planner_input, history=history))
        assert scene.actor_ids == ("ego", "vehicle-1")
        assert scene.actors[1, -1, ACTOR_CHANNELS.index("vx")] == 2.0


def test_velocity_fallback_does_not_cross_occlusion():
    init, planner_input = memory_inputs()
    observations = []
    for frame in planner_input.history.observations:
        objects = [
            Agent(obj.tracked_object_type, obj.box, StateVector2D(np.nan, np.nan), obj.metadata)
            for obj in frame.tracked_objects
        ]
        observations.append(DetectionsTracks(TrackedObjects(objects)))
    history = SimulationHistoryBuffer.initialize_from_list(20, planner_input.history.ego_states, observations)
    scene = scene_to_simpl(init, replace(planner_input, history=history))
    channels = [ACTOR_CHANNELS.index(field) for field in ("vx", "velocity_valid")]
    np.testing.assert_array_equal(scene.actors[1, 17, channels], [0, 0])
    np.testing.assert_allclose(scene.actors[1, 18, channels], [2, 1], atol=1e-6)


@pytest.mark.parametrize("status", [TrafficLightStatusType.GREEN, TrafficLightStatusType.YELLOW, TrafficLightStatusType.UNKNOWN])
def test_route_and_light_channels(status):
    init, planner_input = memory_inputs()
    baseline = scene_to_simpl(init, planner_input)
    record = replace(planner_input.traffic_light_data[0], status=status)
    scene = scene_to_simpl(init, replace(planner_input, traffic_light_data=[record]))
    stale = scene_to_simpl(init, replace(planner_input, traffic_light_data=[replace(record, timestamp=record.timestamp - 1)]))
    missing = scene_to_simpl(init, replace(planner_input, traffic_light_data=None))
    off_route = scene_to_simpl(replace(init, route_roadblock_ids=[]), planner_input)
    assert baseline.lane_keys == scene.lane_keys == stale.lane_keys == missing.lane_keys == off_route.lane_keys
    connector = baseline.lane_keys.index(("LANE_CONNECTOR", "101", 0))
    lane = baseline.lane_keys.index(("LANE", "101", 0))
    c = LANE_CHANNELS.index
    assert (scene.lanes[connector, :, [c(status.name.lower()), c("light_valid"), c("is_on_route")]] == 1).all()
    assert (scene.lanes[lane, :, c("unknown")] == 1).all()
    assert (scene.lanes[lane, :, c("light_valid")] == 0).all()
    assert (off_route.lanes[connector, :, c("is_on_route")] == 0).all()
    assert (missing.lanes[connector, :, c("unknown")] == 1).all()
    assert (missing.lanes[connector, :, c("light_valid")] == 0).all()
    np.testing.assert_array_equal(scene.lanes[:, :, :8], baseline.lanes[:, :, :8])
    np.testing.assert_array_equal(stale.lanes, missing.lanes)
    np.testing.assert_array_equal(np.delete(off_route.lanes, c("is_on_route"), -1), np.delete(baseline.lanes, c("is_on_route"), -1))
    np.testing.assert_allclose(scene.lanes[connector, :, c("length")], np.full(10, 2.0), atol=1e-6)


def test_rpe_units_and_permutation():
    positions = torch.tensor([[0.0, 0.0], [3.0, 4.0], [-2.0, 0.0]])
    directions = torch.tensor([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]])
    expected = scene_rpe(positions, directions)
    torch.testing.assert_close(expected[:, 0, 1], torch.tensor([0.0, -1.0, 0.8, -0.6, 0.1]))
    torch.testing.assert_close(expected[:, 0, 0], torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0]))
    permutation = torch.tensor([2, 0, 1])
    actual = scene_rpe(positions[permutation], directions[permutation])
    torch.testing.assert_close(actual, expected[:, permutation][:, :, permutation])


def test_pack_and_forward_on_short_history_and_singletons():
    short, single = [scene_to_simpl(*memory_inputs(steps=2, with_agent=False, lane_count=count)) for count in (0, 1)]
    full = scene_to_simpl(*memory_inputs())
    for scene in (short, single):
        observed = scene.actors[0, :, ACTOR_CHANNELS.index("observed")]
        np.testing.assert_array_equal(observed, [0] * 18 + [1, 1])

    device = torch.device("cpu")
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(min(previous_threads, 4))
    try:
        model = build_model(device).eval()
        for scenes in ([short], [single], [short, full, single]):
            batch = pack(scenes)
            with torch.inference_mode():
                trajectory, confidence = ego_predictions(model, batch)
            assert trajectory.shape == (len(scenes), 6, 8, 2)
            assert trajectory.isfinite().all() and confidence.isfinite().all()
            torch.testing.assert_close(confidence.sum(-1), torch.ones(len(scenes)))
        assert batch["ACTORS"].shape == (4, len(ACTOR_CHANNELS), 20)
        assert batch["LANES"].shape == (3, 10, len(LANE_CHANNELS))
        assert [ids.tolist() for ids in batch["ACTOR_IDCS"]] == [[0], [1, 2], [3]]
        assert [ids.tolist() for ids in batch["LANE_IDCS"]] == [[], [0, 1], [2]]
        assert [row["scene"].shape for row in batch["RPE"]] == [(5, 1, 1), (5, 4, 4), (5, 2, 2)]
    finally:
        torch.set_num_threads(previous_threads)


def test_cache_roundtrip_and_semantic_invalidation(tmp_path):
    init, planner_input = memory_inputs()
    scene = scene_to_simpl(init, planner_input)
    record = replace(planner_input.traffic_light_data[0], status=TrafficLightStatusType.GREEN)
    light = scene_to_simpl(init, replace(planner_input, traffic_light_data=[record]))
    route = scene_to_simpl(replace(init, route_roadblock_ids=[]), planner_input)
    different_config = scene_to_simpl(init, planner_input, VectorizerConfig(radius_m=99))
    paths = [save_feature_cache(tmp_path, variant, map_identity="synthetic/v1") for variant in (scene, light, route, different_config)]
    assert len(set(paths)) == 4
    assert save_feature_cache(tmp_path, scene, map_identity="synthetic/v1") == paths[0]
    assert save_feature_cache(tmp_path, scene, map_identity="synthetic/v2") not in paths
    automatic = load_feature_cache(paths[0])
    assert automatic.actor_ids == scene.actor_ids and automatic.lane_keys == scene.lane_keys
    assert automatic.anchor_time_us == scene.anchor_time_us and automatic.config == scene.config
    original, loaded = pack([scene]), pack([automatic])
    for key in ("ACTORS", "LANES"):
        torch.testing.assert_close(original[key], loaded[key], rtol=0, atol=0)
    torch.testing.assert_close(original["RPE"][0]["scene"], loaded["RPE"][0]["scene"], rtol=0, atol=0)
