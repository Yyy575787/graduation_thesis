from dataclasses import replace

import numpy as np
import pytest
import torch

from nuplan.common.actor_state.agent import Agent
from nuplan.common.actor_state.oriented_box import OrientedBox
from nuplan.common.actor_state.scene_object import SceneObjectMetadata
from nuplan.common.actor_state.state_representation import StateSE2, StateVector2D
from nuplan.common.actor_state.static_object import StaticObject
from nuplan.common.actor_state.tracked_objects import TrackedObjects
from nuplan.common.actor_state.tracked_objects_types import AGENT_TYPES, STATIC_OBJECT_TYPES
from nuplan.common.maps.maps_datatypes import TrafficLightStatusType
from nuplan.planning.simulation.history.simulation_history_buffer import SimulationHistoryBuffer
from nuplan.planning.simulation.observation.observation_type import DetectionsTracks

from experiments.nuplan_simpl.cache import load_feature_cache, save_feature_cache
from experiments.nuplan_simpl.model import NuPlanSimpl, build_model, ego_predictions, pack, scene_rpe
from experiments.nuplan_simpl.smoke import memory_inputs
from experiments.nuplan_simpl.vectorizer import (
    ACTOR_CHANNELS, ACTOR_TYPES, LANE_CHANNELS, STATIC_CHANNELS, STATIC_TYPES,
    VectorizerConfig, local_to_world, scene_to_simpl, world_to_local,
)


def test_masked_displacement_and_coordinate_units():
    assert set(ACTOR_TYPES) == AGENT_TYPES
    assert set(STATIC_TYPES) == STATIC_OBJECT_TYPES
    assert (len(ACTOR_CHANNELS), len(STATIC_CHANNELS), len(LANE_CHANNELS)) == (15, 6, 13)
    assert ACTOR_CHANNELS[8:] == ("vehicle", "pedestrian", "bicycle", "ego", "observed", "step_valid", "velocity_valid")
    assert STATIC_CHANNELS == ("length", "width", "traffic_cone", "barrier", "czone_sign", "generic_object")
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
    torch.testing.assert_close(expected[:, 0, 1].contiguous(), torch.tensor([0.0, -1.0, 0.8, -0.6, 0.1]))
    torch.testing.assert_close(expected[:, 0, 0].contiguous(), torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0]))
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
        assert batch["STATICS"].shape == (0, 6)
        assert [ids.tolist() for ids in batch["ACTOR_IDCS"]] == [[0], [1, 2], [3]]
        assert [ids.tolist() for ids in batch["LANE_IDCS"]] == [[], [0, 1], [2]]
        assert [ids.tolist() for ids in batch["STATIC_IDCS"]] == [[], [], []]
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
    for key in ("ACTORS", "LANES", "STATICS"):
        torch.testing.assert_close(original[key], loaded[key], rtol=0, atol=0)
    torch.testing.assert_close(original["RPE"][0]["scene"], loaded["RPE"][0]["scene"], rtol=0, atol=0)


def test_static_obstacles_do_not_crowd_out_dynamic_actors():
    init, planner_input = memory_inputs(steps=2, with_agent=False)
    states = planner_input.history.ego_states
    anchor = states[-1].rear_axle
    now = states[-1].time_us
    statics = [
        StaticObject(
            STATIC_TYPES[i % 4], OrientedBox(StateSE2(anchor.x, anchor.y + 3 + 0.7 * i, 0), 1.5, 0.4, 1.0),
            SceneObjectMetadata(now, f"detection-{i}", i, None if i == 0 else f"static-{i}"),
        )
        for i in range(10)
    ]
    far_vehicle = Agent(
        ACTOR_TYPES[0], OrientedBox(StateSE2(anchor.x, anchor.y + 40, anchor.heading), 4.5, 1.9, 1.6),
        StateVector2D(0, 0), SceneObjectMetadata(now, "current-vehicle", 10, "far-vehicle"),
    )
    # Even a past static detection sharing the current vehicle's track key must not fill its history.
    past_static = StaticObject(
        STATIC_TYPES[0], statics[0].box, SceneObjectMetadata(states[0].time_us, "past-static", 10, "far-vehicle"),
    )
    history = SimulationHistoryBuffer.initialize_from_list(2, states, [
        DetectionsTracks(TrackedObjects([past_static])),
        DetectionsTracks(TrackedObjects([far_vehicle, *reversed(statics)])),
    ])
    scene = scene_to_simpl(init, replace(planner_input, history=history), VectorizerConfig(max_actors=3, max_statics=4))
    assert scene.actor_ids == ("ego", "far-vehicle")
    assert scene.actor_mask.sum() == 2
    np.testing.assert_array_equal(scene.actors[1, :-1], 0)
    assert scene.actors[1, -1, ACTOR_CHANNELS.index("step_valid")] == 0
    assert scene.static_mask.sum() == 4
    assert scene.static_ids == ("detection:detection-0", "static-1", "static-2", "static-3")
    np.testing.assert_allclose(scene.statics[:, :2], np.tile([1.5, 0.4], (4, 1)))
    np.testing.assert_array_equal(scene.statics[:, 2:], np.eye(4))
    np.testing.assert_allclose(scene.static_centers[:, 0], 3 + 0.7 * np.arange(4), atol=1e-6)
    np.testing.assert_allclose(scene.static_directions, np.tile([0, -1], (4, 1)), atol=1e-6)
    with pytest.raises(ValueError, match="max_statics"):
        VectorizerConfig(max_statics=-1)


def test_static_encoder_fusion_and_cache_roundtrip(tmp_path):
    no_static = scene_to_simpl(*memory_inputs())
    inputs = memory_inputs(with_static=True)
    one_static = scene_to_simpl(*inputs, config=VectorizerConfig(max_statics=1))
    two_statics = scene_to_simpl(*inputs)
    batch = pack([no_static, one_static, two_statics])
    assert batch["STATICS"].shape == (3, 6)
    assert [ids.tolist() for ids in batch["STATIC_IDCS"]] == [[], [0], [1, 2]]
    assert [rpe["scene"].shape for rpe in batch["RPE"]] == [(5, 4, 4), (5, 5, 5), (5, 6, 6)]
    torch.testing.assert_close(
        batch["RPE"][0]["scene"], batch["RPE"][2]["scene"][:, :4, :4].contiguous(), rtol=0, atol=0,
    )
    centers = np.concatenate((two_statics.actor_centers[:2], two_statics.lane_centers[:2], two_statics.static_centers[:2]))
    np.testing.assert_allclose(batch["RPE"][2]["scene"][4, 0, 4:].numpy(), np.linalg.norm(centers[4:], axis=-1) * 0.02)

    device = torch.device("cpu")
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(min(previous_threads, 4))
    try:
        with torch.random.fork_rng(devices=[]), torch.inference_mode():
            torch.manual_seed(7)
            model = build_model(device).eval()
            assert isinstance(model, NuPlanSimpl)
            assert model.static_net(torch.empty((0, 6))).shape == (0, 128)
            raw = model(model.pre_process(batch))
            assert [reg.shape for reg in raw[1]] == [(2, 6, 8, 2)] * 3  # Dynamic actors only.
            predictions = model.post_process(raw)
            traj, prob = predictions["traj_pred"], predictions["prob_pred"]
            assert traj.shape == (3, 6, 8, 2) and prob.shape == (3, 6)
            assert traj.isfinite().all() and prob.isfinite().all()
            torch.testing.assert_close(prob.sum(-1), torch.ones(3))
            assert (traj[0] - traj[2]).abs().max() > 1e-5
            # Without static keys, a compatible two-stream packed scene takes the same path.
            empty = pack([no_static])
            empty_traj, empty_prob = ego_predictions(model, empty)
            del empty["STATICS"], empty["STATIC_IDCS"]
            old_traj, old_prob = ego_predictions(model, empty)
            torch.testing.assert_close(old_traj, empty_traj, rtol=0, atol=0)
            torch.testing.assert_close(old_prob, empty_prob, rtol=0, atol=0)
    finally:
        torch.set_num_threads(previous_threads)

    path = save_feature_cache(tmp_path, two_statics, map_identity="synthetic/v1")
    assert path != save_feature_cache(tmp_path, no_static, map_identity="synthetic/v1")
    restored = load_feature_cache(path)
    assert restored.static_ids == two_statics.static_ids
    for key in ("statics", "static_mask", "static_centers", "static_directions"):
        np.testing.assert_array_equal(getattr(restored, key), getattr(two_statics, key))
    cached = pack([restored])
    torch.testing.assert_close(cached["STATICS"], batch["STATICS"][1:], rtol=0, atol=0)
    torch.testing.assert_close(cached["RPE"][0]["scene"], batch["RPE"][2]["scene"], rtol=0, atol=0)

    legacy = tmp_path / "legacy.npz"
    np.savez(legacy, metadata=np.array('{"schema_version":1}'))
    with pytest.raises(ValueError, match="Unsupported feature schema"):
        load_feature_cache(legacy)
