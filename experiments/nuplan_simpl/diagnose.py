"""Freeze held-out evaluation scenarios and aggregate trusted official nuPlan artifacts."""

from argparse import ArgumentParser
import json
import os
from pathlib import Path
from subprocess import run
import sys

import numpy as np

from .dataset import ANCHOR_LOG, LogWindow, file_sha256, open_log, require_split_isolation

ANCHOR_TOKEN = "69e109f6e2a85ab4"
ANCHOR_TYPE = "starting_straight_traffic_light_intersection_traversal"
JOBS = {"NR": "closed_loop_nonreactive_agents", "R": "closed_loop_reactive_agents"}
ABLATION_MODES = ("B1", "B2", "B3")
METRICS = (
    "score", "no_ego_at_fault_collisions", "drivable_area_compliance", "driving_direction_compliance",
    "ego_is_making_progress", "ego_progress_along_expert_route", "time_to_collision_within_bound",
    "speed_limit_compliance", "ego_is_comfortable",
)


def _select_candidates(mini_dir, logs, kind, duration_s, *, required_token=None):
    for log in logs:
        with open_log(mini_dir / log["db_filename"]) as db:
            tagged = db.execute("""
                WITH ranked AS (
                    SELECT token, row_number() OVER (ORDER BY name) AS n, count(*) OVER () AS total
                    FROM scene
                )
                SELECT DISTINCT lp.token, lp.timestamp
                FROM scenario_tag st JOIN lidar_pc lp ON lp.token = st.lidar_pc_token
                JOIN ranked r ON r.token = lp.scene_token
                JOIN scene s ON s.token = r.token JOIN ego_pose goal ON goal.token = s.goal_ego_pose_token
                WHERE st.type = ? AND r.n >= 3 AND r.n < r.total - 1
                ORDER BY lp.token
            """, (kind,))
            for token, ts in tagged:
                if required_token and required_token != token.hex():
                    continue
                start = ts - 3_000_000
                end = start + round(duration_s * 1e6)
                if start - 2_500_000 < log["min_ts_us"] or end > log["max_ts_us"]:
                    continue
                stamps = [r[0] for r in db.execute(
                    "SELECT timestamp FROM lidar_pc WHERE timestamp BETWEEN ? AND ? ORDER BY timestamp",
                    (start - 2_500_000, end))]
                if not stamps or max(np.diff([start - 2_500_000, *stamps, end])) > 120_000:
                    continue
                yield {"log_name": log["log_name"], "db_filename": log["db_filename"], "city": log["city"],
                       "scenario_type": kind, "scenario_token": token.hex(), "tag_time_us": ts,
                       "extraction_offset_s": -3.0, "duration_s": duration_s}


def freeze_scenarios(manifest, mini_dir, path):
    split = json.loads(manifest.read_text())
    logs = [LogWindow(**{k: row[k] for k in LogWindow.__dataclass_fields__}) for row in split["logs"]]
    assignments = {row["log_name"]: row["split"] for row in split["logs"]}
    require_split_isolation(logs, assignments)
    dev = sorted((row for row in split["logs"] if row["split"] == "dev"), key=lambda r: r["log_name"])
    if len(dev) != 13 or assignments.get(ANCHOR_LOG) != "dev":
        raise ValueError("Expected 13 isolated dev logs including the fixed anchor")
    anchor = next(_select_candidates(mini_dir, [r for r in dev if r["log_name"] == ANCHOR_LOG],
                                     ANCHOR_TYPE, 15.0, required_token=ANCHOR_TOKEN), None)
    # Devkit excludes the endpoint and logs before the final tick. Add 0.3 s
    # only for the left-turn case so the recorded closed-loop span is >= 15 s.
    left = next(_select_candidates(mini_dir, dev, "starting_left_turn", 15.3), None)
    interact = None
    occupied_logs = {s["log_name"] for s in (anchor, left) if s}
    occupied_tokens = {s["scenario_token"] for s in (anchor, left) if s}
    # Keep the requested type priority. Within each type, prefer an additional
    # log if available, then choose lexicographically by (log name, token).
    for kind in ("changing_lane", "near_multiple_vehicles", "following_lane_with_lead"):
        for subset in ([r for r in dev if r["log_name"] not in occupied_logs], dev):
            interact = next((r for r in _select_candidates(mini_dir, subset, kind, 15.0)
                             if r["scenario_token"] not in occupied_tokens), None)
            if interact is not None:
                break
        if interact is not None:
            break
    if any(case is None for case in (anchor, left, interact)):
        raise ValueError("No full held-out window for one or more required scenario types")
    frozen = {"split_manifest_sha256": file_sha256(manifest), "scenarios": [anchor, left, interact]}
    with path.open("x") as out:
        json.dump(frozen, out, indent=2)
        out.write("\n")
    return frozen


def simulate(frozen, mini_dir, checkpoint, output_prefix, modes, exp_root, manifest, expected_ablation_mode=None):
    import torch
    from .model import build_model

    if file_sha256(manifest) != frozen["split_manifest_sha256"]:
        raise ValueError("Frozen scenario list does not match the split manifest")
    dev = {r["log_name"]: r["db_filename"] for r in json.loads(manifest.read_text())["logs"] if r["split"] == "dev"}
    if any(dev.get(s["log_name"]) != s["db_filename"] for s in frozen["scenarios"]):
        raise ValueError("All evaluated cases must be in the frozen dev split")
    state = torch.load(checkpoint, map_location="cpu")  # trusted local checkpoint only
    ablation_mode = state.get("ablation_mode")
    if ablation_mode not in ABLATION_MODES or state.get("seed") != 17:
        raise ValueError("Expected a trusted B1/B2/B3 seed-17 checkpoint")
    if expected_ablation_mode is not None and ablation_mode != expected_ablation_mode:
        raise ValueError(f"Expected ablation_mode={expected_ablation_mode}, got {ablation_mode}")
    build_model(torch.device("cpu")).load_state_dict(state["model_state_dict"], strict=True)
    for mode in modes:
        job = JOBS[mode]
        # Per-case calls avoid the devkit's arbitrary tag choice for multi-tag tokens.
        for rank, case in enumerate(frozen["scenarios"], 1):
            uid = f"{output_prefix}_{mode}_{rank:02d}"
            directory = exp_root / "exp" / "simulation" / job / uid
            if directory.exists():
                raise FileExistsError(directory)
            kind, token = case["scenario_type"], case["scenario_token"]
            args = [
                sys.executable, "-m", "nuplan.planning.script.run_simulation",
                f"+simulation={job}",
                "hydra.searchpath=[pkg://nuplan.planning.script.config.common,"
                "pkg://nuplan.planning.script.experiments,pkg://experiments.nuplan_simpl.config]",
                "planner=nuplan_simpl_planner", f"planner.nuplan_simpl_planner.ablation_mode={ablation_mode}",
                f"planner.nuplan_simpl_planner.checkpoint_path='{checkpoint.resolve()}'",
                "planner.nuplan_simpl_planner.device=cpu", "scenario_builder=nuplan_mini",
                f"scenario_builder.db_files=['{mini_dir / case['db_filename']}']",
                "scenario_filter=all_scenarios", f"scenario_filter.scenario_tokens=['{token}']",
                f"scenario_filter.scenario_types=['{kind}']", "worker=sequential", "gpu=false",
                "seed=0", "exit_on_failure=true", f"experiment_uid={uid}",
            ]
            if case["duration_s"] != 15.0:
                args.append(f"scenario_builder.scenario_mapping.scenario_map.{kind}="
                            f"[{case['duration_s']},{case['extraction_offset_s']}]")
            print(json.dumps({"command": args, "checkpoint_sha256": file_sha256(checkpoint),
                              "ablation_mode": ablation_mode}), flush=True)
            run(args, check=True)


def _red_stop_line_candidates(log):
    """Geometric diagnostic, not an official red-light violation metric."""
    from shapely.geometry import LineString, Point
    from nuplan.common.maps.maps_datatypes import SemanticMapLayer

    samples = log.simulation_history.data
    bumpers = []
    for s in samples:
        ego = s.ego_state
        pose = ego.rear_axle
        length = ego.car_footprint.vehicle_parameters.front_length
        bumpers.append((pose.x + length * np.cos(pose.heading), pose.y + length * np.sin(pose.heading)))
    found = {}
    geometry = {}
    for i, (prev, cur) in enumerate(zip(samples, samples[1:])):
        sweep = LineString(bumpers[i:i + 2])
        if sweep.length <= 0:
            continue
        red = {r.lane_connector_id for r in prev.traffic_light_status or () if r.status.name == "RED"}
        red &= {r.lane_connector_id for r in cur.traffic_light_status or () if r.status.name == "RED"}
        for cid in sorted(red - found.keys()):
            if cid not in geometry:
                connector = log.simulation_history.map_api.get_map_object(str(cid), SemanticMapLayer.LANE_CONNECTOR)
                geometry[cid] = (connector.polygon, [line.polygon for line in connector.stop_lines]) if connector else None
            if geometry[cid] is None:
                continue
            polygon, stop_lines = geometry[cid]
            if (not polygon.covers(Point(*bumpers[i])) and any(sweep.intersects(line) for line in stop_lines)
                    and any(polygon.covers(Point(*xy)) for xy in bumpers[i + 1:i + 11])):
                found[cid] = {"connector_id": int(cid), "time_us": cur.ego_state.time_us}
    return list(found.values())


def _diagnose_history(log):
    from nuplan.common.actor_state.state_representation import TimePoint
    samples = log.simulation_history.data
    poses = np.array([(s.ego_state.rear_axle.x, s.ego_state.rear_axle.y, s.ego_state.rear_axle.heading)
                      for s in samples])
    times = np.array([s.ego_state.time_us for s in samples])
    expert = np.array([(pose.x, pose.y, pose.heading) for pose in
                       (log.scenario.get_ego_state_at_iteration(s.iteration.index).rear_axle for s in samples)])
    expert_sep = np.linalg.norm(poses[:, :2] - expert[:, :2], axis=-1)
    h_error = np.abs((poses[:, 2] - expert[:, 2] + np.pi) % (2 * np.pi) - np.pi)
    tracking, yaw_error = [], []
    for cur, nxt in zip(samples, samples[1:]):
        tgt = cur.trajectory.get_state_at_time(TimePoint(nxt.ego_state.time_us)).rear_axle
        actual = nxt.ego_state.rear_axle
        tracking.append(float(np.hypot(tgt.x - actual.x, tgt.y - actual.y)))
        yaw_error.append(float(abs((tgt.heading - actual.heading + np.pi) % (2 * np.pi) - np.pi)))
    return {
        "frames": len(samples), "recorded_span_s": float((times[-1] - times[0]) / 1e6),
        "rear_axle_distance_m": float(np.linalg.norm(np.diff(poses[:, :2], axis=0), axis=-1).sum()),
        "expert_xy_final_error_m": float(expert_sep[-1]), "expert_heading_final_error_rad": float(h_error[-1]),
        "tracking_next_tick_xy_mean_m": float(np.mean(tracking)),
        "tracking_next_tick_xy_p95_m": float(np.percentile(tracking, 95)),
        "tracking_next_tick_yaw_p95_rad": float(np.percentile(yaw_error, 95)),
        "fallback_count": getattr(log.planner, "fallback_count", None),
        "mode_top1_hist": getattr(log.planner, "mode_top1_hist", None),
        "red_stop_line_candidates": _red_stop_line_candidates(log),
        "red_ticks_observed": sum(any(light.status.name == "RED" for light in s.traffic_light_status or ())
                                  for s in samples),
    }


def summarize_case(directory, token, *, history=True):
    import pandas as pd
    from nuplan.planning.simulation.simulation_log import SimulationLog

    parquet, = (directory / "aggregator_metric").glob("*.parquet")
    scores = pd.read_parquet(parquet)
    rows = scores[scores["scenario"] == token]
    runner = pd.read_parquet(directory / "runner_report.parquet")
    ok = runner[(runner["scenario_name"] == token) & runner["succeeded"]]
    if len(rows) != 1 or len(ok) != 1 or len(runner) != 1:
        raise ValueError(f"Official per-case score or success row missing/ambiguous: {directory}")
    row = rows.iloc[0]
    simulation_log, = (directory / "simulation_log").rglob(f"{token}.msgpack.xz")
    result = {k: float(row[k]) for k in METRICS}
    if history:
        log = SimulationLog.load_data(simulation_log)
        result.update(_diagnose_history(log))
    return {"log_name": row["log_name"], "scenario_type": row["scenario_type"], "scenario_token": token, **result,
            "parquet": str(parquet), "simulation_log": str(simulation_log), "run_dir": str(directory)}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "simulate", "summarize"))
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--scenarios", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--ablation-mode", choices=ABLATION_MODES)
    parser.add_argument("--uid-prefix")
    parser.add_argument("--modes", nargs="+", choices=tuple(JOBS), default=list(JOBS))
    parser.add_argument("--summary", type=Path)
    args = parser.parse_args()
    mini_dir = Path(os.environ["NUPLAN_DATA_ROOT"]) / "nuplan-v1.1/splits/mini"
    root = Path(os.environ["NUPLAN_EXP_ROOT"])
    if args.action == "freeze":
        print(json.dumps(freeze_scenarios(args.manifest, mini_dir, args.scenarios), indent=2))
        return
    if not args.uid_prefix:
        parser.error("--uid-prefix required for simulate/summarize")
    frozen = json.loads(args.scenarios.read_text())
    if args.action == "simulate":
        if not args.checkpoint:
            parser.error("--checkpoint required for simulate")
        simulate(frozen, mini_dir, args.checkpoint, args.uid_prefix, args.modes, root, args.manifest,
                 expected_ablation_mode=args.ablation_mode)
    else:
        if not args.summary:
            parser.error("--summary required for summarize")
        rows = []
        for mode in args.modes:
            for i, case in enumerate(frozen["scenarios"], 1):
                directory = root / "exp" / "simulation" / JOBS[mode] / f"{args.uid_prefix}_{mode}_{i:02d}"
                row = summarize_case(directory, case["scenario_token"])
                if (row["log_name"], row["scenario_type"]) != (case["log_name"], case["scenario_type"]):
                    raise ValueError(f"Unexpected log/type for {directory}")
                if case["scenario_type"] == "starting_left_turn" and row["recorded_span_s"] < 15:
                    raise ValueError(f"Left-turn log recorded less than 15 seconds: {directory}")
                rows.append({"mode": mode, **row})
        with args.summary.open("x") as out:
            json.dump(rows, out, indent=2, allow_nan=False)
            out.write("\n")


if __name__ == "__main__":
    main()
