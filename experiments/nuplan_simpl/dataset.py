"""Read-only mini log splitting and supervised SIMPL NPZ extraction."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from dataclasses import asdict, dataclass
from hashlib import sha256
from itertools import combinations, groupby
import json
from multiprocessing import get_context
import os
from pathlib import Path
from random import Random
import sqlite3
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np
from pyquaternion import Quaternion
from nuplan.common.actor_state.ego_state import EgoState
from nuplan.common.actor_state.state_representation import StateSE2, StateVector2D, TimePoint
from nuplan.common.actor_state.tracked_objects import TrackedObjects
from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
from nuplan.common.maps.maps_datatypes import SemanticMapLayer, TrafficLightStatusData, TrafficLightStatusType
from nuplan.common.maps.nuplan_map.map_factory import get_maps_api
from nuplan.database.nuplan_db.nuplan_scenario_queries import _parse_tracked_object_row
from nuplan.planning.simulation.history.simulation_history_buffer import SimulationHistoryBuffer
from nuplan.planning.simulation.observation.observation_type import DetectionsTracks
from nuplan.planning.simulation.planner.abstract_planner import PlannerInitialization, PlannerInput
from nuplan.planning.simulation.simulation_time_controller.simulation_iteration import SimulationIteration

from .cache import _ARRAY_FIELDS, _converter_hash, _decode_feature_archive, _metadata
from .vectorizer import HISTORY_STEPS, HISTORY_STEP_US, SceneFeatures, scene_to_simpl, world_to_local

ANCHOR_LOG = "2021.05.12.22.00.38_veh-35_01008_01518"
HISTORY_US = (HISTORY_STEPS - 1) * HISTORY_STEP_US
GT_OFFSETS_US = np.arange(1, 9, dtype=np.int64) * 500_000
TRAINING_SCHEMA_VERSION = 1  # independent of the backwards-compatible feature cache schema


def file_sha256(path):
    # Python 3.9 (simulation environment) also imports this module for scene selection.
    digest = sha256()
    with open(path, "rb") as stream:
        for data in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(data)
    return digest.hexdigest()


def open_log(path):
    return closing(sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True))


@dataclass(frozen=True)
class LogWindow:
    log_name: str
    city: str
    vehicle_name: str
    min_ts_us: int
    max_ts_us: int
    db_filename: str = ""


def scan_logs(mini_dir):
    logs = []
    for file in sorted(Path(mini_dir).glob("*.db")):
        with open_log(file) as db:
            (name, city, vehicle), = db.execute("SELECT logfile, map_version, vehicle_name FROM log")
            lo, hi = db.execute("SELECT min(timestamp), max(timestamp) FROM lidar_pc").fetchone()
        if name != file.stem or not city or not vehicle or lo is None or hi <= lo:
            raise ValueError(f"Invalid log metadata: {file}")
        logs.append(LogWindow(name, city.replace(".gpkg", ""), vehicle, lo, hi, file.name))
    return logs


def overlapping_logs(logs):
    """Pairs of same-vehicle logs with closed, expanded intervals that intersect."""
    return [(a.log_name, b.log_name) for a, b in combinations(logs, 2)
            if a.vehicle_name == b.vehicle_name
            and max(a.min_ts_us, b.min_ts_us) - 2_000_000 <= min(a.max_ts_us, b.max_ts_us) + 4_000_000]


def audit_cross_split(logs, split):
    return [(a, b) for a, b in overlapping_logs(logs) if split[a] != split[b]]


def require_split_isolation(logs, split):
    overlaps = audit_cross_split(logs, split)
    if overlaps:
        raise ValueError(f"Cross-split expanded timestamp overlap: {overlaps}")


def stratified_split(logs, *, seed=17, anchor_log=ANCHOR_LOG, dev_count=13):
    """Seeded component assignment, exact dev total and closest feasible city proportions."""
    cities = sorted({log.city for log in logs})
    by_name = {log.log_name: log for log in logs}
    if len(by_name) != len(logs) or anchor_log not in by_name:
        raise ValueError("Logs must be unique and include the mandatory dev anchor")
    groups = {name: {name} for name in by_name}
    for a, b in overlapping_logs(sorted(logs, key=lambda log: log.log_name)):
        merged = groups[a] | groups[b]
        for name in merged:
            groups[name] = merged
    components = sorted({tuple(sorted(group)) for group in groups.values()})
    Random(seed).shuffle(components)
    totals = tuple(sum(log.city == city for log in logs) for city in cities)

    def counts(group):
        return tuple(sum(by_name[name].city == city for name in group) for city in cities)

    forced = tuple(sorted(groups[anchor_log]))
    states = {counts(forced): forced}
    for component in components:
        if component == forced:
            continue
        delta = counts(component)
        for state, members in list(states.items()):
            target = tuple(a + b for a, b in zip(state, delta))
            if sum(target) <= dev_count and all(a < b for a, b in zip(target, totals)):
                states.setdefault(target, members + component)
    viable = [s for s in states if sum(s) == dev_count and all(0 < a < b for a, b in zip(s, totals))]
    if not viable:
        raise ValueError("No isolated split with the requested total and both-side city coverage")
    target = min(viable, key=lambda state: sum((a - b * dev_count / len(logs))**2 for a, b in zip(state, totals)))
    dev = set(states[target])
    split = {name: "dev" if name in dev else "train" for name in by_name}
    require_split_isolation(logs, split)
    return split


def future_ego_gt(times_us, poses, anchor_time_us, origin):
    """Nearest lidar timestamp (earlier on ties), using only finite rear-axle poses."""
    times = np.asarray(times_us, dtype=np.int64)
    targets = anchor_time_us + GT_OFFSETS_US
    right = np.searchsorted(times, targets).clip(max=len(times) - 1)
    left = (right - 1).clip(min=0)
    index = np.where(abs(times[left] - targets) <= abs(times[right] - targets), left, right)
    matched = poses[index]
    valid = (abs(times[index] - targets) <= 50_000) & np.isfinite(matched).all(axis=-1)
    xy, heading = np.zeros((8, 2), np.float32), np.zeros(8, np.float32)
    xy[valid] = world_to_local(matched[valid, :2], origin)
    heading[valid] = (matched[valid, 2] - origin[2] + np.pi) % (2 * np.pi) - np.pi
    return xy, heading, valid


@dataclass(frozen=True)
class SimplSample:
    scene: SceneFeatures
    ego_gt_xy: np.ndarray
    ego_gt_heading: np.ndarray
    ego_gt_valid: np.ndarray


def save_sample(path, sample, *, map_identity, log_name, lidarpc_token):
    path = Path(path)
    metadata = {**_metadata(sample.scene, map_identity), "training_schema_version": TRAINING_SCHEMA_VERSION,
                "log_name": log_name, "lidarpc_token": lidarpc_token}
    with NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as tmp:
        try:
            np.savez_compressed(tmp, metadata=np.array(json.dumps(metadata, sort_keys=True)),
                                ego_gt_xy=sample.ego_gt_xy, ego_gt_heading=sample.ego_gt_heading,
                                ego_gt_valid=sample.ego_gt_valid,
                                **{name: getattr(sample.scene, name) for name in _ARRAY_FIELDS})
            tmp.flush()
            Path(tmp.name).replace(path)
        finally:
            Path(tmp.name).unlink(missing_ok=True)


def load_sample(path, *, expected_log=None):
    with np.load(path, allow_pickle=False) as data:
        metadata = json.loads(data["metadata"].item())
        if metadata.get("training_schema_version") != TRAINING_SCHEMA_VERSION:
            raise ValueError(f"Unsupported training schema: {path}")
        if metadata.get("converter_hash") != _converter_hash():
            raise ValueError(f"Training cache uses another vectorizer revision: {path}")
        if expected_log is not None and metadata.get("log_name") != expected_log:
            raise ValueError(f"NPZ log identity does not match its split directory: {path}")
        stem = f'{metadata["anchor_time_us"]}_{metadata["lidarpc_token"]}'
        if Path(path).stem != stem:
            raise ValueError(f"NPZ identity does not match its filename: {path}")
        scene = _decode_feature_archive(data, metadata, path)
        xy, heading, valid = (data[key] for key in ("ego_gt_xy", "ego_gt_heading", "ego_gt_valid"))
    if (xy.shape, heading.shape, valid.shape) != ((8, 2), (8,), (8,)) or (
            xy.dtype, heading.dtype, valid.dtype) != (np.float32, np.float32, np.bool_):
        raise ValueError(f"Invalid supervision shape or dtype: {path}")
    return SimplSample(scene, xy, heading, valid)


def _subsample_paths(paths, max_samples):
    """Allocate by exact integer proportional deficits, then spread over time within each log."""
    if max_samples is None or max_samples >= len(paths):
        return paths
    groups = [list(group) for _, group in groupby(paths, key=lambda p: p.parent)]
    if max_samples < len(groups):
        raise ValueError(f"Sample budget {max_samples} cannot cover {len(groups)} nonempty logs")
    sizes = [len(group) for group in groups]
    total = len(paths)
    quotas = [max(1, max_samples * n // total) for n in sizes]
    deficit = [max_samples * n - q * total for n, q in zip(sizes, quotas)]
    while sum(quotas) > max_samples:
        i = min((i for i, q in enumerate(quotas) if q > 1), key=deficit.__getitem__)
        quotas[i] -= 1
        deficit[i] += total
    while sum(quotas) < max_samples:
        i = max((i for i, q in enumerate(quotas) if q < sizes[i]), key=deficit.__getitem__)
        quotas[i] += 1
        deficit[i] -= total
    selected = []
    for paths_in_log, q in zip(groups, quotas):
        n = len(paths_in_log)
        # Integer linspace is injective when 1 < q <= n; for a singleton use the midpoint.
        indices = [n // 2] if q == 1 else (j * (n - 1) // (q - 1) for j in range(q))
        selected.extend(paths_in_log[i] for i in indices)
    return selected


class MiniSimplDataset:
    """Index only frozen manifest logs; fail closed on extra/missing cached samples."""

    def __init__(self, root, split, max_samples=None):
        if split not in ("train", "dev"):
            raise ValueError("Expected split 'train' or 'dev'")
        root = Path(root)
        manifest = json.loads((root / "split_manifest.json").read_text())
        windows = [LogWindow(**{key: row[key] for key in LogWindow.__dataclass_fields__}) for row in manifest["logs"]]
        assignments = {row["log_name"]: row["split"] for row in manifest["logs"]}
        require_split_isolation(windows, assignments)
        if assignments.get(ANCHOR_LOG) != "dev":
            raise ValueError("The mandatory B1 held-out log is not in dev")
        counts = {row["log_name"]: row["sample_count"] for row in manifest["logs"] if row["split"] == split}
        cached = sorted((root / split).glob("*/*.npz"))
        by_log = Counter(path.parent.name for path in cached)
        if by_log != Counter({name: n for name, n in counts.items() if n}):
            raise ValueError(f"Cached {split} sample counts disagree with the manifest")
        if max_samples is not None and max_samples < 1:
            raise ValueError("max_samples must be positive or None")
        # Preserve historical full-list order (the fixed overfit draw depends on it).
        # The cache's real microsecond stems have fixed width; explicitly sort numerically for subsampling.
        if max_samples is not None and max_samples < len(cached):
            cached.sort(key=lambda p: (p.parent, int(p.name.split("_", 1)[0]), p.name))
        self.paths = _subsample_paths(cached, max_samples)
        self.paths_sha256 = sha256("".join(f"{p.relative_to(root).as_posix()}\n" for p in self.paths)
                                   .encode("utf-8")).hexdigest()
        self.num_logs = len({p.parent for p in self.paths})
        if not self.paths:
            raise ValueError(f"No {split} samples")

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        path = self.paths[index]
        return load_sample(path, expected_log=path.parent.name)


def collate_simpl_samples(samples):
    import torch
    from .model import pack
    return {**pack([s.scene for s in samples]),
            "EGO_GT_XY": torch.from_numpy(np.stack([s.ego_gt_xy for s in samples])),
            "EGO_GT_HEADING": torch.from_numpy(np.stack([s.ego_gt_heading for s in samples])),
            "EGO_GT_VALID": torch.from_numpy(np.stack([s.ego_gt_valid for s in samples]))}


def _pose(row):
    if any(value is None for value in row) or not np.isfinite(row).all() or not np.any(row[2:]):
        return np.full(3, np.nan)
    x, y, qw, qx, qy, qz = row
    return (x, y, Quaternion(qw, qx, qy, qz).yaw_pitch_roll[0])


def _frame_plan(db, stride_us):
    frames = db.execute("""
        SELECT lp.token, lp.timestamp, ep.x, ep.y, ep.qw, ep.qx, ep.qy, ep.qz,
               ep.vx, ep.vy, ep.acceleration_x, ep.acceleration_y, s.roadblock_ids, s.goal_ego_pose_token
        FROM lidar_pc lp LEFT JOIN ego_pose ep ON ep.token = lp.ego_pose_token
        LEFT JOIN scene s ON s.token = lp.scene_token ORDER BY lp.timestamp, lp.token
    """).fetchall()
    times = np.array([f[1] for f in frames], np.int64)
    poses = np.array([_pose(r[2:8]) for r in frames])
    if np.any(np.diff(times) <= 0):
        raise ValueError("Expected unique and strictly increasing lidar_pc timestamps")
    stats = Counter(boundary_history=0, boundary_future=0, invalid_scene_or_ego=0, filtered_missing_gt=0)
    planned = []
    indices = np.searchsorted(times, np.arange(times[0], times[-1] + 1, stride_us))
    for i in np.unique(indices):
        t = times[i]
        if t - times[0] < HISTORY_US:
            stats["boundary_history"] += 1
        elif times[-1] - t < GT_OFFSETS_US[-1]:
            stats["boundary_future"] += 1
        elif not (frames[i][12] or "").split() or not np.isfinite(poses[i]).all():
            stats["invalid_scene_or_ego"] += 1
        else:
            gt = future_ego_gt(times, poses, t, poses[i])
            if gt[-1].all():
                planned.append((i, gt))
            else:
                stats["filtered_missing_gt"] += 1
    return frames, times, poses, planned, dict(stats)


def _observations(db, tokens):
    boxes = defaultdict(list)
    placeholders = ",".join("?" for _ in tokens)
    for row in db.execute(f"""
        SELECT c.name AS category_name, lb.*, lp.timestamp
        FROM lidar_box lb JOIN track t ON t.token = lb.track_token
        JOIN category c ON c.token = t.category_token JOIN lidar_pc lp ON lp.token = lb.lidar_pc_token
        WHERE lb.lidar_pc_token IN ({placeholders})
        ORDER BY lb.lidar_pc_token, lb.token
    """, tokens):
        boxes[row["lidar_pc_token"]].append(_parse_tracked_object_row(row))
    return {token: DetectionsTracks(TrackedObjects(boxes[token])) for token in tokens}


_MAPS = {}


def _extract_log(task):
    log, split, mini_dir, root, map_version, stride_us = task
    db_file = mini_dir / log.db_filename
    target = root / split / log.log_name
    target.mkdir(parents=True, exist_ok=False)
    with open_log(db_file) as db:
        frames, times, poses, planned, stats = _frame_plan(db, stride_us)
        db.row_factory = sqlite3.Row
        vehicle = get_pacifica_parameters()
        goals = {}
        for start in range(0, len(planned), 24):
            block = planned[start:start + 24]
            # Preserve exactly the vectorizer's causal latest-frame sampling at 10 Hz.
            histories = [np.unique(np.r_[
                np.searchsorted(times, times[i] - np.arange(HISTORY_STEPS - 1, -1, -1) * HISTORY_STEP_US,
                                side="right") - 1, i]) for i, _ in block]
            needed = sorted({j for indices in histories for j in indices if j >= 0 and np.isfinite(poses[j]).all()})
            states = {j: EgoState.build_from_rear_axle(
                StateSE2(*poses[j]), tire_steering_angle=0.0, vehicle_parameters=vehicle,
                time_point=TimePoint(int(times[j])), rear_axle_velocity_2d=StateVector2D(*frames[j][8:10]),
                rear_axle_acceleration_2d=StateVector2D(*frames[j][10:12]),
            ) for j in needed}
            observations = _observations(db, [frames[j][0] for j in needed])
            for (i, gt), indices in zip(block, histories):
                token, t, route, goal = frames[i][0], int(times[i]), frames[i][12].split(), frames[i][13]
                if goal not in goals:
                    row = db.execute("SELECT x,y,qw,qx,qy,qz FROM ego_pose WHERE token=?", (goal,)).fetchone()
                    goals[goal] = StateSE2(*_pose(tuple(row))) if row is not None else None
                init = PlannerInitialization(route, goals[goal], _MAPS[log.city])
                history = SimulationHistoryBuffer.initialize_from_list(
                    HISTORY_STEPS, [states[j] for j in indices if j in states],
                    [observations[frames[j][0]] for j in indices if j in states], sample_interval=0.1)
                lights = [TrafficLightStatusData(TrafficLightStatusType[row[0].upper()]
                          if row[0].lower() in ("red", "yellow", "green") else TrafficLightStatusType.UNKNOWN,
                          row[1], t) for row in db.execute(
                              "SELECT status, lane_connector_id FROM traffic_light_status WHERE lidar_pc_token=?", (token,))]
                scene = scene_to_simpl(init, PlannerInput(SimulationIteration(TimePoint(t), 0), history, lights))
                save_sample(target / f"{t}_{token.hex()}.npz", SimplSample(scene, *gt),
                            map_identity=f"{map_version}:{log.city}", log_name=log.log_name, lidarpc_token=token.hex())
    record = {**asdict(log), "split": split, "sample_count": len(planned), **stats, "db_sha256": file_sha256(db_file)}
    print(f"{split:5} {log.city:28} {log.log_name} samples={len(planned)}", flush=True)
    return record


def _count_task(task):
    with open_log(task[0]) as db:
        return len(_frame_plan(db, task[1])[3])


def build_cache(mini_dir, map_root, cache_root, *, map_version="nuplan-maps-v1.0", seed=17, workers=6):
    start = perf_counter()
    mini_dir, map_root, cache_root = map(Path, (mini_dir, map_root, cache_root))
    logs = scan_logs(mini_dir)
    if len(logs) != 64 or len({log.city for log in logs}) != 4:
        raise ValueError("Expected the complete 64-log, four-city nuPlan mini")
    split = stratified_split(logs, seed=seed)
    cache_root.mkdir(parents=True, exist_ok=False)
    # Parent loads map interfaces once; on Linux fork keeps those vector layers shared read-only.
    for city in sorted({log.city for log in logs}):
        map_api = get_maps_api(str(map_root), map_version, city)
        for layer in (SemanticMapLayer.LANE, SemanticMapLayer.LANE_CONNECTOR, SemanticMapLayer.BASELINE_PATHS,
                      SemanticMapLayer.BOUNDARIES, SemanticMapLayer.STOP_LINE):
            map_api._get_vector_map_layer(layer)
        map_api._load_vector_map_layer(map_api._LANE_CONNECTOR_POLYGON_LAYER)
        _MAPS[city] = map_api
    stride_us = 1_000_000
    train_logs = [log for log in logs if split[log.log_name] == "train"]
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("fork")) as pool:
        total = sum(pool.map(_count_task, [(mini_dir / log.db_filename, stride_us) for log in train_logs]))
        if total < 1200:
            stride_us = 500_000
        tasks = [(log, split[log.log_name], mini_dir, cache_root, map_version, stride_us) for log in logs]
        records = list(pool.map(_extract_log, tasks))
    train_count = sum(row["sample_count"] for row in records if row["split"] == "train")
    if stride_us == 500_000 and not 1500 <= train_count <= 4000:
        raise ValueError(f"Fallback 0.5 s stride did not meet the requested range: {train_count}")
    manifest = {"seed": seed, "stride_s": stride_us / 1e6, "map_version": map_version,
                "anchor_log": ANCHOR_LOG, "cross_split_overlap_count": len(audit_cross_split(logs, split)),
                "same_vehicle_overlapping_pairs": overlapping_logs(logs),
                "time_extension_us": [-2_000_000, 4_000_000], "logs": records}
    path = cache_root / "split_manifest.json"
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    checksum = file_sha256(path)
    path.with_suffix(".sha256").write_text(f"{checksum}  {path.name}\n")
    print(f"train={train_count} dev={sum(row['sample_count'] for row in records if row['split'] == 'dev')} "
          f"stride_s={manifest['stride_s']} wall_s={perf_counter() - start:.2f} manifest_sha256={checksum}", flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    data = os.getenv("NUPLAN_DATA_ROOT")
    parser.add_argument("--mini-dir", type=Path, default=Path(data) / "nuplan-v1.1/splits/mini" if data else None)
    parser.add_argument("--map-root", type=Path, default=os.getenv("NUPLAN_MAPS_ROOT"))
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if not args.mini_dir or not args.map_root or args.workers < 1:
        parser.error("mini-dir, map-root and workers >= 1 required")
    build_cache(**vars(args))


if __name__ == "__main__":
    main()
