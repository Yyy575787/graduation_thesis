"""Read existing Full/s17 artifacts. Export only plot-level summaries and local coordinates."""
import json
import math
import os
import sqlite3
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = Path(os.getenv("NUPLAN_EXP_ROOT", Path.home() / "nuplan/exp")) / "checkpoints"
DATA = Path(os.getenv("NUPLAN_DATA_ROOT", "/media/ybw2204/T7/nuplan/dataset"))
RUNS = {"G1": "20261218_mini_G1_Full_B1_s17_01", "G2": "20261218_mini_G2_Full_B3_s17_01"}
CL = {g: ROOT / run.replace("_s17", "_CL_s17") for g, run in RUNS.items()}


def read(path):
    return json.loads(path.read_text())


def rows(path):
    return list(map(json.loads, path.read_text().splitlines()))


def training():
    out = {}
    cfg = [read(ROOT / run / "weights/train_config.json") for run in RUNS.values()]
    assert {k for k in cfg[0].keys() | cfg[1].keys() if cfg[0].get(k) != cfg[1].get(k)} == {"ablation_mode", "output_dir"}
    assert [c["ablation_mode"] for c in cfg] == ["B1", "B3"]
    assert cfg[0]["train_samples"] == 19616 and cfg[0]["seed"] == 17
    for group, run in RUNS.items():
        history = read(ROOT / run / "weights/metrics_history.json")
        epochs = history["epochs"]
        assert len(epochs) == 12 and history["optimizer_steps_completed"] == 14712
        assert history["total_amp_skipped_steps"] == 0
        assert all(e["val"]["sample_count"] == 1024 for e in epochs)
        assert min(epochs, key=lambda e: e["val"]["top1_ade"])["epoch"] == history["best_epoch"] == 12
        final = history["best_full_dev"]
        assert final["sample_count"] == 5512
        out[group] = dict(run=run, weights=history["best_pt_sha256"],
                          loss=[e["train_loss"] for e in epochs],
                          ade1024=[e["val"]["top1_ade"] for e in epochs],
                          dev5512={k: final[k] for k in ("min_ade", "min_fde", "top1_ade", "top1_fde")})
    return out


def closed_loop():
    assert read(CL["G1"] / "metrics/pairs.json") == read(CL["G2"] / "metrics/pairs.json")
    results, cases = {}, {}
    for g, root in CL.items():
        plan = read(root / "manifest/planned.json")
        official = read(root / "metrics/official.json")
        pairs = read(root / "metrics/pairs.json")
        diag = read(root / "metrics/coverage.json")
        assert len(plan) == len(official) == len(pairs) == 6
        results[g] = {}
        for p, row, pair in zip(plan, official, pairs):
            key = p["mode"] + "_" + p["anchor"]
            token = p["scenario_token"]
            case = {k: p[k] for k in ("log_name", "scenario_token", "scenario_type", "extraction_offset_s", "duration_s", "sim_seed")}
            assert cases.setdefault(key, case) == case and key not in results[g]
            assert all(p[k] == row[k] for k in ("mode", "log_name", "scenario_token", "scenario_type"))
            assert pair["mode"] == p["mode"] and pair["anchor"] == p["anchor"] and pair["seed"] == p["sim_seed"] == 0
            assert len(pair["times"]) == row["frames"] and pair["map_version"] == "nuplan-maps-v1.0"
            folder = Path(p["directory"])
            runner = pd.read_parquet(folder / "runner_report.parquet")
            assert len(runner) == 1 and runner.iloc[0].succeeded and runner.iloc[0].scenario_name == token
            parquet, = (folder / "aggregator_metric").glob("*.parquet")
            log, = (folder / "simulation_log").rglob(token + ".msgpack.xz")
            assert log == Path(row["simulation_log"]) and log.stat().st_size > 0
            scores = pd.read_parquet(parquet)
            hit = scores[scores.scenario == token]
            assert len(hit) == 1 and hit.iloc[0].log_name == p["log_name"]
            for metric in ("score", "drivable_area_compliance", "ego_progress_along_expert_route",
                           "driving_direction_compliance", "time_to_collision_within_bound"):
                assert math.isclose(hit.iloc[0][metric], row[metric])
            count = pd.read_parquet(folder / "metrics/no_ego_at_fault_collisions.parquet")
            assert len(count) == 1 and count.iloc[0].scenario_name == token
            n = int(count.iloc[0].number_of_all_at_fault_collisions_stat_value)
            assert n == diag[key]["faults"]
            results[g][key] = dict(score=row["score"], progress=row["ego_progress_along_expert_route"],
                                   faults=n, first_fault_s=diag[key]["events_s"]["fault"])
    return cases, results


def coverage(cases):
    """G1's recorded input, time and surrounding traffic are fixed for both methods."""
    out = {}
    for key, case in cases.items():
        left = rows(CL["G1"] / "diagnostic" / key / "cycles.jsonl")
        right = rows(CL["G2"] / "paired" / key / "cycles.jsonl")
        assert len(left) == len(right) == len({t["t_us"] for t in left})
        c = dict(checked=0, missing=0, G1=0, G2=0, both=0, wrong1=0, wrong2=0)
        for a, b in zip(left, right):
            assert all(a[k] == b[k] for k in ("scenario_token", "t_us", "snapshot", "pre_event"))
            assert a["scenario_token"] == case["scenario_token"]
            if a["pass4"] is None:
                assert b["pass4"] is None
                c["missing"] += 1
                continue
            assert b["pass4"] is not None
            c["checked"] += 1
            c["G1"] += bool(a["pass4"])
            c["G2"] += bool(b["pass4"])
            if a["pass4"] and b["pass4"]:
                c["both"] += 1
                c["wrong1"] += a["selected"] not in a["pass4"]
                c["wrong2"] += b["selected"] not in b["pass4"]
        out[key] = c
    return out


def left_turn(case):
    """Match the expert rear axle by lidar_pc time as in nuplan_scenario_queries.py."""
    records = {g: rows(p / "diagnostic/R_S2/cycles.jsonl") for g, p in CL.items()}
    seq = records["G2"]
    db = DATA / "nuplan-v1.1/splits/mini" / (case["log_name"] + ".db")
    with sqlite3.connect(db.as_uri() + "?mode=ro&immutable=1", uri=True) as conn:
        points = conn.execute("SELECT l.timestamp,e.x,e.y FROM lidar_pc l JOIN ego_pose e "
                              "ON e.token=l.ego_pose_token WHERE l.timestamp BETWEEN ? AND ?",
                              (seq[0]["t_us"], seq[-1]["t_us"]))
        expert = {t: (x, y) for t, x, y in points}
    x0, y0, yaw = seq[0]["actual_pose"]
    assert expert[seq[0]["t_us"]] == (x0, y0)
    assert all(a["t_us"] == b["t_us"] and a["t_us"] in expert for a, b in zip(records["G1"], seq))

    def local(p):
        x, y = p[0] - x0, p[1] - y0
        u, v = math.cos(yaw), math.sin(yaw)
        return [round(x*u + y*v, 3), round(-x*v + y*u, 3)]

    paths = {g: [local(f["actual_pose"]) for f in tr[:101:5]] for g, tr in records.items()}
    paths["expert"] = [local(expert[f["t_us"]]) for f in seq[:101:5]]
    candidates = rows(CL["G2"] / "diagnostic/R_S2/candidates.jsonl")[:6]
    assert all(r["t_us"] == seq[0]["t_us"] and r["matched"] == 40 for r in candidates)
    assert max(candidates, key=lambda r: r["prob"])["candidate_id"] == seq[0]["selected"] == 4
    assert seq[0]["pass4"] == [0, 1]
    return dict(t_us=seq[0]["t_us"], xy_m_approx_0p5s=paths,
                candidates=[{k: r[k] for k in ("candidate_id", "prob", "first_conflict_s", "valid", "is_selected")}
                            for r in candidates])


if __name__ == "__main__":
    cases, results = closed_loop()
    summary = dict(training=training(), closed_runs={k: p.name for k, p in CL.items()},
                   cases=cases, official=results, paired=coverage(cases), R_S2=left_turn(cases["R_S2"]))
    (HERE / "data.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print("Verified 2 training runs and 12 scored simulations. Fixed snapshots:")
    print({k: sum(row[k] for row in summary["paired"].values()) for k in summary["paired"]["R_S2"]})
