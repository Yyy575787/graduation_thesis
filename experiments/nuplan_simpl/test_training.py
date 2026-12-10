"""Supervision timing, masks, determinism and end-to-end training checks."""

from dataclasses import replace
import json

import numpy as np
import pytest
import torch

from .dataset import (ANCHOR_LOG, LogWindow, MiniSimplDataset, SimplSample, audit_cross_split,
                      collate_simpl_samples, future_ego_gt, require_split_isolation, save_sample, stratified_split)
from .loss import compute_ego_proposal_loss, compute_proposal_metrics, evaluate_quintic_bezier_torch
from .model import apply_lane_ablation, build_model, ego_bezier_predictions
from .smoke import memory_inputs
from .trajectory import evaluate_quintic_bezier
from .vectorizer import local_to_world, scene_to_simpl


def test_bezier_torch_matches_numpy_evaluator():
    rng = np.random.default_rng(17)
    points = rng.normal(size=(2, 6, 6, 2)).astype(np.float32)
    u = np.arange(1, 9, dtype=np.float32) / 8
    xy, vel = evaluate_quintic_bezier_torch(torch.from_numpy(points), torch.from_numpy(u))
    expected_xy, expected_vel, _ = evaluate_quintic_bezier(points, u)
    np.testing.assert_allclose(xy.numpy(), expected_xy, atol=1e-6, rtol=0)
    np.testing.assert_allclose(vel.numpy(), expected_vel, atol=1e-6, rtol=0)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        half_xy, half_vel = evaluate_quintic_bezier_torch(torch.from_numpy(points).half(), torch.from_numpy(u))
    assert half_xy.dtype == half_vel.dtype == torch.float32


def test_ego_future_gt_transform_and_stationary_yaw_mask():
    times = np.arange(9) * 500_000
    world = np.column_stack((np.arange(9), np.zeros(9), np.full(9, 0.3)))
    orig = world[0].copy()
    gt = future_ego_gt(times, world, 0, orig)
    transform = np.array([12000, -8300, 2.4])
    moved = np.column_stack((local_to_world(world[:, :2], transform), world[:, 2] + transform[2]))
    translated = future_ego_gt(times, moved, 0, moved[0])
    for a, b in zip(gt, translated):
        np.testing.assert_allclose(a, b, atol=1e-6, rtol=0)
    partial = future_ego_gt(np.delete(times, 2), np.delete(world, 2, axis=0), 0, orig)
    assert partial[2].sum() == 7 and not partial[2][1]
    np.testing.assert_array_equal(partial[0][1], [0, 0])
    assert partial[1][1] == 0

    points = torch.zeros(1, 6, 6, 2, requires_grad=True)
    prob = torch.tensor([[0.42, 0.28, 0.12, 0.07, 0.06, 0.05]])
    zeros, yaw, valid = torch.zeros(1, 8, 2), torch.zeros(1, 8), torch.ones(1, 8, dtype=torch.bool)
    result = compute_ego_proposal_loss(points, prob, zeros, yaw, valid)
    assert result["yaw_loss"].item() == 0.0
    result["loss"].backward()
    assert points.grad.isfinite().all()
    # Moving GT paired with a zero predicted tangent also remains differentiable.
    points.grad.zero_()
    result = compute_ego_proposal_loss(points, prob, torch.ones_like(zeros), yaw, valid)
    result["loss"].backward()
    assert points.grad.isfinite().all()

    torch.manual_seed(17)
    points = torch.randn(1, 6, 6, 2)
    xy, yaw, valid = (torch.from_numpy(x[None]) for x in partial)
    baseline = compute_ego_proposal_loss(points, prob, xy, yaw, valid)
    baseline_metrics = compute_proposal_metrics(points, prob, xy, valid)
    xy[~valid] = float("nan")
    yaw[~valid] = float("nan")
    order = [4, 2, 0, 5, 3, 1]
    permuted = compute_ego_proposal_loss(points[:, order], prob[:, order], xy, yaw, valid)
    permuted_metrics = compute_proposal_metrics(points[:, order], prob[:, order], xy, valid)
    assert permuted["loss"].item() == baseline["loss"].item()
    for key in ("min_ade", "top1_ade"):
        assert permuted_metrics[key].item() == baseline_metrics[key].item()


def test_single_batch_overfit_converges():
    torch.manual_seed(17)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(1)
    # Give each target a distinct history cue (lateral motion and velocity).
    samples = []
    t = np.arange(1, 9, dtype=np.float32) / 8
    for i, (x, y, brake) in enumerate(((4., 0., 0.), (3., 2.7, 0.), (3., -2.7, 0.), (3., 0., 1.5))):
        template = scene_to_simpl(*memory_inputs(lane_count=(1, 2, 1, 0)[i],
                                                 with_agent=i in (1, 3), with_static=i in (0, 1)))
        actors = template.actors.copy()
        actors[0, :, 0] = (x - brake) * 0.025
        actors[0, :, 1] = y * 0.025
        actors[0, :, 2] = (x - brake) / 4
        actors[0, :, 3] = y / 4
        # Different scene geometry makes the direction distinguishable after B1 masking.
        lane_centers, lane_dirs = template.lane_centers.copy(), template.lane_directions.copy()
        lane_centers[0] = (x, 2 * y)
        turn = np.arctan2(y, x - brake)
        lane_dirs[0] = (np.cos(turn), np.sin(turn))
        xy = np.stack((x*t - brake*t*t, y*t*t), axis=-1)
        yaw = np.arctan2(2*y*t, x - 2*brake*t)
        samples.append(SimplSample(replace(template, actors=actors, lane_centers=lane_centers,
                                         lane_directions=lane_dirs), xy, yaw, np.ones(8, dtype=bool)))
    batch = collate_simpl_samples(samples)
    inputs = apply_lane_ablation({k: v for k, v in batch.items() if not k.startswith("EGO_GT_")}, "B1")
    gt = [batch[key].to(device) for key in ("EGO_GT_XY", "EGO_GT_HEADING", "EGO_GT_VALID")]
    model = build_model(device).eval()
    optimizer = torch.optim.AdamW(model.parameters(), lr=6e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=120)
    first = None
    for _ in range(120):
        optimizer.zero_grad(set_to_none=True)
        points, prob = ego_bezier_predictions(model, inputs)
        loss = compute_ego_proposal_loss(points, prob, *gt)["loss"]
        if first is None:
            first = loss.item()
        loss.backward()
        optimizer.step()
        schedule.step()
    with torch.no_grad():
        points, prob = ego_bezier_predictions(model, inputs)
        final = compute_ego_proposal_loss(points, prob, *gt)["loss"].item()
        ade = compute_proposal_metrics(points, prob, gt[0], gt[-1])["top1_ade"].item()
    assert final < 0.15 * first and ade < 0.25, (first, final, ade)


def test_dataset_npz_roundtrip_and_split_isolation(tmp_path):
    from dataclasses import asdict
    scene = scene_to_simpl(*memory_inputs(with_static=True))
    path = tmp_path / "dev" / ANCHOR_LOG / f"{scene.anchor_time_us}_abba.npz"
    path.parent.mkdir(parents=True)
    a = LogWindow(ANCHOR_LOG, "a", "same", 2_000_000, 10_000_000)
    touching = LogWindow("touching", "a", "same", 16_000_000, 19_000_000)
    b = LogWindow("different-vehicle", "a", "else", 2_000_000, 10_000_000)
    c = LogWindow("after", "a", "same", 25_000_001, 35_000_000)
    assert audit_cross_split([a, touching, b, c], {a.log_name: "dev", touching.log_name: "train",
                              b.log_name: "train", c.log_name: "train"}) == [(ANCHOR_LOG, "touching")]
    with pytest.raises(ValueError, match="Cross-split"):
        require_split_isolation([a, touching], {a.log_name: "dev", touching.log_name: "train"})
    split = stratified_split([c, a, b, touching], dev_count=2)
    assert split == stratified_split([a, touching, b, c], dev_count=2)
    assert split[a.log_name] == split[touching.log_name] == "dev"
    sample = SimplSample(scene, np.ones((8, 2), np.float32), np.zeros(8, np.float32), np.ones(8, bool))
    save_sample(path, sample, map_identity="unit:test", log_name=ANCHOR_LOG, lidarpc_token="abba")
    logs = [{**asdict(log), "split": split[log.log_name], "sample_count": int(log == a)}
            for log in (a, touching, b, c)]
    (tmp_path / "split_manifest.json").write_text(json.dumps({"logs": logs}))
    ds = MiniSimplDataset(tmp_path, "dev")
    with np.load(path, allow_pickle=False) as archive:
        meta = json.loads(archive["metadata"].item())
        assert meta["log_name"] == ANCHOR_LOG and meta["lidarpc_token"] == "abba"
        assert meta["anchor_time_us"] == scene.anchor_time_us and len(meta["converter_hash"]) == 64
    loaded = ds[0]
    np.testing.assert_array_equal(scene.statics, loaded.scene.statics)
    np.testing.assert_array_equal(sample.ego_gt_xy, loaded.ego_gt_xy)
    batch = collate_simpl_samples([loaded, loaded])
    assert batch["EGO_GT_XY"].shape == (2, 8, 2)
    assert batch["EGO_GT_HEADING"].shape == batch["EGO_GT_VALID"].shape == (2, 8)
    assert batch["EGO_GT_VALID"].dtype == torch.bool


def test_stratified_subsample_uses_exact_quota_and_covers_every_log(tmp_path):
    from .dataset import _subsample_paths
    groups = [[tmp_path / log / f"{t:02}_id.npz" for t in range(n)]
              for log, n in (("large", 20), ("middle", 5), ("tiny", 1))]
    paths = sum(groups, [])
    chosen = _subsample_paths(paths, 12)
    assert chosen == _subsample_paths(paths, 12)
    assert len(chosen) == len(set(chosen)) == 12
    assert {p.parent.name for p in chosen} == {"large", "middle", "tiny"}
    assert [p for p in chosen if p.parent.name == "large"] == [groups[0][j * 19 // 8] for j in range(9)]
    assert _subsample_paths(paths, 26) is paths
    with pytest.raises(ValueError, match="cannot cover"):
        _subsample_paths(paths, 2)


def test_loss_weights_match_full_accumulation_and_decoder_lr_groups(monkeypatch):
    from types import SimpleNamespace
    from .loss import LOSS_WEIGHTS
    from . import train

    assert LOSS_WEIGHTS["w_cls"] == 0.5
    torch.manual_seed(17)
    points = torch.randn(3, 6, 6, 2, requires_grad=True)
    logits = torch.randn(3, 6, requires_grad=True)
    xy, yaw = torch.randn(3, 8, 2), torch.randn(3, 8)
    valid = torch.ones(3, 8, dtype=torch.bool)
    xy[0].zero_()  # one microbatch has zero yaw denominator
    valid[1, 2] = False
    weights = {"w_reg": 0.7, "w_yaw": 0.3, "w_cls": 0.8, "w_start": 0.6}
    full = compute_ego_proposal_loss(points, logits.softmax(-1), xy, yaw, valid, **weights)["loss"]
    expected_grad = torch.autograd.grad(full, (points, logits))
    total_counts = {k: int(v) for k, v in train._loss_counts(xy, valid).items()}
    slices = [slice(0, 1), slice(1, 3)]
    split = 0
    for sl in slices:
        parts = compute_ego_proposal_loss(points[sl], logits[sl].softmax(-1), xy[sl], yaw[sl], valid[sl], **weights)
        subcounts = {k: int(v) for k, v in train._loss_counts(xy[sl], valid[sl]).items()}
        split += train._weighted_loss(parts, weights, subcounts, total_counts)
    torch.testing.assert_close(split, full)
    for got, expected in zip(torch.autograd.grad(split, (points, logits)), expected_grad):
        torch.testing.assert_close(got, expected)

    model = build_model(torch.device("cpu"))
    monkeypatch.setattr(train, "_forward", lambda m, sl, mode, device, amp: (
        points[sl], logits[sl].softmax(-1), (xy[sl], yaw[sl], valid[sl])))
    evaluated = train.evaluate(model, slices, "B1", torch.device("cpu"), False, loss_weights=weights)
    assert evaluated["loss"] == pytest.approx(full.item())
    args = SimpleNamespace(decoder_lr_multiplier=3.0, reg_head_lr_multiplier=1.0, output_head_lr_multiplier=1.0, lr=1.5e-3)
    backbone, decoder = train._parameter_groups(model, args)
    assert decoder["lr"] == pytest.approx(4.5e-3)
    assert {id(p) for p in decoder["params"]} == {id(p) for p in model.pred_net.parameters()}
    assert not ({id(p) for p in backbone["params"]} & {id(p) for p in decoder["params"]})
    args.reg_head_lr_multiplier = 6.0
    with pytest.raises(ValueError, match="mutually exclusive"):
        train._parameter_groups(model, args)


def test_output_head_groups_and_step_warmup_cosine():
    from types import SimpleNamespace
    from . import train

    model = build_model(torch.device("cpu"))
    args = SimpleNamespace(lr=8e-4, decoder_lr_multiplier=1.0, reg_head_lr_multiplier=1.0,
                           output_head_lr_multiplier=5.0)
    backbone, head = train._parameter_groups(model, args)
    expected = list(model.pred_net.reg[-1].parameters()) + list(model.pred_net.cls[-1].parameters())
    assert {id(p) for p in head["params"]} == {id(p) for p in expected}
    assert {id(p) for p in backbone["params"]} == {id(p) for p in model.parameters()} - {id(p) for p in expected}
    assert head["weight_decay"] == 0.0
    args.decoder_lr_multiplier = 2
    with pytest.raises(ValueError, match="mutually exclusive"):
        train._parameter_groups(model, args)

    opt = torch.optim.AdamW([backbone, head], lr=args.lr, weight_decay=1e-2)
    schedule = train._step_scheduler(opt, 40, 0.1)
    assert opt.param_groups[0]["weight_decay"] == 1e-2
    assert schedule.get_last_lr() == pytest.approx([8e-5, 4e-4])
    for step in range(1, 41):
        opt.step()
        schedule.step()
        if step == 2:
            assert schedule.get_last_lr() == pytest.approx([4.4e-4, 2.2e-3])
        elif step == 4:
            assert schedule.get_last_lr() == pytest.approx([8e-4, 4e-3])
        elif step == 22:
            assert schedule.get_last_lr() == pytest.approx([4.05e-4, 2.005e-3])
    assert schedule.get_last_lr() == pytest.approx([1e-5, 1e-5])


def test_gated_risk_penalizes_costly_modes_without_ade_gradient():
    from .loss import _gated_cls_loss

    ade = torch.tensor([[0.0, 2.0, 18.0], [4.0, 6.0, 22.0], [0.0, 0.0, 0.0]], requires_grad=True)
    prob = torch.tensor([[0.3, 0.3, 0.4], [0.3, 0.3, 0.4], [0.1, 0.3, 0.6]], requires_grad=True)
    loss = _gated_cls_loss(prob, ade, torch.zeros(3, dtype=torch.long), torch.tensor([True, True, False]))
    expected = (1.0 + 0.15) / 2 * (-np.log(0.3) + 0.5 * (0.3 * 2 + 0.4 * 18))
    assert loss.item() == pytest.approx(expected)
    loss.backward()
    assert ade.grad is None
    assert prob.grad[0, 2] > prob.grad[0, 1] > 0
    torch.testing.assert_close(prob.grad[1], 0.15 * prob.grad[0])
    assert torch.count_nonzero(prob.grad[2]).item() == 0


def test_diagnose_simulate_checkpoint_ablation(tmp_path, monkeypatch, capsys):
    from . import diagnose

    manifest = tmp_path / "split_manifest.json"
    manifest.write_text(json.dumps({"logs": [{"log_name": "log", "db_filename": "log.db", "split": "dev"}]}))
    frozen = {"split_manifest_sha256": diagnose.file_sha256(manifest),
              "scenarios": [{"log_name": "log", "db_filename": "log.db", "scenario_type": "test",
                             "scenario_token": "token", "duration_s": 15.0}]}
    checkpoint = tmp_path / "checkpoint.pt"
    weights = build_model(torch.device("cpu")).state_dict()
    commands = []
    monkeypatch.setattr(diagnose, "run", lambda args, *, check: commands.append(args))
    simulate_args = (frozen, tmp_path, checkpoint, "test", ["NR"], tmp_path, manifest)

    torch.save({"ablation_mode": "B3", "seed": 17, "model_state_dict": weights}, checkpoint)
    diagnose.simulate(*simulate_args, expected_ablation_mode="B3")
    assert "planner.nuplan_simpl_planner.ablation_mode=B3" in commands[-1]
    assert json.loads(capsys.readouterr().out)["ablation_mode"] == "B3"

    torch.save({"ablation_mode": "B1", "seed": 17, "model_state_dict": weights}, checkpoint)
    with pytest.raises(ValueError, match="Expected ablation_mode=B3, got B1"):
        diagnose.simulate(*simulate_args, expected_ablation_mode="B3")
    diagnose.simulate(*simulate_args)
    assert "planner.nuplan_simpl_planner.ablation_mode=B1" in commands[-1]

    torch.save({"ablation_mode": "B3", "seed": 16, "model_state_dict": weights}, checkpoint)
    with pytest.raises(ValueError, match="seed-17"):
        diagnose.simulate(*simulate_args, expected_ablation_mode="B3")
    assert len(commands) == 2


def test_amp_overflow_backs_off_without_optimizer_step(capsys):
    from .train import _apply_update

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = torch.nn.Linear(1, 1, bias=False, device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.1)
    scaler = torch.amp.GradScaler(device, init_scale=1024)
    initial = model.weight.detach().clone()
    scaler.scale(model.weight.half().sum() * 100).backward()
    assert torch.isinf(model.weight.grad).all()  # 100 * 1024 exceeds FP16 range
    assert _apply_update(model, optimizer, scaler, 5.0, epoch=1, step=1, consecutive_skips=0)
    assert scaler.get_scale() == 512 and not optimizer.state
    assert torch.equal(model.weight, initial) and torch.isfinite(model.weight).all()
    event = json.loads(capsys.readouterr().out)
    assert event["event"] == "amp_overflow_skip" and event["consecutive_skips"] == 1
    assert event["nonfinite_grad_params_first8"] == ["weight"]

    optimizer.zero_grad(set_to_none=True)
    scaler.scale(model.weight.half().sum() * 100).backward()
    assert not _apply_update(model, optimizer, scaler, 5.0, epoch=1, step=2, consecutive_skips=1)
    assert scaler.get_scale() == 512 and optimizer.state and not torch.equal(model.weight, initial)


@pytest.mark.parametrize(("amp", "scale", "streak", "value", "error", "message"), [
    (False, 1024, 0, float("inf"), RuntimeError, "non-finite"),
    (True, 1024, 0, 1e30, FloatingPointError, "finite optimizer gradients"),
    (True, 1024, 8, float("inf"), FloatingPointError, "consecutive_skips=9"),
    (True, 1, 0, float("inf"), FloatingPointError, "scale=0.5"),
])
def test_gradient_update_fuses(amp, scale, streak, value, error, message):
    from .train import _apply_update

    model = torch.nn.Linear(2, 1, bias=False)
    optimizer = torch.optim.AdamW(model.parameters())
    scaler = torch.amp.GradScaler("cpu", init_scale=scale, enabled=amp)
    initial = model.weight.detach().clone()
    scaler.scale(model.weight.sum()).backward()
    model.weight.grad.fill_(value)
    with pytest.raises(error, match=message):
        _apply_update(model, optimizer, scaler, 5.0, epoch=6, step=1001, consecutive_skips=streak)
    assert torch.equal(model.weight, initial) and not optimizer.state


def test_update_rejects_nonfinite_forward_before_backward(monkeypatch):
    from types import SimpleNamespace
    from . import train

    model = torch.nn.Linear(1, 1, bias=False)
    optimizer = torch.optim.AdamW(model.parameters())
    scaler = torch.amp.GradScaler("cpu", enabled=True)
    xy, yaw, valid = torch.zeros(1, 8, 2), torch.zeros(1, 8), torch.ones(1, 8, dtype=torch.bool)
    monkeypatch.setattr(train, "_forward", lambda *_: (None, None, (xy, yaw, valid)))
    nan = model.weight.sum() * float("nan")
    monkeypatch.setattr(train, "compute_ego_proposal_loss", lambda *a, **kw: {
        "loss": nan, "reg_loss": nan, "yaw_loss": nan, "cls_loss": nan, "start_loss": nan,
    })
    args = SimpleNamespace(ablation_mode="B3", amp=True, grad_clip=5.0, **train.LOSS_WEIGHTS)
    batch = dict(EGO_GT_XY=xy, EGO_GT_HEADING=yaw, EGO_GT_VALID=valid)
    with pytest.raises(FloatingPointError, match="forward loss: epoch=6 step=1001 micro=1.*reg_loss"):
        train._update(model, [batch], args, torch.device("cpu"), optimizer, scaler,
                      epoch=6, step=1001, consecutive_skips=0)
    assert model.weight.grad is None and not optimizer.state
