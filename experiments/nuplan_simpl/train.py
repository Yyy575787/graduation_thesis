"""Train SIMPL with ego-only Bézier WTA supervision."""

from argparse import ArgumentParser
import json
import math
from pathlib import Path
import random
from time import perf_counter

import numpy as np
import torch
from torch.utils.data import DataLoader

from .dataset import MiniSimplDataset, collate_simpl_samples, file_sha256
from .loss import LOSS_WEIGHTS, compute_ego_proposal_loss, compute_proposal_metrics, ego_yaw_mask
from .model import apply_lane_ablation, build_model, ego_bezier_predictions

_LABELS = ("EGO_GT_XY", "EGO_GT_HEADING", "EGO_GT_VALID")
_MAX_CONSECUTIVE_AMP_SKIPS = 8
_MIN_AMP_SCALE = 1.0


def _write_json(path, content):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(content, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def _forward(model, batch, mode, device, amp):
    # Explicitly exclude supervision keys from model input in all modes.
    features = apply_lane_ablation({k: v for k, v in batch.items() if k not in _LABELS}, mode)
    gt = [batch[key].to(device, non_blocking=True) for key in _LABELS]
    with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
        points, probs = ego_bezier_predictions(model, features)
    return points, probs, gt


def _loss_counts(xy, valid):
    return {"reg_loss": valid.sum(), "yaw_loss": ego_yaw_mask(xy, valid).sum(),
            "cls_loss": valid.any(dim=-1).sum(), "start_loss": valid.any(dim=-1).sum()}


def _weights(args):
    return {key: getattr(args, key) for key in LOSS_WEIGHTS}


def _weighted_loss(parts, weights, counts, totals):
    return sum(weights[f"w_{name.removesuffix('_loss')}"] * parts[name] *
               (counts[name] / max(totals[name], 1)) for name in counts)


@torch.no_grad()
def evaluate(model, batches, mode, device, amp, *, loss_weights=None):
    model.eval()
    weights = LOSS_WEIGHTS if loss_weights is None else loss_weights
    n = 0
    totals, denominators = {}, {}
    for batch in batches:
        points, probs, (xy, yaw, valid) = _forward(model, batch, mode, device, amp)
        losses = compute_ego_proposal_loss(points, probs, xy, yaw, valid, **weights)
        metrics = compute_proposal_metrics(points, probs, xy, valid)
        counts = _loss_counts(xy, valid)
        n += len(xy)
        for k, value in {**metrics, **{k: losses[k] for k in counts}}.items():
            if k == "mode_top1_hist":
                totals[k] = totals.get(k, 0) + value
                continue
            count = counts.get(k, counts["cls_loss"])
            totals[k] = totals.get(k, 0) + count * value
            denominators[k] = denominators.get(k, 0) + count
    if not n:
        raise ValueError("Empty evaluation set")
    report = {k: v.cpu().tolist() if k == "mode_top1_hist" else (v / denominators[k].clamp_min(1)).item()
              for k, v in totals.items()}
    report["loss"] = sum(weight * report[f"{key[2:]}_loss"] for key, weight in weights.items())
    if not all(math.isfinite(v) for k, v in report.items() if k != "mode_top1_hist"):
        raise FloatingPointError("Non-finite evaluation metrics")
    return {"sample_count": n, **report}


def _save_checkpoint(path, model, args, epoch, val):
    temp = path.with_suffix(".tmp")
    torch.save({
        "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "ablation_mode": args.ablation_mode, "seed": int(args.seed), "epoch": int(epoch),
        "val_top1_ade": float(val["top1_ade"]), "val_min_ade": float(val["min_ade"]),
    }, temp)
    temp.replace(path)


def _apply_update(model, optimizer, scaler, grad_clip, *, epoch, step, consecutive_skips):
    amp = scaler.is_enabled()
    scale_before = scaler.get_scale() if amp else None
    scaler.unscale_(optimizer)
    if not amp:
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip, error_if_nonfinite=True)
    else:
        # Same norm and clipping as clip_grad_norm_, but do not clip an invalid norm:
        # finite gradients can still overflow the norm reduction, which GradScaler won't catch.
        params = tuple(model.parameters())
        norm = torch.nn.utils.get_total_norm([p.grad for p in params if p.grad is not None])
        if torch.isfinite(norm):
            torch.nn.utils.clip_grads_with_norm_(params, grad_clip, norm)
        else:
            where = f"epoch={epoch} step={step}"
            optimized = {id(p) for group in optimizer.param_groups for p in group["params"]}
            bad = [name for name, p in model.named_parameters()
                   if id(p) in optimized and p.grad is not None and not torch.isfinite(p.grad).all()]
            if not bad:
                raise FloatingPointError(f"Non-finite gradient norm with finite optimizer gradients: {where}")

            def reject_step(*_):
                raise FloatingPointError(f"GradScaler attempted an unsafe optimizer step: {where} params={bad[:8]}")

            with optimizer.register_step_pre_hook(reject_step):
                scaler.step(optimizer)
            scaler.update()
            scale_after = scaler.get_scale()
            if not (math.isfinite(scale_after) and scale_after < scale_before):
                raise FloatingPointError(f"GradScaler failed to back off: {where} scale={scale_before}->{scale_after} "
                                         f"params={bad[:8]}")
            if not all(torch.isfinite(p).all() for p in params):
                raise FloatingPointError(f"Non-finite parameters after AMP skip: {where} params={bad[:8]}")
            skip_streak = consecutive_skips + 1
            print(json.dumps({"event": "amp_overflow_skip", "epoch": epoch, "step": step,
                              "grad_scale_before": scale_before, "grad_scale": scale_after,
                              "consecutive_skips": skip_streak, "nonfinite_grad_param_count": len(bad),
                              "nonfinite_grad_params_first8": bad[:8]}), flush=True)
            if skip_streak > _MAX_CONSECUTIVE_AMP_SKIPS or scale_after < _MIN_AMP_SCALE:
                raise FloatingPointError(f"AMP overflow fuse: {where} consecutive_skips={skip_streak} "
                                         f"scale={scale_after} params={bad[:8]}")
            return True
    scaler.step(optimizer)
    scaler.update()
    return False


def _update(model, batches, args, device, optimizer, scaler, *, epoch, step, consecutive_skips):
    optimizer.zero_grad(set_to_none=True)
    size = sum(len(batch["EGO_GT_XY"]) for batch in batches)
    value = 0
    weights = _weights(args)
    counts = [{k: int(v) for k, v in _loss_counts(b["EGO_GT_XY"], b["EGO_GT_VALID"]).items()} for b in batches]
    totals = {key: sum(c[key] for c in counts) for key in counts[0]}
    for micro, (batch, micro_counts) in enumerate(zip(batches, counts), 1):
        points, probs, gt = _forward(model, batch, args.ablation_mode, device, args.amp)
        parts = compute_ego_proposal_loss(points, probs, *gt, **weights)
        weighted = _weighted_loss(parts, weights, micro_counts, totals)
        if not torch.isfinite(weighted):
            components = {k: parts[k].detach().item() for k in ("loss", *micro_counts)}
            raise FloatingPointError(f"Non-finite forward loss: epoch={epoch} step={step} micro={micro} "
                                     f"weighted={weighted.detach().item()} parts={components}")
        scaler.scale(weighted).backward()
        value = value + weighted.detach()
    loss_value = value.item()
    if not math.isfinite(loss_value):
        raise FloatingPointError(f"Non-finite accumulated training loss: epoch={epoch} step={step}")
    skipped = _apply_update(model, optimizer, scaler, args.grad_clip, epoch=epoch, step=step,
                            consecutive_skips=consecutive_skips)
    return loss_value, size, skipped


def _warmup_steps(total_steps, ratio):
    return min(total_steps - 1, max(1, round(total_steps * ratio))) if ratio else 0


def _step_scheduler(optimizer, total_steps, warmup_ratio, eta_min=1e-5):
    """One scheduler tick per optimizer update; warm up each group's own base LR."""
    warmup = _warmup_steps(total_steps, warmup_ratio)

    def schedule(base_lr):
        floor = min(eta_min / base_lr, 1.0)

        def factor(step):
            if step < warmup:
                return 0.1 + 0.9 * step / warmup
            progress = min(1.0, (step - warmup) / (total_steps - warmup))
            return floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * progress))

        return factor

    return torch.optim.lr_scheduler.LambdaLR(optimizer, [schedule(g["lr"]) for g in optimizer.param_groups])


def _overfit(model, loader, args, device, optimizer, scaler, accumulation):
    from itertools import islice
    fixed = list(islice(loader, accumulation))
    model.eval()  # disable dropout for a controlled fixed-batch optimization check
    if sum(len(b["EGO_GT_XY"]) for b in fixed) != args.batch_size:
        raise ValueError("Overfit requires exactly one complete effective batch")
    scheduler = _step_scheduler(optimizer, args.overfit_steps, args.warmup_ratio)
    weights = _weights(args)
    initial = evaluate(model, fixed, args.ablation_mode, device, args.amp, loss_weights=weights)
    print(json.dumps({"step": 0, **initial}), flush=True)
    history = {"initial": initial, "step_losses": []}
    consecutive_skips = total_skips = 0
    for step in range(1, args.overfit_steps + 1):
        lrs = scheduler.get_last_lr()
        loss, _, skipped = _update(model, fixed, args, device, optimizer, scaler, epoch=0, step=step,
                                   consecutive_skips=consecutive_skips)
        consecutive_skips = consecutive_skips + 1 if skipped else 0
        total_skips += int(skipped)
        if not skipped:
            scheduler.step()
        history["step_losses"].append(loss)
        if step % 20 == 0:
            print(json.dumps({"step": step, "loss_before_update": loss, "lr": lrs}), flush=True)
    final = evaluate(model, fixed, args.ablation_mode, device, args.amp, loss_weights=weights)
    history["final"] = final
    history.update(total_amp_skipped_steps=total_skips, final_grad_scale=scaler.get_scale() if scaler.is_enabled() else None,
                   optimizer_steps_completed=args.overfit_steps - total_skips)
    print(json.dumps({"step": args.overfit_steps, **final}), flush=True)
    _save_checkpoint(args.output_dir / "last.pt", model, args, 0, final)
    return history


def _parameter_groups(model, args):
    multiplier_count = sum(v != 1 for v in (
        args.decoder_lr_multiplier, args.reg_head_lr_multiplier, args.output_head_lr_multiplier))
    if multiplier_count > 1:
        raise ValueError("Decoder, regression-only and output-only LR multipliers are mutually exclusive")
    output_heads = args.output_head_lr_multiplier != 1
    if output_heads:
        heads = (model.pred_net.reg[-1], model.pred_net.cls[-1])
        if not all(isinstance(layer, torch.nn.Linear) for layer in heads):
            raise TypeError("Expected Linear regression and classification output layers")
        multiplier = args.output_head_lr_multiplier
    elif args.decoder_lr_multiplier != 1:
        heads, multiplier = (model.pred_net,), args.decoder_lr_multiplier
    elif args.reg_head_lr_multiplier != 1:
        heads, multiplier = (model.pred_net.reg[-1],), args.reg_head_lr_multiplier
    else:
        return model.parameters()
    head_params = [p for head in heads for p in head.parameters()]
    head_ids = {id(p) for p in head_params}
    high_lr = {"params": head_params, "lr": args.lr * multiplier}
    if output_heads:
        high_lr["weight_decay"] = 0.0
    return [{"params": [p for p in model.parameters() if id(p) not in head_ids]}, high_lr]


def train(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.cpu_threads)
    device = torch.device(args.device)
    if args.amp and device.type != "cuda":
        raise ValueError("--amp requires CUDA")
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        torch.backends.cudnn.benchmark = False
        torch.cuda.reset_peak_memory_stats(device)
    start = perf_counter()
    output = args.output_dir
    train_data = MiniSimplDataset(args.cache_root, "train", args.max_train_samples or None)
    dev_data = None if args.overfit_batches else MiniSimplDataset(args.cache_root, "dev", args.max_dev_samples or None)
    weights = _weights(args)
    output.mkdir(parents=True, exist_ok=False)
    micro = args.micro_batch_size or args.batch_size
    accumulation = args.batch_size // micro
    # RandomSampler fixes order for the seed and first overfit batch.
    kwargs = dict(batch_size=micro, collate_fn=collate_simpl_samples, num_workers=args.workers,
                  persistent_workers=args.workers > 0)
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(train_data, shuffle=True, generator=generator, **kwargs)
    steps_per_epoch = math.ceil(len(train_loader) / accumulation)
    total_steps = args.overfit_steps if args.overfit_batches else args.epochs * steps_per_epoch
    model = build_model(device)
    optimizer = torch.optim.AdamW(_parameter_groups(model, args), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler(device.type, init_scale=1024, enabled=args.amp)
    configuration = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    configuration.update(torch_version=str(torch.__version__), gpu=torch.cuda.get_device_name(device)
                         if device.type == "cuda" else None, train_samples=len(train_data),
                         dev_samples=len(dev_data) if dev_data is not None else None,
                         train_logs=train_data.num_logs, dev_logs=dev_data.num_logs if dev_data is not None else None,
                         train_paths_sha256=train_data.paths_sha256,
                         dev_paths_sha256=dev_data.paths_sha256 if dev_data is not None else None,
                         split_manifest_sha256=file_sha256(args.cache_root / "split_manifest.json"),
                         optimizer="AdamW", scheduler="per-update warmup + cosine", scheduler_eta_min=1e-5,
                         total_optimizer_steps=total_steps, warmup_steps=_warmup_steps(total_steps, args.warmup_ratio),
                         nominal_group_lrs=[g["lr"] for g in optimizer.param_groups],
                         group_weight_decays=[g["weight_decay"] for g in optimizer.param_groups],
                         effective_micro_batch_size=micro, accumulation_steps=accumulation)
    _write_json(output / "train_config.json", configuration)
    if args.overfit_batches:
        history = _overfit(model, train_loader, args, device, optimizer, scaler, accumulation)
    else:
        from itertools import islice
        dev_loader = DataLoader(dev_data, shuffle=False, **kwargs)
        scheduler = _step_scheduler(optimizer, total_steps, args.warmup_ratio)
        best = math.inf
        history = {"epochs": []}
        consecutive_skips = total_skips = attempted_steps = 0
        for epoch in range(1, args.epochs + 1):
            epoch_start = perf_counter()
            start_lr = scheduler.get_last_lr()
            model.train()
            data = iter(train_loader)
            total = n = epoch_skips = 0
            while (batches := list(islice(data, accumulation))):
                attempted_steps += 1
                loss, count, skipped = _update(model, batches, args, device, optimizer, scaler, epoch=epoch,
                                               step=attempted_steps, consecutive_skips=consecutive_skips)
                consecutive_skips = consecutive_skips + 1 if skipped else 0
                epoch_skips += int(skipped)
                if not skipped:
                    scheduler.step()
                total += loss * count
                n += count
            if n != len(train_data):
                raise RuntimeError(f"Epoch processed {n}/{len(train_data)} training samples")
            val = evaluate(model, dev_loader, args.ablation_mode, device, args.amp, loss_weights=weights)
            total_skips += epoch_skips
            scale = scaler.get_scale() if scaler.is_enabled() else None
            row = {"epoch": epoch, "lr": start_lr[0], "group_lr_next": scheduler.get_last_lr(), "train_loss": total / n,
                   "val": val, "epoch_wall_s": perf_counter() - epoch_start,
                   "amp_skipped_steps": epoch_skips, "grad_scale": scale}
            history["epochs"].append(row)
            history.update(total_amp_skipped_steps=total_skips, final_grad_scale=scale,
                           optimizer_steps_completed=attempted_steps - total_skips)
            _save_checkpoint(output / "last.pt", model, args, epoch, val)
            if val["top1_ade"] < best:
                best = val["top1_ade"]
                _save_checkpoint(output / "best.pt", model, args, epoch, val)
                history["best_epoch"] = epoch
                history["best_dev"] = val
                history["best_pt_sha256"] = file_sha256(output / "best.pt")
            _write_json(output / "metrics_history.json", history)
            print(json.dumps(row), flush=True)

        if args.max_dev_samples:
            full_dev = MiniSimplDataset(args.cache_root, "dev")
            if len(full_dev) != len(dev_data):
                selected = torch.load(output / "best.pt", map_location="cpu", weights_only=True)
                model.load_state_dict(selected["model_state_dict"], strict=True)
                full_loader = DataLoader(full_dev, shuffle=False, **kwargs)
                full_start = perf_counter()
                history["best_full_dev"] = evaluate(model, full_loader, args.ablation_mode, device, args.amp,
                                                   loss_weights=weights)
                history["best_full_dev_wall_s"] = perf_counter() - full_start
                history["full_dev_paths_sha256"] = full_dev.paths_sha256
                print(json.dumps({"best_full_dev": history["best_full_dev"]}), flush=True)

    history["wall_s"] = perf_counter() - start
    if device.type == "cuda":
        history.update(max_memory_allocated_bytes=torch.cuda.max_memory_allocated(device),
                       max_memory_reserved_bytes=torch.cuda.max_memory_reserved(device))
    _write_json(output / "metrics_history.json", history)
    print(json.dumps({k: v for k, v in history.items() if k not in ("epochs", "step_losses")}), flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--ablation-mode", choices=("B1", "B2", "B3"), default="B1")
    parser.add_argument("--overfit-batches", type=int, choices=(0, 1), default=0)
    parser.add_argument("--overfit-steps", type=int, default=200)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--micro-batch-size", type=int, default=None)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--cpu-threads", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-3)
    multipliers = parser.add_mutually_exclusive_group()
    multipliers.add_argument("--reg-head-lr-multiplier", type=float, default=1.0)
    multipliers.add_argument("--decoder-lr-multiplier", type=float, default=1.0)
    multipliers.add_argument("--output-head-lr-multiplier", type=float, default=1.0)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--max-train-samples", type=int, default=0)
    parser.add_argument("--max-dev-samples", type=int, default=0)
    parser.add_argument("--grad-clip", type=float, default=5.0)
    for key, weight in LOSS_WEIGHTS.items():
        parser.add_argument("--" + key.replace("_", "-"), type=float, default=weight)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--amp", action="store_true")
    args = parser.parse_args()
    micro = args.micro_batch_size if args.micro_batch_size is not None else args.batch_size
    if min(args.epochs, args.overfit_steps, args.batch_size, micro, args.cpu_threads) < 1 or args.workers < 0:
        parser.error("batch sizes, CPU threads, epochs and overfit steps must be positive; workers nonnegative")
    if args.batch_size % micro:
        parser.error("--micro-batch-size must divide --batch-size")
    if not all(math.isfinite(x) and x > 0 for x in (args.lr, args.grad_clip, args.reg_head_lr_multiplier,
                                                     args.decoder_lr_multiplier, args.output_head_lr_multiplier)):
        parser.error("LR, LR multipliers and gradient clip must be finite and positive")
    if not 0 <= args.warmup_ratio < 1:
        parser.error("--warmup-ratio must be in [0, 1)")
    if min(args.max_train_samples, args.max_dev_samples) < 0:
        parser.error("Sample limits must be nonnegative (0 means full split)")
    if not all(math.isfinite(x) and x >= 0 for x in _weights(args).values()):
        parser.error("Loss weights must be finite and nonnegative")
    train(args)


if __name__ == "__main__":
    main()
