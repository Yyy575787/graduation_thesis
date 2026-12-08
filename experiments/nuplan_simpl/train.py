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


def _update(model, batches, args, device, optimizer, scaler):
    optimizer.zero_grad(set_to_none=True)
    size = sum(len(batch["EGO_GT_XY"]) for batch in batches)
    value = 0
    weights = _weights(args)
    counts = [{k: int(v) for k, v in _loss_counts(b["EGO_GT_XY"], b["EGO_GT_VALID"]).items()} for b in batches]
    totals = {key: sum(c[key] for c in counts) for key in counts[0]}
    for batch, micro_counts in zip(batches, counts):
        points, probs, gt = _forward(model, batch, args.ablation_mode, device, args.amp)
        parts = compute_ego_proposal_loss(points, probs, *gt, **weights)
        weighted = _weighted_loss(parts, weights, micro_counts, totals)
        scaler.scale(weighted).backward()
        value = value + weighted.detach()
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip, error_if_nonfinite=True)
    scaler.step(optimizer)
    scaler.update()
    if not math.isfinite(value.item()):
        raise FloatingPointError("Non-finite training loss")
    return value.item(), size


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
    for step in range(1, args.overfit_steps + 1):
        lrs = scheduler.get_last_lr()
        loss, _ = _update(model, fixed, args, device, optimizer, scaler)
        scheduler.step()
        history["step_losses"].append(loss)
        if step % 20 == 0:
            print(json.dumps({"step": step, "loss_before_update": loss, "lr": lrs}), flush=True)
    final = evaluate(model, fixed, args.ablation_mode, device, args.amp, loss_weights=weights)
    history["final"] = final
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
        for epoch in range(1, args.epochs + 1):
            epoch_start = perf_counter()
            start_lr = scheduler.get_last_lr()
            model.train()
            data = iter(train_loader)
            total = n = 0
            while (batches := list(islice(data, accumulation))):
                loss, count = _update(model, batches, args, device, optimizer, scaler)
                scheduler.step()
                total += loss * count
                n += count
            if n != len(train_data):
                raise RuntimeError(f"Epoch processed {n}/{len(train_data)} training samples")
            val = evaluate(model, dev_loader, args.ablation_mode, device, args.amp, loss_weights=weights)
            row = {"epoch": epoch, "lr": start_lr[0], "group_lr_next": scheduler.get_last_lr(), "train_loss": total / n,
                   "val": val, "epoch_wall_s": perf_counter() - epoch_start}
            history["epochs"].append(row)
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
