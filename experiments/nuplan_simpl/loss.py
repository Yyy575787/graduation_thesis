"""FP32 Bézier supervision and diagnostics for ego proposals."""

from math import comb, isfinite

import torch
from torch.nn import functional as F


LOSS_WEIGHTS = {"w_reg": 1.0, "w_yaw": 0.2, "w_cls": 0.5, "w_start": 0.5}


def evaluate_quintic_bezier_torch(control_points, u, *, horizon_s=4.0):
    """Evaluate local positions (m) and physical tangents (m/s) at normalized times."""
    if control_points.shape[-2:] != (6, 2) or u.ndim != 1:
        raise ValueError("Expected (..., 6, 2) control points and a vector of times")
    if not isfinite(horizon_s) or horizon_s <= 0:
        raise ValueError("horizon_s must be positive and finite")
    with torch.autocast(control_points.device.type, enabled=False):
        points = control_points.float()
        u = u.to(device=points.device, dtype=torch.float32)

        def evaluate(order, coefficients):
            basis = torch.stack([comb(order, i) * (1 - u)**(order - i) * u**i
                                 for i in range(order + 1)], dim=-1)
            # Explicit products/reduction avoid autocast and TF32 matmul precision changes.
            return (basis[..., None] * coefficients.unsqueeze(-3)).sum(dim=-2)

        return evaluate(5, points), evaluate(4, points[..., 1:, :] - points[..., :-1, :]) * (5.0 / horizon_s)


def _matched_proposals(control_points, ego_gt_xy, ego_gt_valid):
    u = torch.arange(1, 9, device=control_points.device, dtype=torch.float32) / 8
    xy, velocity = evaluate_quintic_bezier_torch(control_points, u)
    valid = ego_gt_valid.bool()
    gt = torch.where(valid[..., None], ego_gt_xy.float(), 0.0)
    distance = (xy - gt[:, None]).norm(dim=-1)
    ade = torch.where(valid[:, None], distance, 0.0).sum(dim=-1) / valid.sum(dim=-1, keepdim=True).clamp_min(1)
    return xy, velocity, gt, valid, distance, ade, ade.argmin(dim=-1)


def _masked_mean(values, mask):
    return torch.where(mask, values, 0.0).sum() / mask.sum().clamp_min(1)


def ego_yaw_mask(ego_gt_xy, ego_gt_valid):
    valid = ego_gt_valid.bool()
    gt = torch.where(valid[..., None], ego_gt_xy.float(), 0.0)
    prev_gt = F.pad(gt[:, :-1], (0, 0, 1, 0))
    prev_valid = F.pad(valid[:, :-1], (1, 0), value=True)
    return valid & prev_valid & ((gt - prev_gt).norm(dim=-1) >= 0.10)


def _gated_cls_loss(prob_pred, ade, winner, has_gt):
    """Penalize probability on worse candidates without differentiating their geometry."""
    ade = ade.detach()
    min_ade = ade.min(dim=-1, keepdim=True).values
    gate = ((3.0 - min_ade.squeeze(-1)) / 2.0).clamp(0.15, 1.0)
    prob = prob_pred.float()
    nll = F.nll_loss(prob.clamp_min(1e-6).log(), winner, reduction="none")
    excess_risk = (prob * (ade - min_ade)).sum(dim=-1)
    return _masked_mean(gate * (nll + 0.5 * excess_risk), has_gt)


def compute_ego_proposal_loss(
    control_points, prob_pred, ego_gt_xy, ego_gt_heading, ego_gt_valid, *,
    w_reg=LOSS_WEIGHTS["w_reg"], w_yaw=LOSS_WEIGHTS["w_yaw"],
    w_cls=LOSS_WEIGHTS["w_cls"], w_start=LOSS_WEIGHTS["w_start"],
):
    """Match by valid-step ADE; backpropagate geometry through the winner only."""
    with torch.autocast(control_points.device.type, enabled=False):
        xy, velocity, gt, valid, _, ade, winner = _matched_proposals(control_points, ego_gt_xy, ego_gt_valid)
        rows = torch.arange(len(xy), device=xy.device)
        has_gt = valid.any(dim=-1)
        reg = _masked_mean(F.huber_loss(xy[rows, winner], gt, delta=1.0, reduction="none").mean(-1), valid)
        p0 = control_points.float()[rows, winner, 0]
        start = _masked_mean(F.huber_loss(p0, torch.zeros_like(p0), delta=0.5, reduction="none").mean(-1), has_gt)
        cls = _gated_cls_loss(prob_pred, ade, winner, has_gt)

        moving = ego_yaw_mask(gt, valid)
        vel = velocity[rows, winner]
        theta = torch.where(moving, ego_gt_heading.float(), 0.0)
        dx, dy = theta.cos(), theta.sin()
        mag2 = vel.square().sum(dim=-1)
        vx, vy = (vel * (mag2 + 1e-6).rsqrt().unsqueeze(-1)).unbind(dim=-1)
        cross, dot = vx * dy - vy * dx, vx * dx + vy * dy
        # atan2(0, 0) has undefined gradients; position regression still acts there.
        aligned = moving & (mag2 > 1e-12)
        angle = torch.atan2(torch.where(aligned, cross, 0.0), torch.where(aligned, dot, 1.0))
        yaw = _masked_mean(F.huber_loss(angle, torch.zeros_like(angle), delta=0.5, reduction="none"), moving)

        loss = w_reg * reg + w_yaw * yaw + w_cls * cls + w_start * start
        return {"loss": loss, "reg_loss": reg, "start_loss": start, "yaw_loss": yaw,
                "cls_loss": cls, "winner_idx": winner}


@torch.no_grad()
def compute_proposal_metrics(control_points, prob_pred, ego_gt_xy, ego_gt_valid):
    """Scalar scene means; FDE uses the last valid step. Histogram is a count, not a mean."""
    xy, _, _, valid, distance, ade, winner = _matched_proposals(control_points, ego_gt_xy, ego_gt_valid)
    rows = torch.arange(len(xy), device=xy.device)
    has_gt = valid.any(dim=-1)
    last = (valid * torch.arange(8, device=xy.device)).amax(dim=-1)
    fde = distance.gather(-1, last[:, None, None].expand(-1, xy.shape[1], 1)).squeeze(-1)
    top = prob_pred.argmax(dim=-1)
    metrics = {
        "min_ade": _masked_mean(ade.min(dim=-1).values, has_gt),
        "min_fde": _masked_mean(fde.min(dim=-1).values, has_gt),
        "top1_ade": _masked_mean(ade[rows, top], has_gt),
        "top1_fde": _masked_mean(fde[rows, top], has_gt),
        "winner_acc": _masked_mean((top == winner).float(), has_gt),
        "start_offset_m": _masked_mean(control_points.float()[rows, top, 0].norm(dim=-1), has_gt),
        "mode_top1_hist": (F.one_hot(top, xy.shape[1]) * has_gt[:, None]).sum(dim=0),
    }
    left, right = torch.triu_indices(xy.shape[1], xy.shape[1], offset=1, device=xy.device)
    pairs = ((xy[:, left] - xy[:, right]).norm(dim=-1).mean(dim=-1) < 0.2).float()
    metrics["duplicate_pair_rate"] = _masked_mean(pairs.sum(dim=-1) / max(len(left), 1), has_gt)
    return metrics
