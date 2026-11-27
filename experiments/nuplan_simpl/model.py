"""Pack valid nuPlan instances for the locked upstream SIMPL model."""

import fractions
import math
from contextlib import contextmanager
from typing import Sequence

import torch

from .vectorizer import ACTOR_CHANNELS, LANE_CHANNELS, SceneFeatures


@contextmanager
def _legacy_gcd():
    # The pinned SIMPL imports fractions.gcd, removed in Python 3.9.
    if hasattr(fractions, "gcd"):
        yield
        return
    fractions.gcd = math.gcd
    try:
        yield
    finally:
        del fractions.gcd


with _legacy_gcd():
    from config.simpl_cfg import AdvCfg
    from simpl.simpl import Simpl


def scene_rpe(centers: torch.Tensor, directions: torch.Tensor) -> torch.Tensor:
    """Use the five dense channels and [target, source] ordering of SIMPL AV2."""
    offsets = centers.unsqueeze(0) - centers.unsqueeze(1)
    distance = offsets.norm(dim=-1)
    unit_offsets = offsets / (distance.unsqueeze(-1) + 1e-10)
    source, target = directions.unsqueeze(0), directions.unsqueeze(1)

    def angles(first, second):
        cos = (first * second).sum(dim=-1)
        sin = first[..., 0] * second[..., 1] - first[..., 1] * second[..., 0]
        return cos, sin

    return torch.stack((*angles(source, target), *angles(source, unit_offsets), (2.0 / 100.0) * distance))


def pack(scenes: Sequence[SceneFeatures]) -> dict:
    """Compact only valid instances, preserving scene order and ego at the head."""
    if not scenes:
        raise ValueError("pack requires at least one scene")
    actors, lanes, actor_idcs, lane_idcs, rpe = [], [], [], [], []
    actor_offset = lane_offset = 0
    for scene in scenes:
        actor_mask, lane_mask = scene.actor_mask, scene.lane_mask
        if len(actor_mask) == 0 or not actor_mask[0]:
            raise ValueError("ego must be valid at actor index 0")
        actor = torch.from_numpy(scene.actors[actor_mask]).transpose(1, 2).contiguous()
        lane = torch.from_numpy(scene.lanes[lane_mask])
        actors.append(actor)
        lanes.append(lane)
        actor_idcs.append(torch.arange(actor_offset, actor_offset + len(actor)))
        lane_idcs.append(torch.arange(lane_offset, lane_offset + len(lane)))
        actor_offset += len(actor)
        lane_offset += len(lane)
        centers = torch.cat((torch.from_numpy(scene.actor_centers[actor_mask]), torch.from_numpy(scene.lane_centers[lane_mask])))
        directions = torch.cat((torch.from_numpy(scene.actor_directions[actor_mask]), torch.from_numpy(scene.lane_directions[lane_mask])))
        rpe.append({"scene": scene_rpe(centers, directions), "scene_mask": None})

    return {
        "ACTORS": torch.cat(actors), "ACTOR_IDCS": actor_idcs,
        "LANES": torch.cat(lanes), "LANE_IDCS": lane_idcs,
        "RPE": rpe,
    }


def _keep_lane_axis(module, inputs, output):
    # Upstream point pooling squeezes [1, 1, D] to [D] for a single lane.
    return output.reshape(inputs[0].shape[0], -1) if output.ndim == 1 else output


def _keep_scene_axis(module, inputs, output):
    # Upstream SFT squeezes [1, 1, D] to [D] for a scene with only ego.
    node, edge, mask = output
    return (node.unsqueeze(0), edge, mask) if node.ndim == 1 else output


def build_model(device: torch.device, *, future_steps: int = 8) -> Simpl:
    """Build the 20-frame, three-scale model with the nuPlan channel widths."""
    config = AdvCfg().get_net_cfg()
    config.update(
        in_actor=len(ACTOR_CHANNELS), in_lane=len(LANE_CHANNELS),
        g_pred_len=future_steps, param_out="bezier",
    )
    model = Simpl(config, device).to(device)
    model.lane_net.register_forward_hook(_keep_lane_axis)
    for layer in model.fusion_net.fuse_scene.fusion:
        layer.register_forward_hook(_keep_scene_axis)
    return model


def ego_predictions(model: Simpl, features: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ego-local XY samples and mode probabilities for each packed scene."""
    predictions = model.post_process(model(model.pre_process(features)))
    return predictions["traj_pred"], predictions["prob_pred"]
