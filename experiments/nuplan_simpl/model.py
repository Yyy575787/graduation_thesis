"""Pack valid nuPlan instances for the locked upstream SIMPL model."""

import fractions
import math
from contextlib import contextmanager
from typing import Sequence

import torch
from torch import nn

from .vectorizer import ACTOR_CHANNELS, LANE_CHANNELS, STATIC_CHANNELS, SceneFeatures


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
    from utils.utils import gpu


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
    actors, lanes, statics = [], [], []
    actor_idcs, lane_idcs, static_idcs, rpe = [], [], [], []
    actor_offset = lane_offset = static_offset = 0
    for scene in scenes:
        actor_mask, lane_mask, static_mask = scene.actor_mask, scene.lane_mask, scene.static_mask
        if len(actor_mask) == 0 or not actor_mask[0]:
            raise ValueError("ego must be valid at actor index 0")
        actor = torch.from_numpy(scene.actors[actor_mask]).transpose(1, 2).contiguous()
        lane = torch.from_numpy(scene.lanes[lane_mask])
        static = torch.from_numpy(scene.statics[static_mask])
        actors.append(actor)
        lanes.append(lane)
        statics.append(static)
        actor_idcs.append(torch.arange(actor_offset, actor_offset + len(actor)))
        lane_idcs.append(torch.arange(lane_offset, lane_offset + len(lane)))
        static_idcs.append(torch.arange(static_offset, static_offset + len(static)))
        actor_offset += len(actor)
        lane_offset += len(lane)
        static_offset += len(static)
        centers = torch.cat((
            torch.from_numpy(scene.actor_centers[actor_mask]),
            torch.from_numpy(scene.lane_centers[lane_mask]),
            torch.from_numpy(scene.static_centers[static_mask]),
        ))
        directions = torch.cat((
            torch.from_numpy(scene.actor_directions[actor_mask]),
            torch.from_numpy(scene.lane_directions[lane_mask]),
            torch.from_numpy(scene.static_directions[static_mask]),
        ))
        rpe.append({"scene": scene_rpe(centers, directions), "scene_mask": None})

    return {
        "ACTORS": torch.cat(actors), "ACTOR_IDCS": actor_idcs,
        "LANES": torch.cat(lanes), "LANE_IDCS": lane_idcs,
        "STATICS": torch.cat(statics), "STATIC_IDCS": static_idcs,
        "RPE": rpe,
    }


def _keep_lane_axis(module, inputs, output):
    # Upstream point pooling squeezes [1, 1, D] to [D] for a single lane.
    return output.reshape(inputs[0].shape[0], -1) if output.ndim == 1 else output


def _keep_scene_axis(module, inputs, output):
    # Upstream SFT squeezes [1, 1, D] to [D] for a scene with only ego.
    node, edge, mask = output
    return (node.unsqueeze(0), edge, mask) if node.ndim == 1 else output


class StaticNet(nn.Module):
    """Embed current-frame obstacle dimensions and type, without a history axis."""

    def __init__(self, in_static: int, d_static: int):
        super().__init__()
        self.d_static = d_static
        self.encoder = nn.Sequential(
            nn.Linear(in_static, d_static), nn.LayerNorm(d_static), nn.ReLU(inplace=True),
            nn.Linear(d_static, d_static), nn.LayerNorm(d_static), nn.ReLU(inplace=True),
        )

    def forward(self, statics: torch.Tensor) -> torch.Tensor:
        return self.encoder(statics) if len(statics) else statics.new_empty((0, self.d_static))


class NuPlanSimpl(Simpl):
    """Add static nodes to the pinned SFT without changing its actor decoder."""

    def __init__(self, cfg, device):
        super().__init__(cfg, device)
        self.static_net = StaticNet(cfg["in_static"], cfg["d_static"])
        self.proj_static = nn.Sequential(
            nn.Linear(cfg["d_static"], cfg["d_embed"]),
            nn.LayerNorm(cfg["d_embed"]),
            nn.ReLU(inplace=True),
        )

    def pre_process(self, data):
        actors, actor_idcs, lanes, lane_idcs, rpe = super().pre_process(data)
        if "STATICS" in data:
            statics = gpu(data["STATICS"], self.device)
            static_idcs = gpu(data["STATIC_IDCS"], self.device)
        else:
            statics = torch.zeros((0, len(STATIC_CHANNELS)), dtype=torch.float32, device=self.device)
            static_idcs = [indices.new_empty((0,)) for indices in actor_idcs]
        return actors, actor_idcs, lanes, lane_idcs, statics, static_idcs, rpe

    def forward(self, data):
        actors, actor_idcs, lanes, lane_idcs, statics, static_idcs, rpe = data
        fusion = self.fusion_net
        actors = fusion.proj_actor(self.actor_net(actors))
        # Older PyTorch adaptive max-pooling rejects an empty lane batch.
        lanes = fusion.proj_lane(self.lane_net(lanes)) if len(lanes) else actors.new_empty((0, actors.shape[-1]))
        statics = self.proj_static(self.static_net(statics))

        actors_fused = []
        for a_idcs, l_idcs, s_idcs, rpes in zip(actor_idcs, lane_idcs, static_idcs, rpe):
            # Keep the same node order as pack()'s RPE axes.
            tokens = torch.cat((actors[a_idcs], lanes[l_idcs], statics[s_idcs]), dim=0)
            edge = fusion.proj_rpe_scene(rpes["scene"].permute(1, 2, 0))
            out, _ = fusion.fuse_scene(tokens, edge, rpes["scene_mask"])
            actors_fused.append(out[:len(a_idcs)])
        return self.pred_net(torch.cat(actors_fused), actor_idcs)


def build_model(device: torch.device, *, future_steps: int = 8) -> NuPlanSimpl:
    """Build the 20-frame, three-scale model with the nuPlan channel widths."""
    config = AdvCfg().get_net_cfg()
    config.update(
        in_actor=len(ACTOR_CHANNELS), in_lane=len(LANE_CHANNELS),
        in_static=len(STATIC_CHANNELS), d_static=config["d_lane"],
        g_pred_len=future_steps, param_out="bezier",
    )
    model = NuPlanSimpl(config, device).to(device)
    model.lane_net.register_forward_hook(_keep_lane_axis)
    for layer in model.fusion_net.fuse_scene.fusion:
        layer.register_forward_hook(_keep_scene_axis)
    return model


def ego_predictions(model: Simpl, features: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ego-local XY samples and mode probabilities for each packed scene."""
    predictions = model.post_process(model(model.pre_process(features)))
    return predictions["traj_pred"], predictions["prob_pred"]


def apply_lane_ablation(batch: dict, mode: str = "B3") -> dict:
    """Mask lane semantics after packing, preserving geometry, RPE and the source batch."""
    if mode not in ("B1", "B2", "B3"):
        raise ValueError(f"Unsupported ablation_mode: {mode}")

    lanes = batch["LANES"].clone()
    if mode == "B1":
        lanes[..., LANE_CHANNELS.index("is_on_route"):] = 0.0
    elif mode == "B2":
        lanes[..., LANE_CHANNELS.index("red"):] = 0.0
    return {**batch, "LANES": lanes}


def ego_bezier_predictions(model: Simpl, features: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """Return raw ego Bézier control points [B, K, 6, 2] and probabilities [B, K]."""
    if getattr(model.pred_net, "param_out", None) != "bezier":
        raise ValueError("ego_bezier_predictions requires a Bézier decoder")

    res_cls, _, res_aux = model(model.pre_process(features))
    return torch.stack([aux[1][0] for aux in res_aux]), torch.stack([cls[0] for cls in res_cls])
