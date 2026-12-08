"""Content-addressed NPZ storage for fixed-size scenes before model packing."""

from dataclasses import asdict, fields
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from . import vectorizer
from .vectorizer import ACTOR_CHANNELS, LANE_CHANNELS, STATIC_CHANNELS, SceneFeatures, VectorizerConfig

SCHEMA_VERSION = 2
_METADATA_FIELDS = {"anchor_time_us", "actor_ids", "static_ids", "lane_keys"}
_ARRAY_FIELDS = tuple(field.name for field in fields(SceneFeatures) if field.name not in _METADATA_FIELDS | {"config"})


@lru_cache(maxsize=1)
def _converter_hash() -> str:
    return sha256(Path(vectorizer.__file__).read_bytes()).hexdigest()


def _metadata(scene: SceneFeatures, map_identity: str) -> dict:
    return {
        "schema_version": SCHEMA_VERSION, "converter_hash": _converter_hash(), "map_identity": map_identity,
        "actor_channels": ACTOR_CHANNELS, "lane_channels": LANE_CHANNELS,
        "static_channels": STATIC_CHANNELS,
        "config": asdict(scene.config),
        **{name: getattr(scene, name) for name in _METADATA_FIELDS},
    }


def save_feature_cache(directory: Path, scene: SceneFeatures, *, map_identity: str) -> Path:
    """Write feature content once, including map identity and all route and light channels in its key."""
    if not map_identity:
        raise ValueError("map_identity must identify the map and its version")
    arrays = {name: getattr(scene, name) for name in _ARRAY_FIELDS}
    metadata = json.dumps(_metadata(scene, map_identity), sort_keys=True, separators=(",", ":"))
    digest = sha256(metadata.encode("utf-8"))
    for name, array in arrays.items():
        digest.update(json.dumps((name, array.dtype.str, array.shape)).encode("utf-8"))
        digest.update(array.tobytes())

    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / f"{digest.hexdigest()}.npz"
    if destination.exists():
        return destination
    with NamedTemporaryFile(dir=directory, suffix=".npz", delete=False) as temporary:
        temporary_path = Path(temporary.name)
        try:
            np.savez_compressed(temporary, metadata=np.array(metadata), **arrays)
            temporary.flush()
            temporary_path.replace(destination)
        finally:
            temporary_path.unlink(missing_ok=True)
    return destination


def _decode_feature_archive(archive, metadata, path: Path) -> SceneFeatures:
    if (
        metadata["schema_version"] != SCHEMA_VERSION
        or tuple(metadata["actor_channels"]) != ACTOR_CHANNELS
        or tuple(metadata["lane_channels"]) != LANE_CHANNELS
        or tuple(metadata.get("static_channels", ())) != STATIC_CHANNELS
    ):
        raise ValueError(f"Unsupported feature schema in {path}")
    return SceneFeatures(
        **{name: archive[name] for name in _ARRAY_FIELDS},
        anchor_time_us=metadata["anchor_time_us"], actor_ids=tuple(metadata["actor_ids"]),
        static_ids=tuple(metadata["static_ids"]),
        lane_keys=tuple(tuple(key) for key in metadata["lane_keys"]),
        config=VectorizerConfig(**metadata["config"]),
    )


def load_feature_cache(path: Path) -> SceneFeatures:
    with np.load(path, allow_pickle=False) as archive:
        metadata = json.loads(str(archive["metadata"].item()))
        return _decode_feature_archive(archive, metadata, path)
