import json
from pathlib import Path
from typing import Any

import torch
from huggingface_hub import hf_hub_download
from huggingface_hub.errors import EntryNotFoundError
from loguru import logger
from safetensors import safe_open

_STANDARD_INDEX_FILENAME = "model.safetensors.index.json"
_STANDARD_SINGLE_FILENAME = "model.safetensors"

_WEIGHT_ALIASES: dict[str, list[str]] = {
    "embed_tokens.weight": [
        "tok_embeddings.weight",
        "llm.embed.weight",
        "backbone.embeddings.weight",  # HF Mamba-backbone (NemotronH, Mamba, ...)
    ],
    "lm_head.weight": ["output.weight", "llm.unembed.weight"],
    "model.norm.weight": [
        "llm.norm.weight",
        # HF Mamba-backbone final norm (NemotronH, Mamba, ...); before bare
        # norm.weight so it beats per-layer backbone.layers.N.norm.weight.
        "backbone.norm_f.weight",
        "norm.weight",
    ],
}


def _resolve_key(name: str, weight_map: dict[str, str]) -> str | None:
    """Try exact match, then suffix match, then known aliases.

    When multiple keys share a suffix, the shortest key wins (most specific).
    """
    for candidate in [name, *_WEIGHT_ALIASES.get(name, [])]:
        if candidate in weight_map:
            return candidate
        matches = [k for k in weight_map if k.endswith(candidate)]
        if matches:
            return min(matches, key=len)
    return None


def is_config_only_dir(path: str | Path) -> bool:
    """Return True if ``path`` is a local directory with a ``config.json`` but no
    weight files (``*.safetensors`` / ``*.bin``).

    Used to distinguish a saved speculator *config* (from which a fresh draft is
    initialized) from a full checkpoint whose weights should be loaded.

    :param path: A local directory path. Hub ids and non-directories return False.
    :return: True when the directory holds a config but no weights.
    """
    directory = Path(path)
    if not directory.is_dir():
        return False
    has_config = (directory / "config.json").is_file()
    # Weight files, plus sharded-checkpoint index files (e.g.
    # model.safetensors.index.json) -- the latter end in .json and would not match
    # the *.safetensors / *.bin globs, so a shard manifest must be checked explicitly
    # to avoid treating an incomplete sharded checkpoint as config-only.
    has_weights = (
        any(directory.glob("*.safetensors"))
        or any(directory.glob("*.bin"))
        or any(directory.glob("*.safetensors.index.json"))
        or any(directory.glob("*.bin.index.json"))
    )
    return has_config and not has_weights


def _is_safe_relative_shard(
    checkpoint_dir: Path, resolved_dir: Path, shard: str
) -> bool:
    """Return True if ``shard`` stays within ``checkpoint_dir``."""
    if not shard or "\x00" in shard:
        return False
    shard_path = Path(shard)
    if (
        shard_path.is_absolute()
        or shard_path.anchor
        or not shard_path.parts
        or ".." in shard_path.parts
    ):
        return False
    try:
        parent_resolved = (checkpoint_dir / shard_path).parent.resolve()
    except OSError:
        return False
    return parent_resolved.is_relative_to(resolved_dir)


def _read_local_index_weight_map(
    checkpoint_dir: Path, resolved_dir: Path, index_path: Path
) -> dict[str, str] | None:
    """Read and validate ``weight_map`` from a local ``*.safetensors.index.json``."""
    try:
        with index_path.open(encoding="utf-8") as f:
            index = json.load(f)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        logger.warning("Ignoring unreadable safetensors index {}: {}", index_path, exc)
        return None
    weight_map = index.get("weight_map") if isinstance(index, dict) else None
    if (
        not isinstance(weight_map, dict)
        or not weight_map
        or not all(
            isinstance(k, str) and isinstance(v, str) for k, v in weight_map.items()
        )
        or not all(
            _is_safe_relative_shard(checkpoint_dir, resolved_dir, shard)
            for shard in set(weight_map.values())
        )
    ):
        logger.warning(
            "Ignoring invalid weight_map in safetensors index {}", index_path
        )
        return None
    return weight_map


def _load_safetensors_weight_map(safetensors_files: list[Path]) -> dict[str, str]:
    """Build a tensor-to-filename map from one or more local safetensors files."""
    weight_map: dict[str, str] = {}
    for safetensors_path in safetensors_files:
        with safe_open(safetensors_path, framework="pt", device="cpu") as f:
            keys = f.keys()
        for key in keys:
            weight_map.setdefault(key, safetensors_path.name)
    return weight_map


def _load_local_weight_map(checkpoint_dir: Path) -> dict[str, str]:
    """Resolve a local checkpoint's tensor-to-file weight map.

    Resolution order:
    1. Standard ``model.safetensors.index.json``
    2. Standard single-file ``model.safetensors``
    3. Other valid ``*.safetensors.index.json`` manifests (sorted)
    4. Direct ``*.safetensors`` files (sorted)
    """
    standard_index = checkpoint_dir / _STANDARD_INDEX_FILENAME
    if standard_index.is_file():
        with standard_index.open(encoding="utf-8") as f:
            weight_map: dict[str, str] = json.load(f)["weight_map"]
        return weight_map

    standard_single = checkpoint_dir / _STANDARD_SINGLE_FILENAME
    if standard_single.is_file():
        return _load_safetensors_weight_map([standard_single])

    resolved_dir = checkpoint_dir.resolve()
    for index_path in sorted(checkpoint_dir.glob("*.safetensors.index.json")):
        if not index_path.is_file():
            continue
        index_weight_map = _read_local_index_weight_map(
            checkpoint_dir, resolved_dir, index_path
        )
        if index_weight_map is not None:
            logger.info("Using local safetensors index: {}", index_path)
            return index_weight_map

    safetensors_files = sorted(
        p for p in checkpoint_dir.glob("*.safetensors") if p.is_file()
    )
    if safetensors_files:
        return _load_safetensors_weight_map(safetensors_files)

    raise FileNotFoundError(
        f"No safetensors checkpoint found at {checkpoint_dir}. "
        "Expected *.safetensors.index.json or *.safetensors."
    )


def list_checkpoint_keys(checkpoint_dir: str | Path) -> list[str]:
    """List all tensor keys in a checkpoint without loading weights.

    Supports sharded safetensors (via ``*.safetensors.index.json``) and direct
    ``*.safetensors`` checkpoint files.

    :param checkpoint_dir: Path to a local checkpoint directory.
    :return: List of tensor key names present in the checkpoint.
    """
    return list(_load_local_weight_map(Path(checkpoint_dir)).keys())


def load_model_layers(
    layer_names: list[str], model_path: str
) -> dict[str, torch.Tensor]:
    """
    Load one or more named tensors from a local directory or HF repo using
    safetensors checkpoints. Supports both exact keys and suffix pattern matching.

    :param layer_names: list of tensor names or suffix patterns to load, e.g.
    ["model.embed_tokens.weight", "lm_head.weight"]
    :param model_path: local checkpoint directory or HuggingFace repo id
    :return: dict mapping input names/patterns to loaded tensors
    """
    model_dir = Path(model_path)
    if model_dir.is_dir():
        weight_map = _load_local_weight_map(model_dir)
    else:
        # download the index file or build weight map for single-file Hub models
        try:
            index_file = _resolve_file(model_path, _STANDARD_INDEX_FILENAME)
            with Path(index_file).open(encoding="utf-8") as f:
                index = json.load(f)
            weight_map = index["weight_map"]
        except (FileNotFoundError, EntryNotFoundError):
            logger.warning(
                "`model.safetensors.index.json` file not found. "
                "Checking for `model.safetensors` instead."
            )
            model_file = _resolve_file(model_path, _STANDARD_SINGLE_FILENAME)
            # Build virtual weight map for single-file models
            with safe_open(model_file, framework="pt", device="cpu") as f:
                weight_map = dict.fromkeys(f.keys(), _STANDARD_SINGLE_FILENAME)

    # Resolve names: try exact match, then suffix match, then known aliases
    name_to_key = {}  # Maps input name to actual checkpoint key
    for name in layer_names:
        key = _resolve_key(name, weight_map)
        if key:
            name_to_key[name] = key
        else:
            logger.warning(f"Tensor '{name}' not found in weight_map.")

    # group requested names by shard filename
    shard_to_names: dict[str, list[tuple[str, str]]] = {}
    for name, key in name_to_key.items():
        shard = weight_map[key]
        shard_to_names.setdefault(shard, []).append((name, key))

    if not shard_to_names:
        raise ValueError("None of the requested tensor names were found in the index.")

    # fetch each required shard and extract only the requested tensors
    out: dict[str, Any] = {}
    for shard_file, name_key_pairs in shard_to_names.items():
        shard_path = _resolve_file(model_path, shard_file)
        with safe_open(shard_path, framework="pt", device="cpu") as f:
            for name, key in name_key_pairs:
                out[name] = f.get_tensor(key)
    return out


def _resolve_file(model_path: str, file_name: str) -> Path:
    """
    If model_path is a local directory, return path/<filename> if it exists.
    Otherwise treat model_path as a HF repo_id and download with hf_hub_download.

    :param model_path: local directory or HF repo_id
    :param file_name: filename to look for or download
    :return: local path to the resolved file
    """
    model_path_obj = Path(model_path)
    if model_path_obj.is_dir():
        logger.info("Loading from local directory: {}", model_path)
        p = model_path_obj / file_name
        if not p.exists():
            raise FileNotFoundError(f"Expected local file missing: {p}")
        return p
    # Treat as repo_id on the Hub
    logger.info(f"Loading from huggingface directory: {model_path}: {file_name}")
    return Path(hf_hub_download(repo_id=model_path, filename=file_name))
