import fnmatch
import glob
import json
from pathlib import Path
from typing import Any

import torch
from huggingface_hub import hf_hub_download, list_repo_files
from huggingface_hub.errors import EntryNotFoundError
from loguru import logger
from safetensors import safe_open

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


def list_checkpoint_keys(checkpoint_dir: str | Path) -> list[str]:
    """List all tensor keys in a checkpoint without loading weights.

    Supports sharded safetensors (via index) and single safetensors formats.

    :param checkpoint_dir: Path to a local checkpoint directory.
    :return: List of tensor key names present in the checkpoint.
    """
    checkpoint_dir = Path(checkpoint_dir)
    if not checkpoint_dir.is_dir():
        raise FileNotFoundError(f"Checkpoint directory not found: {checkpoint_dir}")

    try:
        index_path = _resolve_file(checkpoint_dir, "*.safetensors.index.json")
        with index_path.open(encoding="utf-8") as f:
            return list(json.load(f)["weight_map"].keys())
    except FileNotFoundError:
        single = _resolve_file(checkpoint_dir, "*.safetensors")
        with safe_open(str(single), framework="pt") as f:
            return list(f.keys())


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
    # download the index file or build weight map for single-file models
    try:
        index_file = _resolve_file(model_path, "*.safetensors.index.json")
        with Path(index_file).open(encoding="utf-8") as f:
            index = json.load(f)
        weight_map: dict[str, str] = index["weight_map"]
    except (FileNotFoundError, EntryNotFoundError):
        logger.warning(
            "`*.safetensors.index.json` file not found. "
            "Checking for `*.safetensors` instead."
        )
        model_file = _resolve_file(model_path, "*.safetensors")
        # Build virtual weight map for single-file models
        with safe_open(model_file, framework="pt", device="cpu") as f:
            weight_map = dict.fromkeys(f.keys(), model_file.name)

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


def _match_repo_file(repo_file: str, pattern: str) -> bool:
    """Match a Hub repo-relative path against a non-recursive glob pattern."""
    repo_parts = repo_file.split("/")
    pattern_parts = pattern.split("/")
    return len(repo_parts) == len(pattern_parts) and all(
        fnmatch.fnmatchcase(repo_part, pattern_part)
        for repo_part, pattern_part in zip(repo_parts, pattern_parts, strict=True)
    )


def _resolve_file(model_path: str | Path, file_name: str) -> Path:
    """
    Resolve a filename or glob pattern from a local directory or HF Hub repo.

    When ``file_name`` is a glob pattern, exactly one matching file must exist;
    zero matches raise ``FileNotFoundError`` and multiple matches raise
    ``ValueError``.

    :param model_path: local directory or HF repo_id
    :param file_name: filename or glob pattern to look for or download
    :return: local path to the resolved file
    """
    model_path_obj = Path(model_path)
    is_glob = glob.has_magic(file_name)

    if model_path_obj.is_dir():
        logger.info("Loading from local directory: {}", model_path)
        if not is_glob:
            p = model_path_obj / file_name
            if not p.exists():
                raise FileNotFoundError(f"Expected local file missing: {p}")
            return p

        matches = sorted(p for p in model_path_obj.glob(file_name) if p.is_file())
        if not matches:
            raise FileNotFoundError(
                f"No file matching '{file_name}' found in {model_path_obj}"
            )
        if len(matches) > 1:
            matched = ", ".join(str(p.relative_to(model_path_obj)) for p in matches)
            raise ValueError(
                f"Multiple files matching '{file_name}' found in "
                f"{model_path_obj}: {matched}. "
                "Multiple matching files are not supported."
            )
        return matches[0]

    # Treat as repo_id on the Hub
    repo_id = str(model_path)
    if is_glob:
        repo_matches = sorted(
            f
            for f in list_repo_files(repo_id=repo_id)
            if _match_repo_file(f, file_name)
        )
        if not repo_matches:
            raise FileNotFoundError(
                f"No file matching '{file_name}' found in HuggingFace repo '{repo_id}'"
            )
        if len(repo_matches) > 1:
            matched = ", ".join(repo_matches)
            raise ValueError(
                f"Multiple files matching '{file_name}' found in HuggingFace repo "
                f"'{repo_id}': {matched}. Multiple matching files are not supported."
            )
        file_name = repo_matches[0]

    logger.info(f"Loading from huggingface directory: {repo_id}: {file_name}")
    return Path(hf_hub_download(repo_id=repo_id, filename=file_name))
