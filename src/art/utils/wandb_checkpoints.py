"""Opt-in W&B artifact persistence for local LoRA checkpoints.

Set UPLOAD_CHECKPOINTS_TO_WANDB=true to enable uploads. By default, every 20th
checkpoint is uploaded as a `lora` artifact named after the ART model with
aliases `step<N>` and `latest`.

Useful overrides:
- UPLOAD_CHECKPOINTS_EVERY_STEPS: upload interval; falls back to EVAL_EVERY.
- UPLOAD_CHECKPOINTS_ARTIFACT_NAME: artifact collection name.
- UPLOAD_CHECKPOINTS_WANDB_ENTITY: entity override when the run/model lacks one.
- UPLOAD_CHECKPOINTS_STORAGE_REGION: optional W&B artifact storage region.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
import threading
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from art.model import TrainableModel

logger = logging.getLogger(__name__)

_ALIAS_CACHE: dict[tuple[str, str, str], set[str]] = {}
_IN_FLIGHT_ALIASES: set[tuple[str, str, str, str]] = set()
_ALIAS_LOCK = threading.Lock()

_UPLOAD_ENABLED_ENV = "UPLOAD_CHECKPOINTS_TO_WANDB"
_UPLOAD_EVERY_STEPS_ENV = "UPLOAD_CHECKPOINTS_EVERY_STEPS"
_UPLOAD_ARTIFACT_NAME_ENV = "UPLOAD_CHECKPOINTS_ARTIFACT_NAME"
_UPLOAD_WANDB_ENTITY_ENV = "UPLOAD_CHECKPOINTS_WANDB_ENTITY"
_UPLOAD_STORAGE_REGION_ENV = "UPLOAD_CHECKPOINTS_STORAGE_REGION"


def _env_bool(name: str, default: bool = False) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _env_str(name: str) -> str | None:
    value = os.environ.get(name)
    if value is None or not value.strip():
        return None
    return value.strip()


def _positive_int_from_env(name: str, value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be a positive integer") from exc
    if parsed <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return parsed


def checkpoint_upload_enabled() -> bool:
    return _env_bool(_UPLOAD_ENABLED_ENV, False)


def checkpoint_upload_every_steps() -> int:
    value = _env_str(_UPLOAD_EVERY_STEPS_ENV)
    if value is not None:
        return _positive_int_from_env(_UPLOAD_EVERY_STEPS_ENV, value)

    fallback_eval_every = _env_str("EVAL_EVERY")
    if fallback_eval_every is not None:
        return _positive_int_from_env("EVAL_EVERY", fallback_eval_every)

    return 20


def checkpoint_upload_storage_region() -> str | None:
    return _env_str(_UPLOAD_STORAGE_REGION_ENV)


def should_upload_checkpoint_step(step: int) -> bool:
    if not checkpoint_upload_enabled():
        return False
    every_steps = checkpoint_upload_every_steps()
    return step % every_steps == 0


def _artifact_cache_key(
    entity: str, project: str, artifact_name: str
) -> tuple[str, str, str]:
    return (entity, project, artifact_name)


def _get_existing_aliases(entity: str, project: str, artifact_name: str) -> set[str]:
    cache_key = _artifact_cache_key(entity, project, artifact_name)
    with _ALIAS_LOCK:
        cached = _ALIAS_CACHE.get(cache_key)
        if cached is not None:
            return set(cached)

    import wandb

    aliases: set[str] = set()
    try:
        api = wandb.Api()
        for version in api.artifact_versions(
            type_name="lora",
            name=f"{entity}/{project}/{artifact_name}",
        ):
            aliases.update(version.aliases)
    except wandb.errors.CommError:
        pass

    with _ALIAS_LOCK:
        cached = _ALIAS_CACHE.setdefault(cache_key, set())
        cached.update(aliases)
        return set(cached)


def _mark_aliases_uploaded(
    entity: str, project: str, artifact_name: str, aliases: list[str]
) -> None:
    cache_key = _artifact_cache_key(entity, project, artifact_name)
    with _ALIAS_LOCK:
        cached = _ALIAS_CACHE.setdefault(cache_key, set())
        cached.update(aliases)


def _reserve_upload_alias(
    entity: str,
    project: str,
    artifact_name: str,
    alias: str,
    existing_aliases: set[str],
) -> bool:
    cache_key = _artifact_cache_key(entity, project, artifact_name)
    pending_key = (*cache_key, alias)
    with _ALIAS_LOCK:
        cached_aliases = _ALIAS_CACHE.setdefault(cache_key, set())
        cached_aliases.update(existing_aliases)
        if alias in cached_aliases or pending_key in _IN_FLIGHT_ALIASES:
            return False
        _IN_FLIGHT_ALIASES.add(pending_key)
        return True


def _release_upload_alias(
    entity: str,
    project: str,
    artifact_name: str,
    alias: str,
) -> None:
    cache_key = _artifact_cache_key(entity, project, artifact_name)
    pending_key = (*cache_key, alias)
    with _ALIAS_LOCK:
        _IN_FLIGHT_ALIASES.discard(pending_key)


def maybe_upload_checkpoint_to_wandb(
    *,
    model: TrainableModel,
    checkpoint_path: str,
    step: int,
    force: bool = False,
    verbose: bool = False,
) -> bool:
    if not checkpoint_upload_enabled():
        return False
    if not force and not should_upload_checkpoint_step(step):
        return False
    if not _env_str("WANDB_API_KEY"):
        logger.warning(
            "Checkpoint upload requested for %s step %s but WANDB_API_KEY is missing; skipping.",
            model.name,
            step,
        )
        return False

    checkpoint_dir = Path(checkpoint_path)
    if not checkpoint_dir.is_dir():
        logger.warning(
            "Checkpoint upload requested for %s step %s but path does not exist: %s",
            model.name,
            step,
            checkpoint_dir,
        )
        return False

    import wandb

    wandb_run = model._get_wandb_run()
    if wandb_run is None:
        logger.warning(
            "Checkpoint upload requested for %s step %s but W&B run is unavailable; skipping.",
            model.name,
            step,
        )
        return False

    entity = (
        _env_str(_UPLOAD_WANDB_ENTITY_ENV)
        or getattr(wandb_run, "entity", None)
        or model.entity
    )
    if not entity:
        api = wandb.Api()
        entity = api.default_entity
    if not entity:
        raise ValueError("Unable to resolve W&B entity for checkpoint upload")

    artifact_name = _env_str(_UPLOAD_ARTIFACT_NAME_ENV) or model.name
    alias = f"step{step}"
    existing_aliases = _get_existing_aliases(entity, model.project, artifact_name)
    if not _reserve_upload_alias(
        entity, model.project, artifact_name, alias, existing_aliases
    ):
        if verbose:
            print(
                "Checkpoint artifact already exists or is in-flight for "
                f"{artifact_name}:{alias}; skipping upload."
            )
        return False

    metadata: dict[str, object] = {"wandb.base_model": model.base_model}
    artifact = wandb.Artifact(
        artifact_name,
        type="lora",
        metadata=metadata,
        storage_region=checkpoint_upload_storage_region(),
    )
    artifact.add_dir(str(checkpoint_dir))
    aliases = [alias, "latest"]
    artifact_handle = wandb_run.log_artifact(artifact, aliases=aliases)
    upload_succeeded = False
    try:
        try:
            artifact_handle.wait()
        except ValueError as exc:
            if "Unable to fetch artifact" in str(exc):
                logger.warning(
                    "W&B artifact fetch warning after uploading %s:%s: %s",
                    artifact_name,
                    alias,
                    exc,
                )
            else:
                raise
        upload_succeeded = True
    finally:
        _release_upload_alias(entity, model.project, artifact_name, alias)

    if upload_succeeded:
        _mark_aliases_uploaded(entity, model.project, artifact_name, aliases)
        if verbose:
            print(
                f"Uploaded checkpoint artifact {entity}/{model.project}/{artifact_name}:{alias}"
            )
    return upload_succeeded
