from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

from art.utils import wandb_checkpoints


def test_should_upload_checkpoint_step_respects_interval(monkeypatch):
    monkeypatch.setenv("UPLOAD_CHECKPOINTS_TO_WANDB", "true")
    monkeypatch.setenv("UPLOAD_CHECKPOINTS_EVERY_STEPS", "5")

    assert wandb_checkpoints.should_upload_checkpoint_step(10) is True
    assert wandb_checkpoints.should_upload_checkpoint_step(11) is False


def test_maybe_upload_checkpoint_skips_without_api_key(
    monkeypatch,
    tmp_path: Path,
):
    monkeypatch.setenv("UPLOAD_CHECKPOINTS_TO_WANDB", "true")
    monkeypatch.delenv("WANDB_API_KEY", raising=False)

    model = SimpleNamespace(name="model", project="project", base_model="base")

    assert (
        wandb_checkpoints.maybe_upload_checkpoint_to_wandb(
            model=model,  # type: ignore[arg-type]
            checkpoint_path=str(tmp_path),
            step=1,
            force=True,
        )
        is False
    )


def test_maybe_upload_checkpoint_logs_artifact(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("UPLOAD_CHECKPOINTS_TO_WANDB", "true")
    monkeypatch.setenv("WANDB_API_KEY", "test-key")
    monkeypatch.setattr(wandb_checkpoints, "_get_existing_aliases", lambda *args: set())
    wandb_checkpoints._ALIAS_CACHE.clear()
    wandb_checkpoints._IN_FLIGHT_ALIASES.clear()

    artifact = MagicMock()
    artifact_handle = MagicMock()
    wandb_run = MagicMock(entity="test-entity")
    wandb_run.log_artifact.return_value = artifact_handle
    model = SimpleNamespace(
        name="model",
        project="project",
        base_model="base",
        entity=None,
        _get_wandb_run=MagicMock(return_value=wandb_run),
    )
    fake_wandb = SimpleNamespace(
        Artifact=MagicMock(return_value=artifact),
        Api=MagicMock(),
        errors=SimpleNamespace(CommError=Exception),
    )
    monkeypatch.setitem(__import__("sys").modules, "wandb", fake_wandb)

    assert (
        wandb_checkpoints.maybe_upload_checkpoint_to_wandb(
            model=model,  # type: ignore[arg-type]
            checkpoint_path=str(tmp_path),
            step=3,
            force=True,
        )
        is True
    )

    fake_wandb.Artifact.assert_called_once_with(
        "model",
        type="lora",
        metadata={"wandb.base_model": "base"},
        storage_region="coreweave-us",
    )
    artifact.add_dir.assert_called_once_with(str(tmp_path))
    wandb_run.log_artifact.assert_called_once_with(
        artifact,
        aliases=["step3", "latest"],
    )
    artifact_handle.wait.assert_called_once_with()
