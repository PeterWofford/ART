import logging
import sys
from types import SimpleNamespace

import pytest

from art.utils import wandb_checkpoints


class _FakeCommError(Exception):
    pass


class _FakeArtifact:
    created: list["_FakeArtifact"] = []

    def __init__(
        self,
        name: str,
        type: str,
        metadata: dict[str, object],
        storage_region: str | None = None,
    ) -> None:
        self.name = name
        self.type = type
        self.metadata = metadata
        self.storage_region = storage_region
        self.dirs: list[str] = []
        _FakeArtifact.created.append(self)

    def add_dir(self, path: str) -> None:
        self.dirs.append(path)


class _FakeApi:
    def __init__(
        self,
        *,
        versions: list[SimpleNamespace] | None = None,
        default_entity: str | None = "api-entity",
    ) -> None:
        self.versions = versions or []
        self.default_entity = default_entity
        self.artifact_version_calls: list[tuple[str, str]] = []

    def artifact_versions(self, type_name: str, name: str):
        self.artifact_version_calls.append((type_name, name))
        return self.versions


class _FakeRun:
    def __init__(self, *, entity: str | None = "run-entity") -> None:
        self.entity = entity
        self.logged: list[tuple[_FakeArtifact, list[str]]] = []

    def log_artifact(self, artifact: _FakeArtifact, aliases: list[str]):
        self.logged.append((artifact, aliases))
        return SimpleNamespace(wait=lambda: None)


@pytest.fixture(autouse=True)
def _reset_upload_state(monkeypatch: pytest.MonkeyPatch):
    for name in [
        "UPLOAD_CHECKPOINTS_TO_WANDB",
        "UPLOAD_CHECKPOINTS_EVERY_STEPS",
        "UPLOAD_CHECKPOINTS_ARTIFACT_NAME",
        "UPLOAD_CHECKPOINTS_WANDB_ENTITY",
        "UPLOAD_CHECKPOINTS_STORAGE_REGION",
        "WANDB_API_KEY",
        "EVAL_EVERY",
    ]:
        monkeypatch.delenv(name, raising=False)
    wandb_checkpoints._ALIAS_CACHE.clear()
    wandb_checkpoints._IN_FLIGHT_ALIASES.clear()
    _FakeArtifact.created.clear()


def _install_fake_wandb(monkeypatch: pytest.MonkeyPatch, api: _FakeApi):
    fake_wandb = SimpleNamespace(
        Api=lambda: api,
        Artifact=_FakeArtifact,
        errors=SimpleNamespace(CommError=_FakeCommError),
    )
    monkeypatch.setitem(sys.modules, "wandb", fake_wandb)
    return fake_wandb


def _make_model(run: _FakeRun | None = None):
    return SimpleNamespace(
        name="checkpoint-model",
        project="checkpoint-project",
        base_model="base-model",
        entity="model-entity",
        _get_wandb_run=lambda: run,
    )


def test_checkpoint_upload_interval_uses_explicit_env_then_eval_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("UPLOAD_CHECKPOINTS_TO_WANDB", "true")
    monkeypatch.setenv("EVAL_EVERY", "7")
    assert wandb_checkpoints.should_upload_checkpoint_step(14) is True
    assert wandb_checkpoints.should_upload_checkpoint_step(15) is False

    monkeypatch.setenv("UPLOAD_CHECKPOINTS_EVERY_STEPS", "3")
    assert wandb_checkpoints.should_upload_checkpoint_step(15) is True
    assert wandb_checkpoints.should_upload_checkpoint_step(16) is False

    monkeypatch.setenv("UPLOAD_CHECKPOINTS_EVERY_STEPS", "0")
    with pytest.raises(ValueError, match="UPLOAD_CHECKPOINTS_EVERY_STEPS"):
        wandb_checkpoints.should_upload_checkpoint_step(20)


def test_checkpoint_upload_storage_region_is_opt_in(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert wandb_checkpoints.checkpoint_upload_storage_region() is None
    monkeypatch.setenv("UPLOAD_CHECKPOINTS_STORAGE_REGION", "coreweave-us")
    assert wandb_checkpoints.checkpoint_upload_storage_region() == "coreweave-us"


def test_upload_skips_before_importing_wandb_when_api_key_is_missing(
    tmp_path,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("UPLOAD_CHECKPOINTS_TO_WANDB", "true")
    checkpoint_dir = tmp_path / "checkpoint"
    checkpoint_dir.mkdir()
    monkeypatch.delitem(sys.modules, "wandb", raising=False)

    with caplog.at_level(logging.WARNING):
        uploaded = wandb_checkpoints.maybe_upload_checkpoint_to_wandb(
            model=_make_model(_FakeRun()),
            checkpoint_path=str(checkpoint_dir),
            step=20,
        )

    assert uploaded is False
    assert "WANDB_API_KEY is missing" in caplog.text
    assert "wandb" not in sys.modules


def test_upload_skips_existing_alias_without_logging_artifact(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("UPLOAD_CHECKPOINTS_TO_WANDB", "true")
    monkeypatch.setenv("WANDB_API_KEY", "test-key")
    checkpoint_dir = tmp_path / "checkpoint"
    checkpoint_dir.mkdir()
    api = _FakeApi(versions=[SimpleNamespace(aliases=["step20"])])
    _install_fake_wandb(monkeypatch, api)
    run = _FakeRun()

    uploaded = wandb_checkpoints.maybe_upload_checkpoint_to_wandb(
        model=_make_model(run),
        checkpoint_path=str(checkpoint_dir),
        step=20,
    )

    assert uploaded is False
    assert run.logged == []
    assert api.artifact_version_calls == [
        ("lora", "run-entity/checkpoint-project/checkpoint-model")
    ]


def test_upload_logs_artifact_and_caches_uploaded_alias(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("UPLOAD_CHECKPOINTS_TO_WANDB", "true")
    monkeypatch.setenv("UPLOAD_CHECKPOINTS_STORAGE_REGION", "coreweave-us")
    monkeypatch.setenv("WANDB_API_KEY", "test-key")
    checkpoint_dir = tmp_path / "checkpoint"
    checkpoint_dir.mkdir()
    api = _FakeApi()
    _install_fake_wandb(monkeypatch, api)
    run = _FakeRun()

    uploaded = wandb_checkpoints.maybe_upload_checkpoint_to_wandb(
        model=_make_model(run),
        checkpoint_path=str(checkpoint_dir),
        step=20,
    )

    assert uploaded is True
    assert len(run.logged) == 1
    artifact, aliases = run.logged[0]
    assert artifact.name == "checkpoint-model"
    assert artifact.type == "lora"
    assert artifact.metadata == {"wandb.base_model": "base-model"}
    assert artifact.storage_region == "coreweave-us"
    assert artifact.dirs == [str(checkpoint_dir)]
    assert aliases == ["step20", "latest"]

    uploaded_again = wandb_checkpoints.maybe_upload_checkpoint_to_wandb(
        model=_make_model(run),
        checkpoint_path=str(checkpoint_dir),
        step=20,
    )
    assert uploaded_again is False
    assert len(run.logged) == 1
