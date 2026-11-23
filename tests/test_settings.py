import pytest
from pydantic import ValidationError

from docket.settings import Settings


def read_settings() -> Settings:
    """Reads the settings from the environment, ignoring any .env on the machine."""
    return Settings(_env_file=None)  # pyright: ignore[reportCallIssue]


def test_without_environment_the_defaults_are_used() -> None:
    settings = read_settings()

    assert settings.timeout == 10.0
    assert settings.concurrency == 1
    assert settings.attempts == 3
    assert settings.embedding_model == "granite-embedding:278m"
    assert settings.database_url.endswith("@localhost:5434/docket")


def test_settings_are_read_from_the_environment_with_prefix(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DOCKET_TIMEOUT", "2.5")
    monkeypatch.setenv("DOCKET_CONCURRENCY", "50")

    settings = read_settings()

    assert settings.timeout == 2.5
    assert settings.concurrency == 50


def test_an_out_of_range_setting_prevents_startup(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DOCKET_CONCURRENCY", "0")

    with pytest.raises(ValidationError):
        read_settings()


def test_by_default_the_model_is_local() -> None:
    settings = read_settings()

    assert settings.model_url == "http://localhost:11434"
    assert settings.model == "lfm3:1.7b-q4_K_M"
    assert settings.think is False


def test_the_key_does_not_show_when_printing_the_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DOCKET_MODEL_KEY", "very-secret-key")

    settings = read_settings()

    assert "very-secret-key" not in repr(settings)
    assert settings.model_key.get_secret_value() == "very-secret-key"
