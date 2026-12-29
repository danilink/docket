import pytest
from pydantic import ValidationError

from docket.settings import Settings


def read_settings() -> Settings:
    """Reads the settings from the environment, ignoring any .env on the machine."""
    return Settings(_env_file=None)  # pyright: ignore[reportCallIssue]


def test_without_environment_the_defaults_are_used() -> None:
    settings = read_settings()

    assert settings.timeout == 10.0
    assert settings.concurrency == 20
    assert settings.attempts == 3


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
