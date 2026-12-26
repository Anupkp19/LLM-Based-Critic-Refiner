from pathlib import Path

import pytest

from critic_refiner.config import DEFAULT_MODEL, ConfigError, Settings, _parse_env_line, load_env_file


def test_defaults_use_gpt_5_1():
    s = Settings.from_env({})
    assert DEFAULT_MODEL == "gpt-5.1"
    assert s.refiner_model == s.critic_model == s.judge_model == DEFAULT_MODEL
    assert s.conditions == ("baseline", "rubric", "panel")


def test_per_role_override_and_types():
    s = Settings.from_env({"CR_MODEL": "m1", "CR_CRITIC_MODEL": "m2", "CR_ROUNDS": "3", "CR_PANEL_DEBATE": "no"})
    assert (s.refiner_model, s.critic_model, s.judge_model) == ("m1", "m2", "m1")
    assert s.rounds == 3 and s.panel_debate is False


def test_validation_errors():
    with pytest.raises(ConfigError, match="OPENAI_API_KEY"):
        Settings.from_env({"CR_PROVIDER": "openai"}).validate()
    with pytest.raises(ConfigError, match="CR_REASONING_EFFORT"):
        Settings.from_env({"CR_PROVIDER": "mock", "CR_REASONING_EFFORT": "extreme"}).validate()
    with pytest.raises(ConfigError, match="Unknown condition"):
        Settings.from_env({"CR_PROVIDER": "mock", "CR_CONDITIONS": "baseline,nope"}).validate()
    with pytest.raises(ConfigError, match="integer"):
        Settings.from_env({"CR_ROUNDS": "four"})
    Settings.from_env({"CR_PROVIDER": "mock"}).validate()


def test_redacted_never_contains_the_key():
    s = Settings.from_env({"OPENAI_API_KEY": "secret-123", "CR_OPENAI_BASE_URL": "https://gw.internal/v1"})
    assert "secret-123" not in str(s.redacted()) and "secret-123" not in repr(s)
    assert "gw.internal" not in str(s.redacted())


def test_openai_options():
    s = Settings.from_env({"CR_REASONING_EFFORT": "None", "CR_USE_TEMPERATURE": "true"})
    assert s.provider == "openai" and s.reasoning_effort == "" and s.use_temperature is True
    assert Settings.from_env({}).reasoning_effort == "high"


def test_env_line_parser():
    assert _parse_env_line('export KEY="a b"') == ("KEY", "a b")
    assert _parse_env_line("KEY=value # comment") == ("KEY", "value")
    assert _parse_env_line("# comment") is None


def test_load_env_file_does_not_override(tmp_path: Path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text("CR_TEST_A=from_file\nCR_TEST_B=from_file\n")
    monkeypatch.setenv("CR_TEST_A", "from_env")
    monkeypatch.delenv("CR_TEST_B", raising=False)
    assert load_env_file(env) == env
    import os

    assert os.environ["CR_TEST_A"] == "from_env" and os.environ["CR_TEST_B"] == "from_file"


def test_env_example_lists_every_setting():
    example = (Path(__file__).resolve().parents[1] / ".env.example").read_text()
    for key in ("OPENAI_API_KEY", "CR_PROVIDER", "CR_MODEL", "CR_ROUNDS", "CR_CONDITIONS", "CR_JUDGE_SAMPLES",
                "CR_REASONING_EFFORT", "CR_USE_TEMPERATURE", "CR_USE_RESPONSES_API"):
        assert key in example
    assert "OPENAI_API_KEY=\n" in example  # shipped empty
    assert f"CR_MODEL={DEFAULT_MODEL}" in example and "gpt-4.1" in example
