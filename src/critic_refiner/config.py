"""Runtime configuration.

Settings come from environment variables, which may be loaded from a ``.env``
file. CLI flags override them. Nothing secret is ever written to run artifacts:
use :meth:`Settings.redacted` for anything that leaves the process.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

DEFAULT_MODEL = "gpt-5.1"
ALTERNATIVE_MODEL = "gpt-4.1"  # non-reasoning; set CR_REASONING_EFFORT=none when using it
PROVIDERS = ("openai", "mock")
REASONING_EFFORTS = ("", "low", "medium", "high", "xhigh", "max")
DEFAULT_CONDITIONS = ("baseline", "rubric", "panel")

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class ConfigError(ValueError):
    """Raised when the configuration is missing or invalid."""


def _parse_env_line(line: str) -> tuple[str, str] | None:
    line = line.strip()
    if not line or line.startswith("#") or "=" not in line:
        return None
    if line.startswith("export "):
        line = line[len("export ") :].lstrip()
    key, _, value = line.partition("=")
    key = key.strip()
    value = value.strip()
    if value[:1] in {'"', "'"} and value[-1:] == value[:1] and len(value) >= 2:
        value = value[1:-1]
    elif " #" in value:
        value = value.split(" #", 1)[0].rstrip()
    return (key, value) if key else None


def find_env_file(start: Path | None = None) -> Path | None:
    """Return the first ``.env`` found in ``start`` (default: cwd) or the project root."""
    for candidate in (Path(start or Path.cwd()) / ".env", PROJECT_ROOT / ".env"):
        if candidate.is_file():
            return candidate
    return None


def load_env_file(path: Path | None = None, *, override: bool = False) -> Path | None:
    """Load ``KEY=VALUE`` pairs from a .env file into ``os.environ``.

    Uses python-dotenv when installed and a small compatible parser otherwise.
    Existing environment variables win unless ``override`` is true.
    """
    path = path or find_env_file()
    if path is None or not Path(path).is_file():
        return None
    try:
        from dotenv import load_dotenv
    except ImportError:
        for raw in Path(path).read_text(encoding="utf-8").splitlines():
            parsed = _parse_env_line(raw)
            if parsed and (override or parsed[0] not in os.environ):
                os.environ[parsed[0]] = parsed[1]
    else:
        load_dotenv(path, override=override)
    return Path(path)


def _get(env: Mapping[str, str], key: str, default: str) -> str:
    value = env.get(key, "")
    return value.strip() if value and value.strip() else default


def _int(env: Mapping[str, str], key: str, default: int) -> int:
    raw = _get(env, key, str(default))
    try:
        return int(raw)
    except ValueError as exc:
        raise ConfigError(f"{key} must be an integer, got {raw!r}") from exc


def _float(env: Mapping[str, str], key: str, default: float) -> float:
    raw = _get(env, key, str(default))
    try:
        return float(raw)
    except ValueError as exc:
        raise ConfigError(f"{key} must be a number, got {raw!r}") from exc


def _bool(env: Mapping[str, str], key: str, default: bool) -> bool:
    raw = _get(env, key, "true" if default else "false").lower()
    if raw in {"1", "true", "yes", "on"}:
        return True
    if raw in {"0", "false", "no", "off"}:
        return False
    raise ConfigError(f"{key} must be true or false, got {raw!r}")


@dataclass(frozen=True)
class Settings:
    provider: str = "openai"
    api_key: str = field(default="", repr=False)
    base_url: str = field(default="", repr=False)
    reasoning_effort: str = "high"
    use_temperature: bool = False
    use_responses_api: bool = False
    refiner_model: str = DEFAULT_MODEL
    critic_model: str = DEFAULT_MODEL
    judge_model: str = DEFAULT_MODEL
    rounds: int = 4
    conditions: tuple[str, ...] = DEFAULT_CONDITIONS
    max_concurrency: int = 4
    request_timeout_s: float = 900.0
    max_retries: int = 5
    patience: int = 2
    min_improvement: float = 0.15
    target_score: float = 9.0
    refiner_temperature: float = 0.7
    critic_temperature: float = 0.3
    judge_temperature: float = 0.0
    judge_samples: int = 1
    max_action_items: int = 6
    panel_debate: bool = True
    output_dir: Path = Path("runs")
    seed: int = 7
    log_level: str = "INFO"

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> Settings:
        env = os.environ if env is None else env
        default_model = _get(env, "CR_MODEL", DEFAULT_MODEL)
        conditions = tuple(
            c.strip().lower()
            for c in _get(env, "CR_CONDITIONS", ",".join(DEFAULT_CONDITIONS)).split(",")
            if c.strip()
        )
        settings = cls(
            provider=_get(env, "CR_PROVIDER", "openai").lower(),
            api_key=_get(env, "OPENAI_API_KEY", ""),
            base_url=_get(env, "CR_OPENAI_BASE_URL", _get(env, "OPENAI_BASE_URL", "")),
            reasoning_effort=_get(env, "CR_REASONING_EFFORT", cls.reasoning_effort).lower().replace("none", ""),
            use_temperature=_bool(env, "CR_USE_TEMPERATURE", cls.use_temperature),
            use_responses_api=_bool(env, "CR_USE_RESPONSES_API", cls.use_responses_api),
            refiner_model=_get(env, "CR_REFINER_MODEL", default_model),
            critic_model=_get(env, "CR_CRITIC_MODEL", default_model),
            judge_model=_get(env, "CR_JUDGE_MODEL", default_model),
            rounds=_int(env, "CR_ROUNDS", cls.rounds),
            conditions=conditions,
            max_concurrency=_int(env, "CR_MAX_CONCURRENCY", cls.max_concurrency),
            request_timeout_s=_float(env, "CR_REQUEST_TIMEOUT_S", cls.request_timeout_s),
            max_retries=_int(env, "CR_MAX_RETRIES", cls.max_retries),
            patience=_int(env, "CR_PATIENCE", cls.patience),
            min_improvement=_float(env, "CR_MIN_IMPROVEMENT", cls.min_improvement),
            target_score=_float(env, "CR_TARGET_SCORE", cls.target_score),
            refiner_temperature=_float(env, "CR_REFINER_TEMPERATURE", cls.refiner_temperature),
            critic_temperature=_float(env, "CR_CRITIC_TEMPERATURE", cls.critic_temperature),
            judge_temperature=_float(env, "CR_JUDGE_TEMPERATURE", cls.judge_temperature),
            judge_samples=_int(env, "CR_JUDGE_SAMPLES", cls.judge_samples),
            max_action_items=_int(env, "CR_MAX_ACTION_ITEMS", cls.max_action_items),
            panel_debate=_bool(env, "CR_PANEL_DEBATE", cls.panel_debate),
            output_dir=Path(_get(env, "CR_OUTPUT_DIR", str(cls.output_dir))),
            seed=_int(env, "CR_SEED", cls.seed),
            log_level=_get(env, "CR_LOG_LEVEL", cls.log_level).upper(),
        )
        return settings

    def with_overrides(self, **changes: object) -> Settings:
        clean = {k: v for k, v in changes.items() if v is not None}
        return replace(self, **clean)

    def validate(self) -> Settings:
        from .orchestration.strategies import STRATEGIES  # local import avoids a cycle

        if self.provider not in PROVIDERS:
            raise ConfigError(f"CR_PROVIDER must be one of {PROVIDERS}, got {self.provider!r}")
        if self.provider == "openai" and not self.api_key:
            raise ConfigError(
                "OPENAI_API_KEY is not set. Copy .env.example to .env and add your key, "
                "or run with --mock to use the offline simulator."
            )
        if self.reasoning_effort not in REASONING_EFFORTS:
            raise ConfigError(
                f"CR_REASONING_EFFORT must be one of {[e or 'none' for e in REASONING_EFFORTS]}, "
                f"got {self.reasoning_effort!r}"
            )
        if not 1 <= self.rounds <= 12:
            raise ConfigError("CR_ROUNDS must be between 1 and 12")
        if not self.conditions:
            raise ConfigError("CR_CONDITIONS must name at least one condition")
        unknown = [c for c in self.conditions if c not in STRATEGIES]
        if unknown:
            raise ConfigError(f"Unknown condition(s) {unknown}; choose from {sorted(STRATEGIES)}")
        if len(set(self.conditions)) != len(self.conditions):
            raise ConfigError("CR_CONDITIONS contains duplicates")
        if self.max_concurrency < 1:
            raise ConfigError("CR_MAX_CONCURRENCY must be at least 1")
        if self.judge_samples < 1 or self.judge_samples > 5:
            raise ConfigError("CR_JUDGE_SAMPLES must be between 1 and 5")
        if self.max_action_items < 1:
            raise ConfigError("CR_MAX_ACTION_ITEMS must be at least 1")
        if not 1.0 <= self.target_score <= 10.0:
            raise ConfigError("CR_TARGET_SCORE must be between 1 and 10")
        if self.patience < 1:
            raise ConfigError("CR_PATIENCE must be at least 1")
        return self

    def redacted(self) -> dict[str, object]:
        data = asdict(self)
        data["api_key"] = "set" if self.api_key else "not set"
        data["base_url"] = "custom" if self.base_url else "default"
        data["output_dir"] = str(self.output_dir)
        data["conditions"] = list(self.conditions)
        return data
