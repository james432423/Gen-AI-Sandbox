"""
Centralized configuration management using Pydantic Settings.
Reads from config/settings.yaml + environment variables.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


ROOT_DIR = Path(__file__).resolve().parent.parent
CONFIG_DIR = ROOT_DIR / "config"
DATA_DIR = ROOT_DIR / "data"
LOG_DIR = ROOT_DIR / "logs"

LOG_DIR.mkdir(exist_ok=True)
DATA_DIR.mkdir(exist_ok=True)


def _load_yaml(path: Path) -> dict[str, Any]:
    """Load a YAML config file, expanding environment variables."""
    if not path.exists():
        return {}
    with open(path) as f:
        content = f.read()
    # Basic env var expansion: ${VAR:default}
    import re
    def _replace(m: re.Match) -> str:
        parts = m.group(1).split(":", 1)
        return os.environ.get(parts[0], parts[1] if len(parts) > 1 else "")
    content = re.sub(r"\$\{([^}]+)\}", _replace, content)
    return yaml.safe_load(content) or {}


class DuckDBSettings(BaseSettings):
    model_config = SettingsConfigDict(extra="ignore")
    path: str = str(DATA_DIR / "polyquant.duckdb")


class PostgresSettings(BaseSettings):
    model_config = SettingsConfigDict(extra="ignore")
    host: str = "localhost"
    port: int = 5432
    database: str = "polyquant"
    user: str = "polyquant"
    password: str = ""
    pool_size: int = 10
    max_overflow: int = 20

    @property
    def url(self) -> str:
        return (
            f"postgresql+psycopg2://{self.user}:{self.password}"
            f"@{self.host}:{self.port}/{self.database}"
        )


class DatabaseSettings(BaseSettings):
    model_config = SettingsConfigDict(extra="ignore")
    duckdb: DuckDBSettings = Field(default_factory=DuckDBSettings)
    postgres: PostgresSettings = Field(default_factory=PostgresSettings)


class RateLimitSettings(BaseSettings):
    model_config = SettingsConfigDict(extra="ignore")
    requests_per_second: float = 5.0
    max_retries: int = 3
    backoff_factor: float = 2.0


class PolymarketSettings(BaseSettings):
    model_config = SettingsConfigDict(extra="ignore")
    clob_api_url: str = "https://clob.polymarket.com"
    gamma_api_url: str = "https://gamma-api.polymarket.com"
    subgraph_url: str = "https://api.thegraph.com/subgraphs/name/polymarket/matic-markets"
    polygon_rpc: str = "https://polygon-rpc.com"
    api_key: str = ""
    rate_limit: RateLimitSettings = Field(default_factory=RateLimitSettings)


class NewsSettings(BaseSettings):
    model_config = SettingsConfigDict(extra="ignore")
    newsapi_key: str = ""
    gdelt_enabled: bool = True
    gdelt_base_url: str = "https://api.gdeltproject.org/api/v2"


class SocialSettings(BaseSettings):
    model_config = SettingsConfigDict(extra="ignore")
    twitter_bearer_token: str = ""
    reddit_client_id: str = ""
    reddit_client_secret: str = ""
    reddit_user_agent: str = "polyquant/0.1"


class AlternativeVenueSettings(BaseSettings):
    model_config = SettingsConfigDict(extra="ignore")
    kalshi_api_url: str = "https://trading-api.kalshi.com/trade-api/v2"
    kalshi_api_key: str = ""
    metaculus_api_url: str = "https://www.metaculus.com/api2"


class DataSourceSettings(BaseSettings):
    model_config = SettingsConfigDict(extra="ignore")
    polymarket: PolymarketSettings = Field(default_factory=PolymarketSettings)
    news: NewsSettings = Field(default_factory=NewsSettings)
    social: SocialSettings = Field(default_factory=SocialSettings)
    alternative_venues: AlternativeVenueSettings = Field(
        default_factory=AlternativeVenueSettings
    )


class TransactionCostSettings(BaseSettings):
    model_config = SettingsConfigDict(extra="ignore")
    spread_bps: float = 30.0
    slippage_bps: float = 20.0
    gas_usd: float = 0.10


class WalkForwardSettings(BaseSettings):
    model_config = SettingsConfigDict(extra="ignore")
    train_window_days: int = 90
    test_window_days: int = 30
    step_days: int = 7


class KellySettings(BaseSettings):
    model_config = SettingsConfigDict(extra="ignore")
    fraction: float = 0.25
    max_position_pct: float = 0.15


class AlphaEvalSettings(BaseSettings):
    model_config = SettingsConfigDict(extra="ignore")
    train_test_split: float = 0.7
    walk_forward: WalkForwardSettings = Field(default_factory=WalkForwardSettings)
    transaction_costs: TransactionCostSettings = Field(
        default_factory=TransactionCostSettings
    )
    kelly: KellySettings = Field(default_factory=KellySettings)
    min_sharpe: float = 0.5
    min_calmar: float = 0.3


class SignalEngineSettings(BaseSettings):
    model_config = SettingsConfigDict(extra="ignore")
    ensemble_method: str = "gradient_boosting"
    signal_decay_halflife_hours: float = 6.0
    min_signal_strength: float = 0.55
    regime_dependent_weights: bool = True


class LoggingSettings(BaseSettings):
    model_config = SettingsConfigDict(extra="ignore")
    level: str = "INFO"
    format: str = "%(asctime)s | %(name)-30s | %(levelname)-8s | %(message)s"
    file: str = str(LOG_DIR / "polyquant.log")
    max_bytes: int = 52_428_800
    backup_count: int = 5


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=CONFIG_DIR / ".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    database: DatabaseSettings = Field(default_factory=DatabaseSettings)
    data_sources: DataSourceSettings = Field(default_factory=DataSourceSettings)
    alpha_eval: AlphaEvalSettings = Field(default_factory=AlphaEvalSettings)
    signal_engine: SignalEngineSettings = Field(default_factory=SignalEngineSettings)
    logging: LoggingSettings = Field(default_factory=LoggingSettings)

    @classmethod
    def from_yaml(cls, path: Path | None = None) -> "Settings":
        """Load settings from YAML file, merging with environment variables."""
        yaml_path = path or CONFIG_DIR / "settings.yaml"
        raw = _load_yaml(yaml_path)
        return cls(**raw)


# Singleton
_settings: Settings | None = None


def get_settings() -> Settings:
    global _settings
    if _settings is None:
        _settings = Settings.from_yaml()
    return _settings
