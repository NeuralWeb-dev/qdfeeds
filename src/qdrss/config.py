from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


@dataclass(frozen=True)
class Config:
    data_dir: Path
    sources_path: Path
    host: str
    port: int
    refresh_minutes: int
    window_days: int
    candidate_count: int
    max_candidates: int
    default_limit: int
    max_limit: int
    batch_size: int
    fetch_concurrency: int
    openrouter_key: str
    openrouter_base_url: str
    ranking_model: str
    writing_model: str
    embedding_model: str
    provider_sort: str
    cosmos_endpoint: str
    cosmos_key: str
    cosmos_database: str
    ingest_in_app: bool
    memory_collections: tuple[str, ...] = ()
    memory_snapshot: str = ""
    pg_host: str = ""  # Postgres on the VM (pgstore.py); wins over Cosmos
    pg_password: str = ""
    vector_url: str = ""  # the VM's vector service (vectors.py); "" searches here
    vector_token: str = ""
    vector_timeout: float = 10.0  # seconds; a vector service that scales to zero loads a collection on its first search
    askhub_vector_url: str = ""  # the VM's askhub vector service; set, Cooking and Wirecutter run here (hosted.py)

    @property
    def db_path(self) -> Path:
        return self.data_dir / "qdrss.sqlite"


def load_config() -> Config:
    load_dotenv()
    env = os.environ
    return Config(
        data_dir=Path(env.get("QDRSS_DATA_DIR", "data")),
        sources_path=Path(env.get("QDRSS_SOURCES", "sources.yaml")),
        host=env.get("QDRSS_HOST", "127.0.0.1"),
        port=int(env.get("QDRSS_PORT", "8000")),
        refresh_minutes=int(env.get("QDRSS_REFRESH_MINUTES", "1440")),
        window_days=int(env.get("QDRSS_WINDOW_DAYS", "7")),
        candidate_count=int(env.get("QDRSS_CANDIDATE_COUNT", "40")),
        # While fewer than `limit` qualify, the ranking model judges the next candidate_count, up to this many.
        max_candidates=int(env.get("QDRSS_MAX_CANDIDATES", "200")),
        default_limit=int(env.get("QDRSS_DEFAULT_LIMIT", "20")),
        max_limit=int(env.get("QDRSS_MAX_LIMIT", "100")),
        batch_size=int(env.get("QDRSS_RANKING_BATCH_SIZE", "5")),
        fetch_concurrency=int(env.get("QDRSS_FETCH_CONCURRENCY", "4")),
        openrouter_key=env.get("OPENROUTER_API_KEY", ""),
        openrouter_base_url=env.get("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"),
        ranking_model=env.get("OPENROUTER_RANKING_MODEL", "openai/gpt-oss-20b"),
        # Follow-up rewrites and summaries on the search page, as in the NeuralWeb samples.
        writing_model=env.get("OPENROUTER_WRITING_MODEL", "openai/gpt-oss-120b"),
        embedding_model=env.get("OPENROUTER_EMBEDDING_MODEL", "openai/text-embedding-3-small"),
        provider_sort=env.get("OPENROUTER_RANKING_PROVIDER_SORT", "throughput"),
        cosmos_endpoint=env.get("COSMOS_ENDPOINT", ""),
        cosmos_key=env.get("COSMOS_KEY", ""),
        cosmos_database=env.get("COSMOS_DATABASE", "qdrss"),
        ingest_in_app=env.get("QDRSS_INGEST_IN_APP", "true").lower() in ("1", "true", "yes"),
        memory_collections=tuple(c for c in env.get("QDRSS_MEMORY_COLLECTIONS", "").split(",") if c.strip()),
        memory_snapshot=env.get("QDRSS_MEMORY_SNAPSHOT", ""),
        pg_host=env.get("QDRSS_PG_HOST", ""),
        pg_password=env.get("QDRSS_PG_PASSWORD", ""),
        vector_url=env.get("QDRSS_VECTOR_URL", ""),
        vector_token=env.get("QDRSS_VECTOR_TOKEN", ""),
        vector_timeout=float(env.get("QDRSS_VECTOR_TIMEOUT", "10")),
        askhub_vector_url=env.get("QDRSS_ASKHUB_VECTOR_URL", ""),
    )
