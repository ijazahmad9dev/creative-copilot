"""Runtime settings. Read from the environment on every call so tests can override them."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    google_api_key: str
    llm_model: str
    video_model: str
    embedding_model: str
    data_dir: Path
    max_upload_mb: int
    worker_threads: int
    max_history_messages: int
    recursion_limit: int

    @property
    def db_path(self) -> Path:
        return self.data_dir / "app.db"

    @property
    def checkpoint_path(self) -> Path:
        return self.data_dir / "checkpoints.db"

    @property
    def upload_dir(self) -> Path:
        return self.data_dir / "uploads"


def cfg() -> Settings:
    return Settings(
        google_api_key=os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY", ""),
        llm_model=os.getenv("LLM_MODEL", "gemini-2.5-flash"),
        video_model=os.getenv("VIDEO_MODEL", "gemini-2.5-flash"),
        embedding_model=os.getenv("EMBEDDING_MODEL", "gemini-embedding-001"),
        data_dir=Path(os.getenv("DATA_DIR", "data")).resolve(),
        max_upload_mb=int(os.getenv("MAX_UPLOAD_MB", "100")),
        worker_threads=int(os.getenv("WORKER_THREADS", "2")),
        max_history_messages=int(os.getenv("MAX_HISTORY_MESSAGES", "40")),
        recursion_limit=int(os.getenv("RECURSION_LIMIT", "14")),
    )
