import hashlib
import os
import re
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


@pytest.fixture(autouse=True)
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
    from app.db import init_db
    init_db()
    yield


@pytest.fixture(autouse=True)
def fake_embeddings(monkeypatch):
    """Deterministic bag-of-words hashing embeddings: no network, still 'semantic enough' for tests."""
    def raw(texts, kind):
        out = []
        for t in texts:
            v = np.zeros(256, dtype=np.float32)
            for w in re.findall(r"\w+", t.lower()):
                v[int(hashlib.md5(w.encode()).hexdigest(), 16) % 256] += 1
            out.append(v.tolist())
        return out
    monkeypatch.setattr("app.embeddings._raw_embed", raw)
