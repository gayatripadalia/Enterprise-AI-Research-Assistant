from __future__ import annotations

import sys
from pathlib import Path

import fitz
import pytest
from fastapi.testclient import TestClient

from config.settings import Settings
from main import create_app

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def make_pdf_bytes(pages: list[str]) -> bytes:
    document = fitz.open()
    for text in pages:
        page = document.new_page()
        page.insert_textbox(
            fitz.Rect(54, 54, 540, 780),
            text,
            fontsize=11,
            lineheight=1.3,
        )
    output = document.tobytes()
    document.close()
    return output


@pytest.fixture
def client(tmp_path: Path):
    settings = Settings(
        database_path=tmp_path / "test.db",
        upload_dir=tmp_path / "uploads",
        vector_db_dir=tmp_path / "index",
        model_path=tmp_path / "missing.keras",
        labels_path=tmp_path / "missing-labels.json",
        chunk_size=500,
        chunk_overlap=75,
        min_answer_confidence=0.01,
        llm_provider="local",
    )
    app = create_app(settings)
    with TestClient(app) as test_client:
        signup = test_client.post(
            "/api/v1/auth/signup",
            json={
                "name": "Test Researcher",
                "email": "researcher@example.com",
                "password": "Research123",
            },
        )
        assert signup.status_code == 201, signup.text
        test_client.headers["Authorization"] = (
            f"Bearer {signup.json()['access_token']}"
        )
        yield test_client
