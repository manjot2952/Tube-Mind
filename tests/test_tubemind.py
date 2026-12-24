import pytest
from fastapi.testclient import TestClient
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import FakeListChatModel

from app import rag
from app.config import Settings
from app.embeddings import CosineGeminiEmbeddings
from app.main import app, get_engine
from app.transcript import clean_text, extract_video_id

VID = "abcdefghijk"
WORDS = ["python", "banana", "rocket", "violin", "glacier", "tiger", "coffee", "planet"]


class WordCounts(Embeddings):
    """Offline stand-in: one dimension per known word."""

    def _vec(self, text):
        return [float(text.count(w)) + 0.01 for w in WORDS]

    def embed_documents(self, texts):
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)


@pytest.mark.parametrize(
    "url",
    [
        VID,
        f"https://www.youtube.com/watch?v={VID}&t=30s",
        f"https://youtu.be/{VID}?si=x",
        f"youtube.com/shorts/{VID}",
        f"https://www.youtube.com/live/{VID}",
    ],
)
def test_video_id(url):
    assert extract_video_id(url) == VID


@pytest.mark.parametrize("url", ["https://vimeo.com/1", "https://evil.com/watch?v=" + VID, "hello"])
def test_bad_url(url):
    with pytest.raises(ValueError):
        extract_video_id(url)


def test_clean_text():
    assert clean_text("[Music]  hello\n world [Applause]") == "hello world"


@pytest.fixture
def engine(tmp_path, monkeypatch):
    text = " ".join(f"{w} " * 150 for w in WORDS)
    monkeypatch.setattr(rag, "fetch_transcript", lambda v, langs: (text, "en"))
    settings = Settings(data_dir=tmp_path, _env_file=None)
    llm = FakeListChatModel(responses=["an answer"])
    return rag.TubeMind(settings, CosineGeminiEmbeddings(WordCounts()), llm)


def test_pipeline_retrieves_relevant_chunks(engine):
    assert engine.index(VID)["chunks"] > 5
    result = engine.ask(VID, "tell me about the glacier")
    assert result["answer"] == "an answer"
    assert len(result["sources"]) == 5
    assert any("glacier" in s["text"] for s in result["sources"])


def test_index_is_reused_after_restart(engine):
    engine.index(VID)
    engine._stores.clear()
    assert engine.index(VID)["cached"] is True
    assert engine.ask(VID, "rocket")["sources"]


def test_api(engine):
    app.dependency_overrides[get_engine] = lambda: engine
    try:
        client = TestClient(app)
        assert client.get("/").status_code == 200
        assert client.post("/api/ask", json={"video_id": VID, "question": "hi"}).status_code == 404
        assert client.post("/api/videos", json={"url": "nope"}).status_code == 422
        assert client.post("/api/videos", json={"url": VID}).status_code == 200
        answer = client.post("/api/ask", json={"video_id": VID, "question": "tiger?"})
        assert answer.json()["answer"] == "an answer"
    finally:
        app.dependency_overrides.clear()
