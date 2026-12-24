import logging
from functools import lru_cache
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException
from fastapi.responses import FileResponse
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from pydantic import BaseModel, Field
from youtube_transcript_api import (
    CouldNotRetrieveTranscript,
    IpBlocked,
    RequestBlocked,
)

from .config import get_settings
from .embeddings import CosineGeminiEmbeddings
from .rag import TubeMind, VideoNotIndexed
from .transcript import extract_video_id

log = logging.getLogger("tubemind")
app = FastAPI(title="TubeMind", version="1.0.0")
STATIC = Path(__file__).parent / "static"


class VideoRequest(BaseModel):
    url: str = Field(min_length=1, max_length=500)


class AskRequest(BaseModel):
    video_id: str = Field(pattern=r"^[A-Za-z0-9_-]{11}$")
    question: str = Field(min_length=1, max_length=2000)


@lru_cache
def _build_engine() -> TubeMind:
    s = get_settings()
    embeddings = CosineGeminiEmbeddings(
        GoogleGenerativeAIEmbeddings(model=s.embedding_model, google_api_key=s.google_api_key)
    )
    llm = ChatGoogleGenerativeAI(model=s.chat_model, google_api_key=s.google_api_key)
    return TubeMind(s, embeddings, llm)


def get_engine() -> TubeMind:
    if not get_settings().google_api_key:
        raise HTTPException(500, "GOOGLE_API_KEY is not set. Add it to .env and restart.")
    return _build_engine()


def _upstream_error(exc: Exception) -> HTTPException:
    log.exception("Request to an upstream service failed")
    message = str(exc)
    if "429" in message or "RESOURCE_EXHAUSTED" in message:
        return HTTPException(429, "Gemini rate limit reached. Wait a minute and try again.")
    return HTTPException(502, "The Gemini request failed. Check the server log for details.")


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(STATIC / "index.html")


@app.post("/api/videos")
def add_video(body: VideoRequest, engine: TubeMind = Depends(get_engine)):
    try:
        video_id = extract_video_id(body.url)
        return engine.index(video_id)
    except ValueError as exc:
        raise HTTPException(422, str(exc))
    except (RequestBlocked, IpBlocked):
        raise HTTPException(
            503, "YouTube is blocking transcript requests from this server's IP address."
        )
    except CouldNotRetrieveTranscript:
        raise HTTPException(404, "No transcript is available for this video.")
    except Exception as exc:
        raise _upstream_error(exc)


@app.post("/api/ask")
def ask(body: AskRequest, engine: TubeMind = Depends(get_engine)):
    try:
        return engine.ask(body.video_id, body.question)
    except VideoNotIndexed:
        raise HTTPException(404, "Load this video before asking about it.")
    except Exception as exc:
        raise _upstream_error(exc)
