"""Step 1: turn a YouTube URL into clean transcript text."""
import re
from urllib.parse import parse_qs, urlparse

from youtube_transcript_api import YouTubeTranscriptApi

_ID = re.compile(r"[A-Za-z0-9_-]{11}")
_HOSTS = {"youtube.com", "www.youtube.com", "m.youtube.com", "music.youtube.com"}


def extract_video_id(url: str) -> str:
    """Accept watch, youtu.be, shorts, live and embed links, or a bare video ID."""
    url = url.strip()
    if _ID.fullmatch(url):
        return url

    parsed = urlparse(url if "://" in url else f"https://{url}")
    host = (parsed.hostname or "").lower()
    parts = [p for p in parsed.path.split("/") if p]
    candidate = ""
    if host == "youtu.be" and parts:
        candidate = parts[0]
    elif host in _HOSTS:
        if parts == ["watch"]:
            candidate = parse_qs(parsed.query).get("v", [""])[0]
        elif len(parts) >= 2 and parts[0] in {"shorts", "live", "embed"}:
            candidate = parts[1]

    if not _ID.fullmatch(candidate):
        raise ValueError("That does not look like a YouTube video link.")
    return candidate


def clean_text(text: str) -> str:
    text = re.sub(r"\[[^\]]{0,30}\]", " ", text)  # [Music], [Applause], ...
    return " ".join(text.split())


def fetch_transcript(video_id: str, languages: list[str]) -> tuple[str, str]:
    """Return (text, language_code), falling back to whatever language exists."""
    available = YouTubeTranscriptApi().list(video_id)
    try:
        transcript = available.find_transcript(languages)
    except Exception:
        transcript = next(iter(available), None)
        if transcript is None:
            raise
    fetched = transcript.fetch()
    return clean_text(" ".join(s.text for s in fetched)), transcript.language_code
