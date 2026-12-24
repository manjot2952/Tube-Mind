# TubeMind

Ask questions about a YouTube video. Built with FastAPI, LangChain, Gemini and FAISS.

## Run it

Needs Python 3.10 or newer and a [Gemini API key](https://aistudio.google.com/apikey).

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env             # Windows: copy .env.example .env
# put your key in .env
uvicorn app.main:app --reload
```

Open http://127.0.0.1:8000. Interactive API docs are at `/docs`.

## API

| Method | Path | Body | Returns |
| --- | --- | --- | --- |
| POST | `/api/videos` | `{"url": "..."}` | `video_id`, `chunks`, `cached` |
| POST | `/api/ask` | `{"video_id": "...", "question": "..."}` | `answer`, `sources` |

## How it works

| Stage | File |
| --- | --- |
| Transcript extraction and cleaning | `app/transcript.py` |
| Embeddings, normalised for cosine similarity | `app/embeddings.py` |
| Chunking (1000/200), FAISS, top-5 retrieval, prompt, answer | `app/rag.py` |
| HTTP API | `app/main.py` |

## Differences from the original description

- The answer model is `gemini-3.8-flash`, not Gemini 2.5 Flash, which new API keys have been
  refused. Change it with `CHAT_MODEL` in `.env`.
- Transcripts come from `youtube-transcript-api`, one of the two options listed.
- Indexes are saved under `data/`, so each video is embedded only once.

## Tests

```bash
pytest
```

The tests use stand-ins for YouTube and Gemini, so they need no key or network.

## Troubleshooting

- **YouTube is blocking requests:** common on cloud servers. Run it from your own computer.
- **Rate limit:** long videos need many embeddings. Wait a minute and retry.
- **Model not found:** set `CHAT_MODEL` to a model your key can use.

This is a local, single-user app. It has no login or request limits, so add those before
putting it on the internet, or others can spend your API quota.
