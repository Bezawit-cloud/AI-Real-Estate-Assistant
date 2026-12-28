from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.api.chat import router as chat_router
from app.api.properties import router as properties_router
from app.api.telegram import router as telegram_router

STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(title="AI Real Estate Assistant")
app.include_router(properties_router)
app.include_router(chat_router)
app.include_router(telegram_router)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/", include_in_schema=False)
def website() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health() -> dict[str, str]:
    # Uptime checks need a cheap endpoint that proves the process is up
    # without touching PostgreSQL or the LLM provider.
    return {"status": "ok"}
