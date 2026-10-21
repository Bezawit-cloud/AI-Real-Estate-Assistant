from fastapi import FastAPI

from app.api.properties import router as properties_router

app = FastAPI(title="AI Real Estate Assistant")
app.include_router(properties_router)


@app.get("/health")
def health() -> dict[str, str]:
    # Uptime checks need a cheap endpoint that proves the process is up
    # without touching PostgreSQL or the LLM provider.
    return {"status": "ok"}
