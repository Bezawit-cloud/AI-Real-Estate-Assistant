from fastapi import FastAPI

app = FastAPI(title="AI Real Estate Assistant")


@app.get("/health")
def health() -> dict[str, str]:
    # Uptime checks need a cheap endpoint that proves the process is up
    # without touching PostgreSQL or the LLM provider.
    return {"status": "ok"}
