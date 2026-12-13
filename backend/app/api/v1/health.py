"""Liveness and readiness.

`/health` answers "is the process up". `/ready` answers "can it actually serve",
which means checking the things it depends on. Orchestrators need both: a
process that is alive but cannot reach Ollama should not receive traffic.
"""

from __future__ import annotations

import httpx
from fastapi import APIRouter
from sqlalchemy import text

from app.core.deps import DbDep, SettingsDep

router = APIRouter(tags=["health"])


@router.get("/health", summary="Liveness probe")
def health(settings: SettingsDep) -> dict:
    return {"status": "ok", "app": settings.app_name, "env": settings.env}


@router.get("/ready", summary="Readiness probe: checks database and inference")
async def ready(db: DbDep, settings: SettingsDep) -> dict:
    checks: dict[str, str] = {}

    try:
        db.execute(text("SELECT 1"))
        checks["database"] = "ok"
    except Exception as exc:  # noqa: BLE001 - reported, not raised
        checks["database"] = f"error: {type(exc).__name__}"

    if settings.llm_backend == "ollama":
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                resp = await client.get(f"{settings.ollama_base_url}/api/tags")
                resp.raise_for_status()
                names = {m["name"] for m in resp.json().get("models", [])}
            checks["ollama"] = "ok"
            checks["chat_model"] = "ok" if settings.chat_model in names else "missing"
            checks["embed_model"] = (
                "ok"
                if any(n.split(":")[0] == settings.embed_model.split(":")[0] for n in names)
                else "missing"
            )
        except Exception as exc:  # noqa: BLE001
            checks["ollama"] = f"unreachable: {type(exc).__name__}"
    else:
        checks["llm_backend"] = settings.llm_backend

    ready_now = all(v == "ok" for v in checks.values())
    return {"ready": ready_now, "checks": checks}
