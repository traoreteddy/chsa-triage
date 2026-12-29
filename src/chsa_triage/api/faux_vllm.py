"""Faux serveur vLLM pour les tests d'intégration et la CI, sans GPU. Ne jamais déployer.

uvicorn chsa_triage.api.faux_vllm:app --port 8000
"""

import asyncio
import json
from collections.abc import AsyncIterator
from typing import Any

from fastapi import FastAPI
from fastapi.responses import StreamingResponse

app = FastAPI()
AVIS = {"explication": "Réponse simulée, sans aucune valeur médicale.", "niveau": "urgence modérée"}


@app.get("/health")
async def health() -> dict[str, str]:
    return {}


@app.get("/v1/models")
async def models() -> dict[str, Any]:
    return {"data": [{"id": "chsa-triage"}]}


@app.post("/v1/chat/completions")
async def completions(corps: dict[str, Any]) -> Any:
    if not corps.get("stream"):
        await asyncio.sleep(0.05)
        return {"choices": [{"message": {"content": json.dumps(AVIS, ensure_ascii=False)}}]}

    async def flux() -> AsyncIterator[str]:
        for _ in range(corps.get("max_tokens", 16)):
            await asyncio.sleep(0.002)
            yield f"data: {json.dumps({'choices': [{'delta': {'content': 'mot '}}]})}\n\n"
        yield f"data: {json.dumps({'choices': [], 'usage': {'completion_tokens': corps.get('max_tokens', 16)}})}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(flux(), media_type="text/event-stream")
