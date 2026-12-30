# syntax=docker/dockerfile:1
# Image de l'API seulement : ni modèle, ni données, ni secret. vLLM tourne dans son image officielle.
FROM python:3.13-slim AS dependances
COPY --from=ghcr.io/astral-sh/uv:0.11 /uv /bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv uv sync --locked --only-group api

FROM python:3.13-slim
# Relie l'image publiée au dépôt : sans ce lien, GitHub peut refuser la publication.
LABEL org.opencontainers.image.source="https://github.com/traoreteddy/chsa-triage"
ENV PATH=/app/.venv/bin:$PATH PYTHONPATH=/app/src PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
RUN install -d -o 10001 -g 10001 /donnees
WORKDIR /app
COPY --from=dependances /app/.venv .venv
COPY src/chsa_triage/__init__.py src/chsa_triage/__init__.py
COPY src/chsa_triage/api src/chsa_triage/api
COPY src/chsa_triage/data/__init__.py src/chsa_triage/data/config.py src/chsa_triage/data/identifiants.py \
     src/chsa_triage/data/metadonnees.py src/chsa_triage/data/
USER 10001:10001
VOLUME /donnees
EXPOSE 8080
HEALTHCHECK --interval=15s --timeout=3s --start-period=10s \
    CMD ["python", "-c", "import urllib.request as u; u.urlopen('http://127.0.0.1:8080/sante', timeout=2)"]
# Un seul processus : le journal d'audit est chaîné, il n'accepte qu'un écrivain.
CMD ["uvicorn", "chsa_triage.api.application:creer", "--factory", "--host", "0.0.0.0", "--port", "8080", \
     "--proxy-headers", "--forwarded-allow-ips", "*", "--no-server-header"]
