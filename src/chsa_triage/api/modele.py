"""Appel du modèle servi par vLLM, avec une sortie JSON contrainte."""

import json
from typing import Any, get_args

import httpx
from pydantic import BaseModel, ValidationError

from ..data.config import SYSTEME
from .schemas import Demande, Niveau

CONSIGNE = {
    "fr": "Évalue la priorité de ce patient aux urgences : urgence maximale (danger vital possible), urgence modérée "
    "(à voir rapidement) ou urgence différée (peut attendre). Explique ton choix en deux phrases simples.",
    "en": "Assess this emergency patient's priority: urgence maximale (possibly life-threatening), urgence modérée "
    "(to be seen soon) or urgence différée (can wait). Explain your choice in two simple sentences.",
}
FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "triage",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "explication": {"type": "string", "minLength": 10, "maxLength": 600},
                "niveau": {"type": "string", "enum": list(get_args(Niveau))},
            },
            "required": ["explication", "niveau"],
            "additionalProperties": False,
        },
    },
}


class ModeleIndisponible(Exception):  # noqa: N818
    """vLLM ne répond pas, répond trop tard ou renvoie une réponse inutilisable."""


class Avis(BaseModel):
    niveau: Niveau
    explication: str


def decrire(d: Demande) -> str:
    lignes = [CONSIGNE[d.langue], "", f"Symptômes : {d.symptomes}"]
    if d.age is not None or d.sexe:
        lignes.append(f"Patient : {d.sexe or 'sexe inconnu'}, {'âge inconnu' if d.age is None else f'{d.age} ans'}")
    if d.antecedents:
        lignes.append(f"Antécédents : {d.antecedents}")
    mesures = {k.replace("_", " "): v for k, v in d.constantes.model_dump().items() if v is not None}
    if mesures:
        lignes.append("Constantes : " + ", ".join(f"{k} {v}" for k, v in mesures.items()))
    if d.conscience_alteree is not None:
        lignes.append("Conscience : " + ("altérée" if d.conscience_alteree else "normale"))
    return "\n".join(lignes)


class ClientModele:
    def __init__(self, url: str, cle: str, nom: str, delai_s: float, transport: Any = None) -> None:
        self.nom = nom
        entetes = {"Authorization": f"Bearer {cle}"} if cle else {}
        self.http = httpx.AsyncClient(base_url=url, headers=entetes, timeout=delai_s, transport=transport)

    async def evaluer(self, d: Demande) -> Avis:
        corps = {
            "model": self.nom,
            "messages": [{"role": "system", "content": SYSTEME[d.langue]}, {"role": "user", "content": decrire(d)}],
            "temperature": 0,
            "max_tokens": 300,
            "response_format": FORMAT,
        }
        try:
            r = await self.http.post("/chat/completions", json=corps)
            r.raise_for_status()
            return Avis.model_validate(json.loads(r.json()["choices"][0]["message"]["content"]))
        except (httpx.HTTPError, KeyError, IndexError, TypeError, ValueError, ValidationError) as e:
            raise ModeleIndisponible(type(e).__name__) from e

    async def disponible(self) -> bool:
        try:
            r = await self.http.get("/models", timeout=3)
            return r.status_code == 200 and self.nom in {m["id"] for m in r.json()["data"]}
        except (httpx.HTTPError, KeyError, TypeError, ValueError):
            return False

    async def fermer(self) -> None:
        await self.http.aclose()
