"""Formats d'entrée et de sortie de l'API."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from ..data.metadonnees import Constantes

Niveau = Literal["urgence maximale", "urgence modérée", "urgence différée"]
AVERTISSEMENT = "Prototype de recherche. Cette évaluation doit être confirmée par un soignant."


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Demande(_Strict):
    symptomes: str = Field(min_length=3, max_length=3000, description="description libre, sans nom ni coordonnées")
    age: int | None = Field(None, ge=0, le=120)
    sexe: Literal["F", "M"] | None = None
    antecedents: str = Field("", max_length=1000)
    constantes: Constantes = Field(default_factory=lambda: Constantes.model_validate({}))
    conscience_alteree: bool | None = None
    langue: Literal["fr", "en"] = "fr"


class Question(_Strict):
    cle: str
    texte: str


class ReponseQuestionnaire(_Strict):
    questions: list[Question] = Field(description="les plus utiles d'abord ; vide si rien ne manque")


class ReponseTriage(_Strict):
    id: str
    niveau: Niveau
    explication: str
    signes_alerte: list[str] = Field(description="règles de sécurité déclenchées")
    origine: Literal["modele", "regle", "regle_sans_modele"]
    niveau_modele: Niveau | None = Field(description="avis du modèle avant les règles")
    questions: list[Question]
    version_modele: str
    avertissement: str = AVERTISSEMENT


class Decision(_Strict):
    niveau_final: Niveau
    soignant: str = Field(pattern=r"^[A-Z0-9-]{3,20}$", description="code du soignant, jamais son nom")
    commentaire: str = Field("", max_length=1000)
