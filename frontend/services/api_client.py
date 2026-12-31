"""Runs the backend inside the Streamlit app instead of calling it over HTTP."""
import asyncio
import os
from types import SimpleNamespace
from typing import Any, Dict, List

import requests
import streamlit as st

_KEYS = ("GROQ_API_KEY", "SUPABASE_URL", "SUPABASE_KEY", "SUPABASE_JWT_SECRET")


def _load_secrets() -> None:
    try:
        for source in (st.secrets, st.secrets.get("supabase", {})):
            for key in _KEYS:
                if key in source:
                    os.environ[key] = str(source[key])
    except FileNotFoundError:
        pass  # local run without secrets.toml: .env is used instead


# Must run before the backend imports, because config reads these once.
_load_secrets()

from backend.api import auth, routes
from backend.core import config
from backend.models.schemas import AnalysisResponse


@st.cache_resource(show_spinner="Loading AI models (first time only)...")
def _models():
    import spacy
    from sentence_transformers import SentenceTransformer

    try:
        nlp = spacy.load(config.SPACY_MODEL_PRIMARY)
    except OSError:
        nlp = spacy.load(config.SPACY_MODEL_SECONDARY)
    embedder = SentenceTransformer(config.SENTENCE_TRANSFORMER_MODEL)
    return SimpleNamespace(nlp=nlp, embedder=embedder)


def _run(route, *args, token: str):
    try:
        user_id = auth.get_current_user(SimpleNamespace(credentials=token))
        return asyncio.run(route(*args, user_id=user_id))
    except Exception as exc:
        # The views already catch RequestException and show the message.
        raise requests.RequestException(getattr(exc, "detail", str(exc))) from exc


def health_check() -> Dict[str, Any]:
    return {"status": "healthy"}


def analyze_resume(resume_file, access_token: str, job_description: str = "") -> Dict[str, Any]:
    async def read():
        return resume_file.getvalue()

    upload = SimpleNamespace(filename=resume_file.name, read=read)
    request = SimpleNamespace(app=SimpleNamespace(state=_models()))
    result = _run(routes.analyze_resume, request, upload, job_description, token=access_token)
    return result.model_dump(mode="json")


def get_history(access_token: str) -> List[Dict[str, Any]]:
    return _run(routes.get_history, token=access_token)


def delete_history_entry(analysis_id: str, access_token: str) -> None:
    _run(routes.delete_history_entry, analysis_id, token=access_token)


def generate_pdf(analysis_data: Dict[str, Any], access_token: str) -> bytes:
    data = AnalysisResponse.model_validate(analysis_data)
    return _run(routes.generate_pdf, data, token=access_token).body


def get_history_pdf(analysis_id: str, access_token: str) -> bytes:
    return _run(routes.generate_history_pdf, analysis_id, token=access_token).body
