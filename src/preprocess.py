"""Limpieza, eliminación de stopwords y lematización con spaCy."""

from __future__ import annotations

import re
import unicodedata

import spacy

URL_RE = re.compile(r"https?://\S+|www\.\S+")
EMAIL_RE = re.compile(r"\S+@\S+\.\S+")
NUMBER_RE = re.compile(r"\d+")
NON_WORD_RE = re.compile(r"[^a-záéíóúüñ\s]")
SPACES_RE = re.compile(r"\s+")

# Stopwords adicionales del dominio: verbos copulativos y palabras sin carga semántica
EXTRA_STOPWORDS = {
    "ser", "estar", "haber", "tener", "hacer", "poder", "deber", "ir", "dar",
    "muy", "mucho", "poco", "bastante", "demasiado", "también", "siempre",
    "nunca", "cada", "todo", "toda", "todos", "todas", "alguno", "alguna",
    "otro", "otra", "mismo", "misma", "cosa", "cosas", "tema", "temas",
    "clase", "clases", "semestre", "lapso", "universidad", "estudiante",
    "estudiantes", "profesor", "profesores", "docente", "docentes",
    "asignatura", "materia", "carrera", "facultad", "aula", "aulas",
    "ve", "vez", "hace", "hacen", "hacia", "desde", "hasta", "entre",
    "según", "durante", "mediante", "sobre", "tras", "ante", "bajo",
    "sí", "no", "ni", "sin", "tampoco", "pero", "aunque", "porque",
    "que", "cual", "cuales", "quien", "quienes", "como", "cuando", "donde",
    "más", "menos", "tan", "tanto", "así", "ya", "aún", "todavía",
    # pronombres que spaCy lematiza a formas raras ("él" por "el")
    "él", "ella", "ellos", "ellas", "él/ella", "se", "le", "les", "lo", "la",
    "los", "las", "un", "una", "unos", "unas", "su", "sus", "mi", "mis",
    # preposiciones y conjunciones que sobreviven a la lematización
    "a", "al", "de", "del", "el", "en", "con", "por", "para", "o", "u", "e",
    "y", "ni", "que", "como", "más", "pero", "sino", "porque", "pues",
}

_NLP = None


def get_nlp():
    """Carga spaCy una sola vez (tagger + lematizador, sin parser ni NER)."""
    global _NLP
    if _NLP is None:
        try:
            _NLP = spacy.load("es_core_news_sm", disable=["parser", "ner"])
        except OSError as exc:  # pragma: no cover - depende del entorno
            raise OSError(
                "Falta el modelo de spaCy. Ejecuta:\n"
                "  python -m spacy download es_core_news_sm"
            ) from exc
    return _NLP


def strip_accents(text: str) -> str:
    normalized = unicodedata.normalize("NFD", text)
    return "".join(ch for ch in normalized if unicodedata.category(ch) != "Mn")


def clean_text(text: str) -> str:
    """Minúsculas, sin URLs, correos, números ni puntuación."""
    text = text.lower()
    text = URL_RE.sub(" ", text)
    text = EMAIL_RE.sub(" ", text)
    text = NUMBER_RE.sub(" ", text)
    text = NON_WORD_RE.sub(" ", text)
    return SPACES_RE.sub(" ", text).strip()


def lemmatize(text: str, nlp=None) -> str:
    """Lematiza y descarta stopwords, tokens de 1 letra y signos."""
    nlp = nlp or get_nlp()
    doc = nlp(text)
    lemmas = []
    for token in doc:
        if token.is_stop or token.is_punct or token.is_space:
            continue
        lemma = token.lemma_.lower().strip()
        # spaCy a veces devuelve lemas con espacio ("extender él"): se toma la raíz.
        lemma = lemma.split()[0] if lemma else lemma
        if len(lemma) < 2 or lemma in EXTRA_STOPWORDS:
            continue
        if token.pos_ in {"DET", "PRON", "ADP", "CCONJ", "SCONJ", "AUX", "PART"}:
            continue
        if not lemma.replace(" ", "").isalpha():
            continue
        lemmas.append(lemma)
    return " ".join(lemmas)


def preprocess(text: str, nlp=None) -> str:
    return lemmatize(clean_text(text), nlp=nlp)
