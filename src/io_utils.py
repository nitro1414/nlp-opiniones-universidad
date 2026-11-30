"""Carga del CSV con reparación de encoding.

El archivo entregado está guardado en Windows-1252 pero su contenido fue
codificado originalmente en UTF-8, por lo que aparece mojibake del tipo
"prÃ¡cticos". Aquí se detecta y se repara antes de analizar el texto.
"""

from __future__ import annotations

import re

import pandas as pd

from .config import DATA_PATH

MOJIBAKE_PATTERN = re.compile(r"[ÃÂ][\x80-\xBF]")


def _fix_mojibake(text: str) -> str:
    if not isinstance(text, str) or not MOJIBAKE_PATTERN.search(text):
        return text
    try:
        return text.encode("cp1252").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return text


def load_dataset(path=DATA_PATH) -> pd.DataFrame:
    """Lee el CSV probando UTF-8 y, si falla, Windows-1252."""
    try:
        df = pd.read_csv(path, encoding="utf-8")
    except UnicodeDecodeError:
        df = pd.read_csv(path, encoding="cp1252")

    for col in ("area", "comentario", "polaridad_referencia"):
        df[col] = df[col].astype(str).map(_fix_mojibake).str.strip()

    df["comentario"] = df["comentario"].str.replace(r"\s+", " ", regex=True)
    return df


def validate_dataset(df: pd.DataFrame) -> dict:
    """Devuelve un resumen de calidad de datos para el paso 1."""
    return {
        "filas": len(df),
        "columnas": list(df.columns),
        "vacios_por_columna": df.isna().sum().to_dict(),
        "comentarios_vacios": int((df["comentario"].str.len() == 0).sum()),
        "duplicados_id": int(df["id"].duplicated().sum()),
        "duplicados_comentario": int(df["comentario"].duplicated().sum()),
    }
