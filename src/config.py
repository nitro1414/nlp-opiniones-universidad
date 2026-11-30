"""Rutas y constantes del proyecto (siempre relativas al repositorio)."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "dataset_opiniones.csv"
OUTPUT_DIR = ROOT / "outputs"
ASSETS_DIR = ROOT / "assets"

OUTPUT_DIR.mkdir(exist_ok=True)

AREAS = [
    "Docencia",
    "Plataforma Virtual",
    "Infraestructura",
    "Atención Administrativa",
    "Biblioteca",
]

POLARIDADES = ["Positiva", "Negativa", "Neutra"]

# Umbral del score normalizado para decidir Positiva / Negativa / Neutra
UMBRAL_NEUTRO = 0.15

RANDOM_STATE = 42
