"""Gráficas del proyecto."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

from .config import OUTPUT_DIR

COLORES = {
    "Positiva": "#2E7D32",
    "Negativa": "#C62828",
    "Neutra": "#616161",
}
AZUL = "#1F3A93"


def _save(fig, name: str) -> str:
    path = OUTPUT_DIR / name
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return str(path)


def plot_top_negativos(top_df: pd.DataFrame, name: str = "fig_negativos.png") -> str:
    fig, ax = plt.subplots(figsize=(9, 6))
    data = top_df.iloc[::-1]
    ax.barh(data["termino"], data["peso"], color=COLORES["Negativa"])
    ax.set_xlabel("Peso TF-IDF promedio")
    ax.set_title("15 términos y frases más relevantes en comentarios negativos")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    for y, value in enumerate(data["peso"]):
        ax.text(value, y, f" {value:.3f}", va="center", fontsize=8)
    return _save(fig, name)


def plot_terms_by_area(by_area: pd.DataFrame, name: str = "fig_areas.png") -> str:
    areas = list(dict.fromkeys(by_area["area"]))
    fig, axes = plt.subplots(1, len(areas), figsize=(4 * len(areas), 4.5), sharey=False)
    if len(areas) == 1:
        axes = [axes]

    for ax, area in zip(axes, areas):
        subset = by_area[by_area["area"] == area].sort_values("peso")
        ax.barh(subset["termino"], subset["peso"], color=AZUL)
        ax.set_title(area, fontsize=10)
        ax.tick_params(axis="y", labelsize=8)
        ax.grid(axis="x", linestyle="--", alpha=0.3)

    fig.suptitle("Términos más frecuentes por área (TF-IDF)", fontsize=12)
    return _save(fig, name)


def plot_confusion(matrix: pd.DataFrame, name: str = "fig_matriz_confusion.png") -> str:
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    im = ax.imshow(matrix.values, cmap="Blues")
    labels = list(matrix.index)
    ax.set_xticks(range(len(labels)), labels)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Polaridad calculada")
    ax.set_ylabel("Polaridad de referencia")
    ax.set_title("Matriz de confusión del análisis de sentimiento")

    for i in range(len(labels)):
        for j in range(len(labels)):
            value = matrix.values[i, j]
            ax.text(
                j, i, str(value), ha="center", va="center",
                color="white" if value > matrix.values.max() / 2 else "black",
                fontsize=12,
            )
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    return _save(fig, name)


def plot_distribution(df: pd.DataFrame, name: str = "fig_distribucion.png") -> str:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

    area_counts = df["area"].value_counts()
    axes[0].bar(area_counts.index, area_counts.values, color=AZUL)
    axes[0].set_title("Comentarios por área")
    axes[0].tick_params(axis="x", rotation=25, labelsize=8)
    axes[0].grid(axis="y", linestyle="--", alpha=0.3)

    pol_counts = df["polaridad_referencia"].value_counts().reindex(
        ["Positiva", "Negativa", "Neutra"]
    )
    axes[1].bar(
        pol_counts.index, pol_counts.values,
        color=[COLORES[p] for p in pol_counts.index],
    )
    axes[1].set_title("Comentarios por polaridad de referencia")
    axes[1].grid(axis="y", linestyle="--", alpha=0.3)

    return _save(fig, name)
