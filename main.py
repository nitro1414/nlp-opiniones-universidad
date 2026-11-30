"""Pipeline completo de la Evaluación Corte 4 (20%).

Ejecutar desde la raíz del repositorio:

    python main.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

# La consola de Windows usa cp1252 por defecto y falla con tildes y flechas.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from src import plots, sentiment, tfidf
from src.config import OUTPUT_DIR, POLARIDADES
from src.io_utils import load_dataset, validate_dataset
from src.preprocess import get_nlp, preprocess


def separador(titulo: str) -> None:
    print("\n" + "=" * 70)
    print(titulo)
    print("=" * 70)


def paso_1_exploracion(df: pd.DataFrame) -> str:
    separador("PASO 1 — EXPLORACIÓN INICIAL")
    info = validate_dataset(df)

    lineas = ["PASO 1 — EXPLORACIÓN INICIAL", ""]
    lineas.append(f"Filas: {info['filas']}")
    lineas.append(f"Columnas: {', '.join(info['columnas'])}")
    lineas.append(f"Valores vacíos por columna: {info['vacios_por_columna']}")
    lineas.append(f"Comentarios vacíos: {info['comentarios_vacios']}")
    lineas.append(f"IDs duplicados: {info['duplicados_id']}")
    lineas.append(f"Comentarios duplicados: {info['duplicados_comentario']}")

    por_area = df["area"].value_counts()
    por_pol = df["polaridad_referencia"].value_counts().reindex(POLARIDADES).fillna(0).astype(int)
    palabras = df["comentario"].str.split().str.len()
    promedio = palabras.mean()

    lineas += ["", "Comentarios por área:"]
    lineas += [f"  - {area}: {n}" for area, n in por_area.items()]
    lineas += ["", "Comentarios por polaridad:"]
    lineas += [f"  - {pol}: {n}" for pol, n in por_pol.items()]
    lineas += [
        "",
        f"Promedio de palabras por comentario: {promedio:.2f}",
        f"Mínimo: {palabras.min()} | Máximo: {palabras.max()}",
    ]

    texto = "\n".join(lineas)
    print(texto)
    (OUTPUT_DIR / "01_resumen_exploracion.txt").write_text(texto, encoding="utf-8")
    plots.plot_distribution(df)
    return texto


def paso_2_limpieza(df: pd.DataFrame) -> pd.DataFrame:
    separador("PASO 2 — LIMPIEZA Y LEMATIZACIÓN")
    nlp = get_nlp()
    df = df.copy()
    df["texto_limpio"] = [preprocess(t, nlp=nlp) for t in df["comentario"]]

    muestra = df.sample(5, random_state=42)[["id", "comentario", "texto_limpio"]]
    muestra.to_csv(OUTPUT_DIR / "02_tabla_limpieza.csv", index=False, encoding="utf-8-sig")

    print("Comparación de 5 comentarios (original → limpio):\n")
    for _, row in muestra.iterrows():
        print(f"[{row['id']}] ORIGINAL: {row['comentario']}")
        print(f"     LIMPIO  : {row['texto_limpio']}\n")

    vacios = int((df["texto_limpio"].str.len() == 0).sum())
    print(f"Comentarios que quedaron sin tokens tras la limpieza: {vacios}")
    return df


def paso_3_tfidf(df: pd.DataFrame) -> None:
    separador("PASO 3 — EXTRACCIÓN DE PALABRAS CLAVE (TF-IDF)")

    negativos = df[df["polaridad_referencia"] == "Negativa"]
    top_neg = tfidf.top_terms(negativos["texto_limpio"], top_n=15)
    top_neg.to_csv(OUTPUT_DIR / "03_top_negativos.csv", index=False, encoding="utf-8-sig")
    plots.plot_top_negativos(top_neg)

    print("Top 15 términos/frases en comentarios NEGATIVOS:")
    print(top_neg.to_string(index=False))

    by_area = tfidf.top_terms_by_area(df, top_n=5)
    by_area.to_csv(OUTPUT_DIR / "03_top_por_area.csv", index=False, encoding="utf-8-sig")
    plots.plot_terms_by_area(by_area)

    print("\nTop 5 términos por área:")
    for area, grupo in by_area.groupby("area", sort=False):
        terminos = ", ".join(grupo["termino"].tolist())
        print(f"  - {area}: {terminos}")


def paso_4_sentimiento(df: pd.DataFrame) -> pd.DataFrame:
    separador("PASO 4 — ANÁLISIS DE SENTIMIENTO POR LÉXICO")

    result = sentiment.analyze(df)
    columnas = [
        "id", "area", "comentario", "polaridad_referencia",
        "score", "polaridad_calculada", "acierto", "evidencias",
    ]
    result[columnas].to_csv(
        OUTPUT_DIR / "04_sentimiento_vs_referencia.csv",
        index=False,
        encoding="utf-8-sig",
    )

    matrix = sentiment.confusion_matrix_df(result)
    matrix.to_csv(OUTPUT_DIR / "04_matriz_confusion.csv", encoding="utf-8-sig")
    plots.plot_confusion(matrix)

    accuracy = result["acierto"].mean()
    print(f"Exactitud global: {accuracy:.2%} ({result['acierto'].sum()}/{len(result)})")
    print("\nMatriz de confusión (filas = referencia, columnas = calculada):")
    print(matrix.to_string())

    errores = result[~result["acierto"]].copy()
    errores["distancia"] = (errores["score"]).abs()
    errores = errores.sort_values("distancia", ascending=False)

    lineas = ["# Análisis de los errores de clasificación", ""]
    lineas.append(f"Exactitud global: **{accuracy:.2%}** ({result['acierto'].sum()}/{len(result)}).")
    lineas.append(f"Total de errores: **{len(errores)}**.")
    lineas.append("")
    lineas.append("| ID | Área | Referencia | Calculada | Score | Comentario |")
    lineas.append("|----|------|-----------|-----------|-------|------------|")
    for _, row in errores.iterrows():
        lineas.append(
            f"| {row['id']} | {row['area']} | {row['polaridad_referencia']} | "
            f"{row['polaridad_calculada']} | {row['score']:+.3f} | {row['comentario']} |"
        )
    (OUTPUT_DIR / "05_errores_analisis.md").write_text("\n".join(lineas), encoding="utf-8")

    print(f"\nErrores detectados: {len(errores)}")
    for _, row in errores.head(10).iterrows():
        print(
            f"  [{row['id']}] ref={row['polaridad_referencia']} "
            f"calc={row['polaridad_calculada']} score={row['score']:+.3f} → {row['comentario']}"
        )
    return result


def main() -> None:
    df = load_dataset()
    paso_1_exploracion(df)
    df = paso_2_limpieza(df)
    paso_3_tfidf(df)
    paso_4_sentimiento(df)
    separador("PROCESO FINALIZADO")
    print(f"Resultados guardados en: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
