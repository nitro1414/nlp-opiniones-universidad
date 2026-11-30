# Análisis de Opiniones Estudiantiles con NLP

Evaluación Corte 4 (20%) — **Procesamiento de Lenguaje Natural con Python y GitHub**.

Pipeline en Python que procesa el archivo `data/dataset_opiniones.csv` (60 comentarios
abiertos de encuestas de docencia, plataforma virtual, infraestructura, biblioteca y
atención administrativa) para limpiar los textos, extraer los términos más relevantes y
analizar el sentimiento **sin entrenar modelos predictivos**.

---

## Contenido del repositorio

```
.
├── data/
│   └── dataset_opiniones.csv      # Dataset de entrada (60 comentarios)
├── src/
│   ├── config.py                  # Rutas relativas y constantes
│   ├── io_utils.py                # Carga del CSV y validación de datos
│   ├── preprocess.py              # Limpieza + lematización (spaCy)
│   ├── tfidf.py                   # Vectorización TF-IDF con bigramas
│   ├── sentiment.py               # Análisis de sentimiento por léxico + negaciones
│   └── plots.py                   # Generación de las gráficas
├── outputs/                       # Resultados generados al ejecutar
├── assets/logo.png                # Logo institucional (portada del informe)
├── informe/informe_tecnico.md     # Informe técnico
├── main.py                        # Punto de entrada del pipeline
├── requirements.txt
└── README.md
```

---

## Cómo ejecutarlo

### Opción 1 — GitHub Codespaces (recomendado)

1. Abre el repositorio en GitHub.
2. Botón **Code → Codespaces → Create codespace on main**.
3. En la terminal integrada:

```bash
pip install -r requirements.txt
python -m spacy download es_core_news_sm
python main.py
```

### Opción 2 — Local

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
python -m spacy download es_core_news_sm
python main.py
```

> Todas las rutas del proyecto son **relativas** (`Path(__file__).resolve().parent.parent`),
> por lo que el código corre igual en la nube o en local sin modificar nada.

---

## Qué hace el programa

### Paso 1 — Exploración inicial
Carga el CSV, verifica valores vacíos y duplicados, cuenta los comentarios por área y por
polaridad, y calcula el promedio de palabras por comentario.

**Salida:** `outputs/01_resumen_exploracion.txt`, `outputs/fig_distribucion.png`

### Paso 2 — Limpieza y lematización
- Minúsculas
- Eliminación de URLs, correos, números y signos de puntuación
- Eliminación de *stopwords* en español + lista propia del dominio universitario
- Lematización con **spaCy** (`es_core_news_sm`)

**Salida:** `outputs/02_tabla_limpieza.csv` (5 comentarios originales vs. limpios)

### Paso 3 — Extracción de palabras clave (TF-IDF)
Vectorización con `ngram_range=(1, 2)`, `sublinear_tf=True`, `min_df=1`, `max_df=0.9`.

**Salida:**
- `outputs/03_top_negativos.csv` + `outputs/fig_negativos.png` — 15 términos/frases más
  relevantes en los comentarios negativos.
- `outputs/03_top_por_area.csv` + `outputs/fig_areas.png` — términos más frecuentes por área.

### Paso 4 — Análisis de sentimiento por reglas/léxico
Se implementó un **lexicón de polaridad en español** (palabras positivas y negativas con
peso) combinado con reglas de:
- **Negación**: una palabra negadora (`no`, `nunca`, `nada`, `tampoco`, `sin`…) invierte la
  polaridad de los 3 tokens siguientes.
- **Intensificadores**: `muy`, `bastante`, `demasiado`, `super`… multiplican el peso.
- **Normalización** del score por `len(tokens)**0.5` y umbral neutro de ±0.15.

**Salida:**
- `outputs/04_sentimiento_vs_referencia.csv` — comparación con `polaridad_referencia`
- `outputs/04_matriz_confusion.csv` + `outputs/fig_matriz_confusion.png`
- `outputs/05_errores_analisis.md` — listado de los casos mal clasificados

---

## Resultados principales

| Métrica | Valor |
|---|---|
| Comentarios analizados | 60 |
| Áreas | 5 |
| Exactitud del clasificador por léxico | ver `outputs/04_matriz_confusion.csv` |

Las gráficas y tablas completas se regeneran cada vez que se ejecuta `python main.py`.

---

## Tecnologías

- Python 3.10+
- pandas
- scikit-learn (TF-IDF)
- spaCy + `es_core_news_sm` (lematización en español)
- matplotlib (visualizaciones)

---

## Autor

**Jairo Martínez** — C.I. 28.756.446
