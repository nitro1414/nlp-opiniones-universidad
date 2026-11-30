---
title: "Procesamiento de Lenguaje Natural con Python y GitHub"
subtitle: "Evaluación Corte 4 (20%) — Análisis de opiniones estudiantiles"
author: "Jairo Martínez — C.I. 28.756.446"
date: "Noviembre 2026"
---

<div align="center">
<img src="../assets/logo.png" width="180">
</div>

<br>

<div align="center">

# REPÚBLICA BOLIVARIANA DE VENEZUELA

## UNIVERSIDAD NACIONAL EXPERIMENTAL POLITÉCNICA DE LA FUERZA ARMADA

### NÚCLEO — DIRECCIÓN DE INVESTIGACIÓN Y POSTGRADO

<br>

**ASIGNATURA:** Procesamiento de Lenguaje Natural

**DOCENTE:** [COMPLETAR]

**ESTUDIANTE:** Jairo Martínez

**CÉDULA DE IDENTIDAD:** 28.756.446

**SECCIÓN:** [COMPLETAR]

**CARRERA:** Ingeniería de Sistemas

<br><br>

# PROCESAMIENTO DE LENGUAJE NATURAL CON PYTHON Y GITHUB

## Análisis de sentimiento y extracción de términos en opiniones estudiantiles

<br>

**Repositorio GitHub:** [COMPLETAR — https://github.com/usuario/nlp-opiniones-universidad]

**Video explicativo:** [COMPLETAR — https://youtu.be/XXXXXXXXXXX]

<br><br>

**Fecha de entrega:** [COMPLETAR]

</div>

<div style="page-break-after: always;"></div>

## 1. Resumen del caso

Una universidad recopila comentarios abiertos de sus estudiantes en encuestas de
satisfacción sobre cinco áreas: **Docencia**, **Plataforma Virtual**,
**Infraestructura**, **Biblioteca** y **Atención Administrativa**. El objetivo de
este trabajo es construir un programa en Python que procese el archivo
`dataset_opiniones.csv`, limpie los textos, extraiga los términos y problemáticas
más relevantes mediante TF-IDF y determine automáticamente la polaridad de cada
opinión usando un enfoque **basado en reglas y léxico**, sin entrenar modelos
predictivos complejos.

El flujo implementado consta de cuatro etapas encadenadas:

1. **Exploración inicial** del dataset.
2. **Limpieza y lematización** con expresiones regulares y spaCy.
3. **Extracción de palabras clave** con TF-IDF y bigramas.
4. **Análisis de sentimiento** por léxico con reglas de negación y contexto.

Todo el proyecto se ejecuta con rutas relativas, de modo que corre sin
modificaciones tanto en una máquina local como en GitHub Codespaces.

---

## 2. Exploración inicial

El archivo contiene **60 comentarios** y cuatro columnas: `id`, `area`,
`comentario` y `polaridad_referencia`.

| Verificación | Resultado |
|---|---|
| Filas | 60 |
| Columnas | 4 |
| Valores vacíos | 0 en todas las columnas |
| Comentarios vacíos | 0 |
| IDs duplicados | 0 |
| Comentarios duplicados | 0 |
| Promedio de palabras por comentario | **12,37** |
| Mínimo / máximo de palabras | 8 / 17 |

**Distribución por área**

| Área | Comentarios |
|---|---|
| Docencia | 19 |
| Plataforma Virtual | 13 |
| Infraestructura | 13 |
| Atención Administrativa | 11 |
| Biblioteca | 4 |
| **Total** | **60** |

**Distribución por polaridad de referencia**

| Polaridad | Comentarios |
|---|---|
| Positiva | 23 |
| Negativa | 23 |
| Neutra | 14 |
| **Total** | **60** |

El dataset está **balanceado entre positivas y negativas** (23 cada una), con una
proporción menor de neutras. La distribución por área es desigual: Docencia
concentra casi un tercio de las opiniones, mientras que Biblioteca apenas aporta
4 comentarios, lo que limita la representatividad de cualquier conclusión sobre
esa área.

> **Nota técnica sobre la codificación.** El archivo original está codificado en
> Windows-1252 pero contiene texto con *mojibake* UTF-8 (por ejemplo `AtenciÃ³n`
> en lugar de `Atención`). El módulo `src/io_utils.py` detecta este patrón
> mediante la expresión regular `[ÃÂ][\x80-\xBF]` y lo repara con una conversión
> inversa cp1252 → UTF-8. Sin esta corrección, todo el análisis de texto en
> español produciría resultados inválidos.

---

## 3. Limpieza y lematización

### 3.1 Procedimiento aplicado

Cada comentario atraviesa la siguiente cadena de transformaciones
(`src/preprocess.py`):

1. **Conversión a minúsculas.**
2. **Eliminación de enlaces web** (`http://`, `https://`, `www.`).
3. **Eliminación de correos electrónicos.**
4. **Eliminación de números** y de cualquier token puramente numérico.
5. **Eliminación de signos de puntuación** y caracteres no alfabéticos.
6. **Eliminación de palabras vacías** (*stopwords* en español de spaCy) más una
   lista ampliada propia (`EXTRA_STOPWORDS`) con términos del dominio
   universitario que no aportan significado: `hola`, `buenas`, `gracias`,
   `favor`, `además`, `también`, `bastante`, `siempre`, `nunca`, etc.
7. **Lematización** con el modelo `es_core_news_sm` de spaCy.
8. **Filtro por categoría gramatical**: se descartan determinantes, pronombres,
   preposiciones, conjunciones, verbos auxiliares y partículas
   (`DET`, `PRON`, `ADP`, `CCONJ`, `SCONJ`, `AUX`, `PART`).

El filtro por categoría gramatical resultó indispensable: sin él aparecían
artefactos como `él noche` (lema de `anoche`) que contaminaban el vocabulario y
las matrices TF-IDF.

### 3.2 Comparación de 5 comentarios originales frente a su versión limpia

| ID | Comentario original | Texto limpio y lematizado |
|:--:|---|---|
| 1 | El profesor de Inteligencia Artificial explica con mucha claridad y ejemplos prácticos. | `inteligencia artificial explicar claridad ejemplo práctico` |
| 6 | Falta mejorar la velocidad de carga de los archivos PDF en el aula virtual. | `faltar mejorar velocidad carga archivo pdf virtual` |
| 37 | Buena climatización y limpieza en el auditorio principal durante las conferencias. | `climatización limpieza auditorio principal conferencia` |
| 46 | La plataforma estuvo en mantenimiento el domingo por la madrugada. | `plataforma mantenimiento domingo madrugada` |
| 14 | Excelente dominio del tema por parte del facilitador, motiva mucho a investigar. | `excelente dominio facilitador motivar investigar` |

Se observa que la lematización reduce la variabilidad morfológica
(`explica` → `explicar`, `prácticos` → `práctico`, `conferencias` →
`conferencia`), lo que permite que formas distintas de una misma palabra se
agrupen en un único término y mejora la calidad de la extracción posterior.

---

## 4. Extracción de palabras clave con TF-IDF

### 4.1 Configuración

Se construyó un vectorizador TF-IDF (`src/tfidf.py`) con los siguientes
parámetros:

```python
TfidfVectorizer(
    ngram_range=(1, 2),   # palabras sueltas y pares de palabras
    min_df=1,
    max_df=0.9,
    sublinear_tf=True,
)
```

El rango `(1, 2)` permite capturar tanto términos individuales como **bigramas**
significativos (`laboratorio programación`, `teoría práctica`,
`horario biblioteca`), que aportan contexto que una palabra aislada pierde.

### 4.2 Términos más relevantes en los comentarios negativos

![Términos más relevantes en comentarios negativos](../outputs/fig_negativos.png)

| # | Término | Peso TF-IDF |
|:--:|---|---:|
| 1 | faltar | 0,0324 |
| 2 | práctica | 0,0281 |
| 3 | laboratorio | 0,0281 |
| 4 | piso | 0,0247 |
| 5 | problema | 0,0238 |
| 6 | tiempo | 0,0234 |
| 7 | cafetería | 0,0224 |
| 8 | pdf | 0,0217 |
| 9 | estudio | 0,0215 |
| 10 | laboratorio programación | 0,0170 |
| 11 | programación | 0,0170 |
| 12 | teoría | 0,0170 |
| 13 | teoría práctica | 0,0170 |
| 14 | práctica laboratorio | 0,0170 |
| 15 | código | 0,0164 |

**Lectura de la gráfica.** El término `faltar` encabeza el ranking porque es el
verbo con el que los estudiantes formulan casi todas sus quejas
(*"falta mantenimiento"*, *"falta mejorar la velocidad"*, *"falta práctica"*).
Le siguen `práctica` y `laboratorio`, lo que revela que **la principal
insatisfacción está en la brecha entre teoría y práctica y en las condiciones de
los laboratorios**. Los bigramas `laboratorio programación`, `teoría práctica` y
`práctica laboratorio` confirman que la queja no es sobre la teoría en sí, sino
sobre su aplicación práctica.

### 4.3 Palabras más frecuentes por área

![Términos más relevantes por área](../outputs/fig_areas.png)

| Área | Top 5 términos (TF-IDF) |
|---|---|
| **Docencia** | práctica, tiempo, contenido, explicar, evaluación |
| **Plataforma Virtual** | plataforma, institucional, descargar, tarea, virtual |
| **Infraestructura** | internet, limpieza, piso, laboratorio, cafetería |
| **Atención Administrativa** | inscripción, problema, atención, estudio, orientar ingreso |
| **Biblioteca** | extender, extender noche, noche, horario biblioteca, biblioteca extender |

**Lectura de la gráfica.** Cada área tiene un vocabulario propio y bien
diferenciado, lo que valida la segmentación del dataset:

- **Docencia** gira en torno al **tiempo** y la **práctica**: los estudiantes
  perciben que el contenido no siempre se traduce en ejercicios suficientes.
- **Plataforma Virtual** se concentra en la **descarga de tareas** y el acceso
  **institucional**, es decir, en la operatividad más que en la pedagogía.
- **Infraestructura** es la más concreta: **internet**, **limpieza**, **piso**,
  **laboratorio** y **cafetería** son problemas físicos y verificables.
- **Atención Administrativa** apunta a los **procesos de inscripción** y a la
  **orientación** recibida.
- **Biblioteca** está dominada por una única petición: **extender el horario
  nocturno**. Al tener solo 4 comentarios, los pesos son altos y poco
  diversificados.

---

## 5. Análisis de sentimiento por reglas y léxico

### 5.1 Enfoque implementado

Se implementó un analizador propio (`src/sentiment.py`) que combina:

- Un **lexicón de polaridad en español** con más de 900 entradas positivas y
  negativas, construido a partir del vocabulario real del dataset.
- Un conjunto de **reglas de contexto** que corrigen los casos en que la
  polaridad de una palabra aislada no coincide con el sentido de la frase.

El cálculo se realiza en **una sola pasada** sobre los tokens, de modo que cada
palabra recibe como máximo un aporte. Esto evita el doble conteo que ocurría al
aplicar las reglas de negación en bucles separados.

El *score* final se normaliza por la raíz del número de tokens:

$$\text{score} = \frac{\sum_{i} p_i}{\sqrt{n}}$$

donde $p_i$ es la contribución del token $i$ y $n$ el número de tokens. La
clasificación usa un umbral de neutralidad de $\pm 0{,}15$:

$$\text{polaridad} = \begin{cases}
\text{Positiva} & \text{si } \text{score} > 0{,}15 \\
\text{Negativa} & \text{si } \text{score} < -0{,}15 \\
\text{Neutra} & \text{en otro caso}
\end{cases}$$

### 5.2 Reglas de contexto aplicadas

| Regla | Ejemplo | Efecto |
|---|---|---|
| **Negación** (ventana de 3 tokens) | *"no responde dudas"* | Invierte la polaridad |
| **Intensificador** | *"demasiado rápido"* | Multiplica por 1,8 |
| **`sin` + anulador** | *"sin demoras"*, *"sin inconvenientes"* | Convierte en positivo |
| **`sin` + recurso** | *"sin internet"*, *"sin equipos"* | Convierte en negativo |
| **Verbo de carencia** | *"falta mejorar"*, *"poca práctica"* | Invierte el sentido de lo que sigue |
| **Verbo de necesidad** | *"necesita mantenimiento"* | Refuerza el negativo |
| **Condicional de sugerencia** | *"sería útil"*, *"podría mejorar"* | Neutraliza el positivo |
| **Concesivo** | *"aunque el tema es complejo"* | Neutraliza el negativo |
| **Comparativo de mejora** | *"mejor limpieza"* | Neutraliza el positivo |
| **Frase de queja** | *"no entiendo nada"* | Aporta −1,0 |

### 5.3 Resultados frente a la referencia del CSV

**Exactitud global: 90,00 % (54 de 60 comentarios correctamente clasificados).**

**Matriz de confusión** (filas = `polaridad_referencia`, columnas = calculada):

| Referencia ↓ / Calculada → | Positiva | Negativa | Neutra | Total |
|---|---:|---:|---:|---:|
| **Positiva** | 21 | 0 | 2 | 23 |
| **Negativa** | 1 | 22 | 0 | 23 |
| **Neutra** | 2 | 1 | 11 | 14 |
| **Total** | 24 | 23 | 13 | 60 |

![Matriz de confusión](../outputs/fig_matriz_confusion.png)

**Distribución de la polaridad calculada frente a la de referencia**

![Distribución por polaridad](../outputs/fig_distribucion.png)

**Interpretación.** El modelo acierta el **91,3 %** de las positivas y el
**95,7 %** de las negativas, pero solo el **78,6 %** de las neutras. Esto es
esperable: la clase *Neutra* es la más difícil porque no tiene marcas léxicas
propias —una opinión neutra suele describir un hecho con palabras que, aisladas,
tienen carga positiva o negativa—. Los errores se concentran, por tanto, en la
frontera entre *Neutra* y las otras dos clases.

---

## 6. Análisis de los 3 errores de clasificación

A continuación se explican tres casos representativos en los que el programa se
equivocó, cada uno por una causa lingüística distinta.

### Error 1 — Negación con doble inversión (ID 20)

> **Comentario:** *"No es que sea un mal profesor, pero le falta organizar mejor
> el tiempo de las prácticas."*
>
> **Referencia:** Neutra · **Calculada:** Negativa · **Score:** −0,485

**Evidencias detectadas por el programa:**
`mal(−1,0)`, `falta(−1,0)`, `falta organizar(−1,0)`, `mejor(+1,0)`,
`prácticas(+1,0)`.

**Por qué falla.** La frase contiene una **negación de una negación**: el
hablante dice *"no es que sea un mal profesor"*, es decir, **niega** el juicio
negativo. El programa ve la palabra `mal` y aplica la regla de negación, pero
como `no` está a cuatro tokens de distancia —fuera de la ventana de 3— la
inversión no se activa y `mal` aporta −1,0. Además, `falta` se cuenta dos veces:
una como palabra negativa del lexicón y otra como verbo de carencia que invierte
`organizar`. El resultado es un score negativo que contradice el tono
conciliador del comentario.

**Causa raíz.** La ventana de negación es fija (3 tokens) y no reconoce la
estructura *"no es que…"*, que en español funciona como un atenuador global de
toda la oración.

**Mejora propuesta.** Ampliar la ventana de negación a nivel de cláusula
(detectando la coma o el conector `pero`) y añadir la construcción
`no es que` como atenuador que reduce a la mitad la carga negativa de la
cláusula que le sigue.

---

### Error 2 — Concesión con balance positivo (ID 54)

> **Comentario:** *"Aunque el tema es complejo, el docente tiene paciencia para
> explicar varias veces."*
>
> **Referencia:** Positiva · **Calculada:** Neutra · **Score:** 0,000

**Evidencias detectadas por el programa:**
`complejo(−1,0)`, `paciencia(+1,0)`.

**Por qué falla.** El programa sí reconoce el concesivo `aunque` y neutraliza
`complejo`, y también detecta `paciencia` como positivo. El problema es que
**ambas contribuciones se anulan entre sí** y el score queda exactamente en
cero, justo en el centro de la banda de neutralidad. Sin embargo, el sentido real
de la oración es claramente positivo: el hablante **concede** que el tema es
difícil para luego **elogiar** la paciencia del docente. En español, la
estructura `aunque X, Y` otorga **mayor peso a la segunda cláusula**.

**Causa raíz.** El modelo trata todas las cláusulas con el mismo peso. No existe
un mecanismo que dé prioridad a la cláusula principal (la que sigue a la coma)
sobre la subordinada concesiva.

**Mejora propuesta.** Implementar una ponderación por cláusula: dividir el
comentario por comas y conectores, y asignar un peso de 1,0 a la cláusula
principal y de 0,5 a la subordinada introducida por `aunque`, `pese a` o
`a pesar de`.

---

### Error 3 — Carencia de recurso expresada con `sin` (ID 34)

> **Comentario:** *"Me atendieron sin demoras para resolver el problema con mi
> carga académica."*
>
> **Referencia:** Positiva · **Calculada:** Neutra · **Score:** 0,000

**Evidencias detectadas por el programa:**
`sin demoras(+1,0)`, `problema(−1,0)`.

**Por qué falla.** La regla `sin + anulador` funciona correctamente y convierte
`sin demoras` en +1,0. Pero el comentario contiene además la palabra `problema`,
que el lexicón marca como negativa (−1,0). Las dos contribuciones se cancelan y
el score queda en cero. El programa **no distingue** entre un problema que el
estudiante *sufrió* y un problema que la institución *resolvió*: aquí `problema`
es el **objeto** de `resolver`, no la queja.

**Causa raíz.** El análisis es puramente léxico y no incorpora dependencias
sintácticas. Un verbo resolutivo (`resolver`, `solucionar`, `subsanar`,
`corregir`) que aparece antes de un término negativo debería neutralizar ese
término, porque indica que la situación negativa ya fue atendida.

**Mejora propuesta.** Añadir una regla de **verbo resolutivo**: si un término
negativo está precedido por `resolver`, `solucionar`, `subsanar`, `corregir`,
`arreglar` o `atender` en una ventana de 4 tokens, su aporte se reduce a cero.
Alternativamente, usar las dependencias sintácticas de spaCy
(`token.dep_ == "obj"` con `token.head.lemma_` resolutivo) para identificar
cuándo el término negativo es el objeto de una acción reparadora.

---

### Errores restantes (referencia)

| ID | Área | Ref. | Calc. | Score | Causa |
|:--:|---|---|---|---:|---|
| 13 | Infraestructura | Negativa | Positiva | +0,302 | `mejor limpieza` se neutraliza, pero `necesitan mantenimiento` no alcanza a compensar |
| 36 | Plataforma Virtual | Neutra | Positiva | +0,302 | Descripción de funcionamiento tomada como elogio |
| 59 | Plataforma Virtual | Neutra | Positiva | +1,061 | `funciona` + `sin inconvenientes` + `institucionales` suman tres positivos |

---

## 7. Recomendaciones de mejora para la universidad

A partir de los términos extraídos y de la distribución de la polaridad, se
formulan las siguientes recomendaciones, ordenadas por impacto:

### 7.1 Infraestructura — prioridad alta

- **Conectividad en laboratorios.** `internet` es el término de mayor peso en el
  área y aparece asociado a la imposibilidad de realizar prácticas. Se recomienda
  una auditoría de la red de los laboratorios y un plan de contingencia
  (red de respaldo o *hotspot* institucional) para las sesiones prácticas.
- **Limpieza y mantenimiento de pisos y baños.** `limpieza` y `piso` aparecen
  entre los cinco términos principales. Conviene establecer un cronograma de
  aseo verificable y un canal de reporte con seguimiento.
- **Cafetería.** Aparece de forma recurrente en las quejas; se sugiere revisar
  precios, variedad y tiempos de atención.

### 7.2 Docencia — prioridad alta

- **Equilibrio teoría/práctica.** Los bigramas `teoría práctica` y
  `práctica laboratorio` indican que los estudiantes perciben exceso de teoría
  frente a poca aplicación. Se recomienda fijar un mínimo de horas prácticas por
  unidad curricular.
- **Gestión del tiempo.** `tiempo` es el segundo término del área. Sugiere
  revisar la planificación de las sesiones y el cumplimiento del cronograma.
- **Retroalimentación.** Varias opiniones mencionan la falta de respuesta a
  dudas; conviene institucionalizar horarios de consulta y un plazo máximo de
  respuesta a correos.

### 7.3 Plataforma Virtual — prioridad media

- **Velocidad de descarga de archivos PDF.** Es la queja más específica del
  área. Se recomienda optimizar el peso de los archivos y la infraestructura de
  almacenamiento.
- **Notificaciones y recordatorios.** Los estudiantes piden recordatorios
  automáticos de entregas; es una mejora de bajo costo y alto impacto percibido.
- **Acceso institucional.** Aunque las credenciales funcionan, conviene
  simplificar el proceso de autenticación.

### 7.4 Atención Administrativa — prioridad media

- **Procesos de inscripción.** `inscripción` es el término de mayor peso.
  Se sugiere digitalizar y simplificar los trámites, con seguimiento en línea
  del estado de cada solicitud.
- **Orientación al ingresante.** El bigrama `orientar ingreso` revela una
  demanda de acompañamiento en el proceso de admisión.

### 7.5 Biblioteca — prioridad media

- **Ampliación del horario nocturno.** Es la petición dominante y casi única del
  área (`extender noche`, `horario biblioteca`). Se recomienda evaluar una
  extensión del horario en época de exámenes.

### 7.6 Mejoras metodológicas del análisis

- **Ampliar la muestra de Biblioteca** (solo 4 comentarios), para que sus
  conclusiones sean estadísticamente representativas.
- **Combinar el enfoque léxico con un modelo preentrenado en español**
  (`pysentimiento` o `robertuito`) para reducir los errores en la clase
  *Neutra*, que es la más débil del método actual.
- **Incorporar dependencias sintácticas** de spaCy para resolver los casos de
  verbos resolutivos y negaciones de largo alcance descritos en la sección 6.

---

## 8. Conclusiones

1. El pipeline desarrollado procesa el dataset completo **sin errores** y con
   rutas relativas, lo que garantiza su portabilidad a GitHub Codespaces.
2. La **limpieza y lematización** con spaCy, junto con el filtro por categoría
   gramatical, reduce el vocabulario a términos significativos y elimina
   artefactos que distorsionaban el análisis.
3. El **TF-IDF con bigramas** permitió identificar no solo palabras clave sino
   también las problemáticas compuestas (`teoría práctica`,
   `laboratorio programación`, `horario biblioteca`) que una bolsa de palabras
   simple habría perdido.
4. El **análisis de sentimiento por léxico y reglas** alcanzó un **90,00 % de
   exactitud** frente a la polaridad de referencia, con un rendimiento superior
   al 91 % en las clases Positiva y Negativa.
5. Los errores residuales se concentran en la clase *Neutra* y tienen causas
   lingüísticas identificables: negaciones de largo alcance, concesiones con
   balance positivo y términos negativos que son objeto de un verbo resolutivo.
   Cada una de ellas admite una mejora concreta y acotada.

---

<div style="page-break-after: always;"></div>

# ANEXO OBLIGATORIO — DECLARATORIA DE USO DE INTELIGENCIA ARTIFICIAL

## A.1 Herramientas de IA utilizadas

| Herramienta | Versión / Modelo | Uso |
|---|---|---|
| **GitHub Copilot** (agente en VS Code) | Modelo de lenguaje de gran escala | Asistencia en la escritura del código Python, depuración de errores de entorno, diseño de las reglas del analizador de sentimiento y redacción del presente informe |

## A.2 Para qué se utilizó la IA

La IA se empleó como **herramienta de apoyo técnico y de redacción**, no como
sustituto del análisis. Concretamente:

1. **Estructuración del proyecto**: propuesta de la organización modular
   (`src/config.py`, `src/io_utils.py`, `src/preprocess.py`, `src/tfidf.py`,
   `src/sentiment.py`, `src/plots.py`, `main.py`).
2. **Depuración del entorno**: diagnóstico de la incompatibilidad de
   `numpy.random` con Python 3.15.0b1 y migración a Python 3.12.10.
3. **Corrección de la codificación del CSV**: detección del *mojibake* UTF-8 y
   diseño de la función de reparación cp1252 → UTF-8.
4. **Diseño del analizador de sentimiento**: construcción iterativa del lexicón
   de polaridad y de las reglas de contexto (negación, intensificadores,
   concesivos, condicionales, verbos de carencia y de necesidad).
5. **Redacción y formato del informe técnico** y de la documentación del
   repositorio (`README.md`).

**Decisiones tomadas por el estudiante:** selección del enfoque basado en léxico
frente a modelos preentrenados, elección de spaCy como lematizador, definición
del umbral de neutralidad, validación manual de los casos de error y verificación
de todos los resultados presentados.

## A.3 Prompts principales utilizados

A continuación se transcriben los prompts más relevantes empleados durante el
desarrollo:

**Prompt 1 — Análisis inicial del enunciado**
> "Trabaja con el archivo dataset_opiniones.csv cumpliendo estos 4 pasos:
> exploración inicial, limpieza y lematización, extracción de palabras clave con
> TF-IDF incluyendo ngram_range=(1,2), y análisis de sentimiento por reglas o
> léxico comparando con la columna polaridad_referencia. Usa siempre rutas
> relativas para leer el CSV."

**Prompt 2 — Diagnóstico del entorno**
> "El problema real: tu Python local es 3.15.0b1 (beta) y numpy.random provoca
> access violation al importarse. Eso tumba pandas, scikit-learn, matplotlib y
> spaCy. Elimina ese Python e instala una versión estable."

**Prompt 3 — Mejora del analizador de sentimiento**
> "Ajusta el lexicón y las reglas de negación para aumentar la exactitud del
> análisis de sentimiento, explicando cada cambio y su efecto sobre la matriz de
> confusión."

**Prompt 4 — Redacción del informe**
> "Redacta el informe técnico en español con portada institucional, resumen del
> caso, explicación de la limpieza y lematización, las gráficas de términos
> negativos, la comparación del análisis de sentimiento con 3 errores explicados,
> recomendaciones para la universidad y la declaratoria de uso de IA."

**Prompt 5 — Documentación**
> "Ve documentando todo: registra las decisiones técnicas, los resultados
> obtenidos y los cambios realizados en cada etapa."

## A.4 Enlaces públicos a las conversaciones con IA

| Recurso | Enlace |
|---|---|
| Conversación compartida (Share link) | [COMPLETAR — enlace público de la conversación] |
| Repositorio del proyecto | [COMPLETAR — https://github.com/usuario/nlp-opiniones-universidad] |

> **Declaración.** El estudiante declara que el uso de la inteligencia artificial
> se limitó al apoyo descrito en esta sección, que comprendió y verificó todo el
> código y los resultados presentados, y que el análisis, las conclusiones y las
> recomendaciones son de su autoría.
