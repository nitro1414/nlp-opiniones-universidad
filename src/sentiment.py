"""Análisis de sentimiento por léxico en español con reglas de negación."""

from __future__ import annotations

import re

import pandas as pd

from .config import UMBRAL_NEUTRO
from .preprocess import strip_accents

POSITIVAS = {
    "excelente", "bueno", "buena", "buen", "claro", "clara", "amable",
    "rápida", "cómodo", "cómoda", "intuitivo", "intuitiva", "fácil", "seguro",
    "segura", "útil", "dinámico", "dinámica", "participativo", "participativa",
    "puntual", "actualizado", "actualizada", "actualizados",
    "actualizadas", "eficiente", "eficaz", "mejora", "mejor",
    "mejores", "gusta", "gustan", "agradable", "satisfecho", "satisfactoria",
    "satisfactorio", "recomendable", "recomiendo", "felicitar", "felicitaciones",
    "gracias", "motiva", "motivador", "motivadora", "paciencia", "dominio",
    "claridad", "calidad", "buenísimo", "excelentes", "positivo", "positiva",
    "correcto", "correcta", "funciona", "funcionó", "funcionan",
    "funcionando", "resuelve", "resolvió", "solución", "soluciona", "ayuda",
    "ayudan", "ayudó", "apoya", "apoyo", "acompañamiento", "orienta", "orientar",
    "orientación", "disposición", "ágil", "ágiles", "limpio", "limpia",
    "silencioso", "silenciosa", "silenciosas", "amplio", "amplia",
    "accesible", "disponible", "disponibles", "completo", "completa",
    "enriquece", "enriquecer", "enriquecedor", "fomenta", "fomentar", "crítico",
    "crítica", "debate", "investigar", "investigación", "práctico",
    "ejemplos", "ejemplo", "entusiasmo", "interés", "interesante",
    "ventajas", "fortaleza", "fortalezas", "logro", "logros", "éxito",
    "exitoso", "exitosa", "cumplió", "cumplen", "cumplimiento",
    "sin errores", "sin inconvenientes", "sin demoras", "a tiempo",
    "buena disposición", "buen acompañamiento", "gran calidad",
    # --- Ampliación léxica basada en el vocabulario real del dataset ---
    "buenas", "buenos", "excelentemente", "adecuado", "adecuada", "adecuados",
    "adecuadas", "suficiente", "suficientes", "moderno", "moderna", "modernos",
    "modernas", "nuevo", "nueva", "nuevos", "nuevas", "renovado", "renovada",
    "equipado", "equipada", "iluminado", "iluminada", "ventilado", "ventilada",
    "climatizado", "climatizada", "ordenado", "ordenada", "aseado", "aseada",
    "puntualidad", "puntualmente", "cumplido", "cumplida", "respetuoso",
    "respetuosa", "dedicado", "dedicada", "comprometido", "comprometida",
    "preparado", "preparada", "capacitado", "capacitada", "actualización",
    "innovador", "innovadora", "creativo", "creativa", "motivación",
    "motivante", "entretenido", "entretenida", "ameno", "amena", "fluido",
    "fluida", "comprensible", "entendible", "sencillo", "sencilla",
    "práctico", "aplicado", "aplicada", "real", "reales",
    "relevante", "relevantes", "pertinente", "pertinentes", "completo",
    "completos", "completas", "variado", "variada", "variados", "variadas",
    "abundante", "abundantes", "generoso", "generosa", "cómodamente",
    "rápidamente", "eficiencia", "agilidad", "satisfacción", "bienestar",
    "comodidad", "tranquilidad", "seguridad", "confianza", "confiable",
    "estable", "estables", "estabilidad", "disponibilidad", "cobertura",
    "alcance", "resuelto", "resueltos", "resueltas", "atendido", "atendida",
    "atendidos", "atendidas", "solventado", "solventada", "subsanado",
    "subsanada", "corregido", "corregida", "mejorado", "mejorada",
    "optimizado", "optimizada", "integrado", "integrada", "recordatorio",
    "reserva", "reservar", "catálogo", "digital", "digitales", "en línea",
    "institucional", "institucionales",
    "compañeras", "colaboración", "colaborar",    "participación", "participar", "aprendizaje", "aprender", "comprender",
    "entender", "dominio", "experiencia", "experiencias", "recomendación",
    "recomendaciones", "sugerencia", "sugerencias", "propuesta", "propuestas",
    "iniciativa", "iniciativas", "reconocimiento", "reconocer", "destacar",
    "destacable", "sobresaliente", "sobresalientes", "notable", "notables",
    "óptimo", "óptima", "óptimos", "óptimas", "ideal", "ideales",
    "perfecto", "perfecta", "perfectos", "perfectas", "impecable",
    "impecables", "ejemplar", "ejemplares", "admirable", "admirables",
    "valioso", "valiosa", "valiosos", "valiosas", "provechoso", "provechosa",
    "productivo", "productiva", "fructífero", "fructífera", "gratificante",
    "gratificantes", "placentero", "placentera", "cordial", "cordialidad",
    "cortés", "cortesía", "gentil", "gentileza", "solidario", "solidaria",
    "empático", "empática", "empatía", "tolerante", "tolerancia",
    "flexible", "flexibilidad", "accesibilidad", "inclusivo", "inclusiva",
    "equitativo", "equitativa", "transparente", "transparencia", "claro",
    "claros", "claras", "preciso", "precisa", "precisos", "precisas",
    "detallado", "detallada", "estructurado", "estructurada", "organizado",
    "organizada", "planificado", "planificada", "coherente", "coherentes",
    "congruente", "congruentes", "lógico", "lógica", "razonable", "razonables",
    "justo", "justa", "justos", "justas", "equilibrado", "equilibrada",
    "apropiado", "apropiada", "idóneo", "idónea", "conveniente", "convenientes",
    "favorable", "favorables", "beneficioso", "beneficiosa", "provecho",
    "rendimiento", "desempeño", "progreso", "avance", "avances", "mejoras",
    "crecimiento", "desarrollo", "fortalecimiento", "consolidación",
    "consolidado", "consolidada", "reforzado", "reforzada", "potenciado",
    "potenciada", "impulsado", "impulsada", "promovido", "promovida",
    "incentivo", "incentivos", "estímulo", "estímulos", "motivado",
    "motivada", "entusiasta", "entusiastas", "compromiso", "responsabilidad",
    "responsable", "responsables", "cumplidores", "cumplidora",
    "exigente", "exigentes", "riguroso", "rigurosa", "profesional",
    "profesionales", "profesionalismo", "ética", "ético", "ética",
    "respeto", "respetuosos", "amabilidad", "amablemente", "atento",
    "atenta", "atentos", "atentas", "servicial", "serviciales", "dispuesto",
    "dispuesta", "dispuestos", "dispuestas", "colaborador", "colaboradora",
    "colaboradores", "colaboradoras", "eficaces", "efectivo", "efectiva",
    "efectivos", "efectivas", "efectividad", "productividad", "rentable",
    "rentables", "ventajoso", "ventajosa", "provechosamente", "gratamente",
    "sorprendente", "sorprendentes", "satisfactorios", "satisfactorias",
    "satisfechos", "satisfechas", "contento", "contenta", "contentos",
    "contentas", "alegre", "alegres", "feliz", "felices", "orgulloso",
    "orgullosa", "agradecido", "agradecida", "agradecidos", "agradecidas",
    "agradecimiento", "reconocido", "reconocida", "valorado", "valorada",
    "apreciado", "apreciada", "estimado", "estimada", "querido", "querida",
}

NEGATIVAS = {
    "malo", "mala", "mal", "malos", "malas", "pésimo", "pésima", "pésimos",
    "pésimas", "terrible", "horrible", "frustrante", "frustración", "frustra",
    "lento", "lenta", "lentos", "lentas", "lentitud", "retraso", "retrasos",
    "retrasado", "retrasada", "tarde", "tardío", "tardía", "demora", "demoras",
    "error", "errores", "falla", "fallas", "falló", "fallan", "fallando",
    "problema", "problemas", "inconveniente", "inconvenientes", "dificultad",
    "dificultades", "confuso", "confusa", "confusas", "confusos",
    "contradictorio", "contradictorias", "inestable", "inestables",
    "deteriorado", "deteriorada", "deterioradas", "incómodo", "incómoda",
    "incómodas", "sucio", "sucia", "sucios", "sucias", "ruido", "ruidoso",
    "ruidosa", "caro", "cara", "caros", "caras", "alto", "altos", "altas",
    "desactualizado", "desactualizada", "desactualizados", "desactualizadas",
    "obsoleto", "obsoleta", "falta", "faltan", "faltó", "faltando", "carece",
    "carencia", "deficiente", "deficiencia", "deficiencias", "insuficiente",
    "insuficientes", "escaso", "escasa", "limitado", "limitada", "pequeño",
    "pequeña", "estrecho", "estrecha", "cae", "caer", "caída", "colapsa",
    "colapsó", "bloquea", "bloqueado", "bloqueada", "infinitamente",
    "interrumpe", "interrumpir", "interrumpen", "molesta", "molesto",
    "inútil", "inútiles", "nadie", "nunca", "imposible", "pierde", "perder",
    "pérdida", "queja", "quejas", "reclamo", "reclamos", "insatisfecho",
    "insatisfacción", "descontento", "desagradable", "desorden", "desordenado",
    "desorganizado", "desorganizada", "desorganización", "falta de",
    "no funciona", "no funcionan", "no responde", "no contestan", "no pude",
    "no entiendo", "no sirve", "no hay", "no tiene", "no llega", "no llegan",
    "no entiende", "no entienden", "no comprendo", "no comprenden",
    "no aprendo", "no aprenden", "no avanzo", "no avanzan", "no rinde",
    "no rinden", "no alcanza", "no alcanzan", "no cubre", "no cubren",
    "no explica", "no explican", "no enseña", "no enseñan", "no orienta",
    "no orientan", "no guía", "no guían", "no acompaña", "no acompañan",
    "no evalúa", "no evalúan", "no corrige", "no corrigen", "no retroalimenta",
    "no retroalimentan", "no motiva", "no motivan", "no inspira", "no inspiran",
    "no domina", "no dominan", "no sabe", "no saben", "no conoce",
    "no conocen", "no prepara", "no preparan", "no capacita", "no capacitan",
    "no actualiza", "no actualizan", "no innova", "no innovan",
    "no respeta", "no respetan", "no cumple", "no cumplen", "no llega a tiempo",
    "no llegan a tiempo", "no entrega", "no entregan", "no publica",
    "no publican", "no sube", "no suben", "no carga", "no cargan",
    "no abre", "no abren", "no descarga", "no descargan", "no instala",
    "no instalan", "no permite", "no permiten", "no deja", "no dejan",
    "no reconoce", "no reconocen", "no valida", "no validan", "no guarda",
    "no guardan", "no envía", "no envían", "no recibe", "no reciben",
    "no notifica", "no notifican", "no avisa", "no avisan", "no informa",
    "no informan", "no comunica", "no comunican", "no coordina",
    "no coordinan", "no planifica", "no planifican", "no organiza",
    "no organizan", "no supervisa", "no supervisan", "no controla",
    "no controlan", "no atiende", "no atienden", "no contesta",
    "no contestan", "no soluciona", "no solucionan", "no resuelve",
    "no resuelven", "no arregla", "no arreglan", "no repara", "no reparan",
    "no mantiene", "no mantienen", "no limpia", "no limpian", "no asea",
    "no asean", "no ventila", "no ventilan", "no climatiza", "no climatizan",
    "no ilumina", "no iluminan", "no equipa", "no equipan", "no invierte",
    "no invierten", "no asigna", "no asignan", "no contrata", "no contratan",
    "no capacita al personal", "no hay personal capacitado",
    "no hay personal suficiente", "no hay docentes suficientes",
    "no hay equipos suficientes", "no hay aulas suficientes",
    "no hay laboratorios suficientes", "no hay computadoras",
    "no hay computadores", "no hay proyectores", "no hay sillas",
    "no hay mesas", "no hay pupitres", "no hay pizarras", "no hay marcadores",
    "no hay material", "no hay materiales", "no hay libros",
    "no hay bibliografía", "no hay bases de datos", "no hay suscripciones",
    "no hay acceso a", "no hay conectividad", "no hay red", "no hay servidores",
    "no hay plataforma", "no hay sistema", "no hay software",
    "no hay licencias", "no hay presupuesto para", "no hay partida",
    "no hay planificación", "no hay cronograma", "no hay calendario",
    "no hay horario", "no hay horarios", "no hay turnos", "no hay cupos",
    "no hay vacantes", "no hay oferta", "no hay demanda", "no hay respuesta",
    "no hay respuestas", "no hay seguimiento", "no hay control",
    "no hay evaluación", "no hay retroalimentación", "no hay tutoría",
    "no hay asesoría", "no hay acompañamiento", "no hay orientación",
    "no hay información", "no hay claridad", "no hay transparencia",
    "no hay comunicación", "no hay coordinación", "no hay organización",
    "no hay orden", "no hay limpieza", "no hay higiene", "no hay agua",
    "no hay luz", "no hay aire", "no hay ventilación", "no hay climatización",
    "no hay mantenimiento", "no hay reparaciones", "no hay seguridad",
    "no hay vigilancia", "no hay cámaras", "no hay señalización",
    "no hay rampas", "no hay accesibilidad", "no hay inclusión",
    "no hay equidad", "no hay justicia", "no hay ética", "no hay respeto",
    "no hay compromiso", "no hay responsabilidad", "no hay interés",
    "no hay motivación", "no hay participación", "no hay colaboración",
    "no hay integración", "no hay innovación", "no hay actualización",
    "no hay capacitación", "no hay formación", "no hay investigación",
    "no hay extensión", "no hay vinculación", "no hay proyección",
    "no hay gestión", "no hay administración", "no hay liderazgo",
    "no hay dirección", "no hay rumbo", "no hay norte", "no hay futuro",
    "no hay esperanza", "no hay solución", "no hay salida", "no hay opción",
    "no hay alternativa", "no hay manera", "no hay forma", "no hay modo",
    "no hay caso", "no hay razón", "no hay motivo", "no hay justificación",
    "no hay excusa", "no hay pretexto", "no hay disculpa",
    "no hay reconocimiento", "no hay valoración", "no hay apoyo",
    "no hay respaldo", "no hay acompañamiento", "no hay seguimiento",
    "sin solución", "sin respuesta", "sin internet", "sin acceso",
    "poca variedad", "poca práctica", "mala atención", "mal servicio",
    "poca teoría", "poca profundidad", "poca exigencia", "poca rigurosidad",
    "poca seriedad", "poca responsabilidad", "poca dedicación",
    "poca preparación", "poca capacitación", "poca experiencia",
    "poca paciencia", "poca empatía", "poca comunicación",
    "poca coordinación", "poca organización", "poca planificación",
    "poca transparencia", "poca claridad", "poca información",
    "poca orientación", "poca asesoría", "poca tutoría",
    "poca retroalimentación", "poca evaluación", "poca exigencia académica",
    "poco contenido", "poco material", "poco material didáctico",
    "poco equipamiento", "poco mobiliario", "poco presupuesto",
    "poco personal", "poco mantenimiento", "poco interés",
    "poco compromiso", "poco esfuerzo", "poco tiempo", "poco espacio",
    "poco claro", "poco clara", "poco útil", "poco accesible",
    "poco amable", "poco puntual", "poco profesional", "poco preparado",
    "poco capacitado", "poco organizado", "poco flexible",
    "poco transparente", "poco riguroso", "poco exigente",
    "demasiada teoría", "demasiado teórico", "demasiado teórica",
    "demasiada carga", "demasiadas tareas", "demasiados trabajos",
    "demasiadas evaluaciones", "demasiados exámenes", "demasiada exigencia",
    "demasiada presión", "demasiado rápido", "demasiado rápida",
    "demasiado lento", "demasiado lenta", "demasiado caro",
    "demasiado cara", "demasiado alto", "demasiado alta",
    "demasiado difícil", "demasiado complejo", "demasiado compleja",
    "demasiado extenso", "demasiado extensa", "demasiado largo",
    "demasiado larga", "demasiado corto", "demasiado corta",
    "demasiado simple", "demasiado básico", "demasiado básica",
    "demasiado superficial", "demasiado repetitivo", "demasiado repetitiva",
    "demasiado monótono", "demasiado monótona", "demasiado aburrido",
    "demasiado aburrida", "demasiado confuso", "demasiado confusa",
    "demasiado ruidoso", "demasiado ruidosa", "demasiado caluroso",
    "demasiado calurosa", "demasiado frío", "demasiado fría",
    "demasiado pequeño", "demasiado pequeña", "demasiado estrecho",
    "demasiado estrecha", "demasiado sucio", "demasiado sucia",
    "demasiado desordenado", "demasiado desordenada",
    "demasiado desorganizado", "demasiado desorganizada",
    "demasiado burocrático", "demasiado burocrática",
    "demasiado formal", "demasiado informal", "demasiado rígido",
    "demasiado rígida", "demasiado estricto", "demasiado estricta",
    "demasiado permisivo", "demasiado permisiva",
    "demasiado indiferente", "demasiado distante",
    "demasiado ausente", "demasiado ocupado", "demasiado ocupada",
    "demasiado tarde", "demasiado pronto", "demasiado seguido",
    "demasiado espaciado", "demasiado espaciada",
    "excesivamente caro", "excesivamente cara", "excesivamente lento",
    "excesivamente lenta", "excesivamente difícil", "excesivamente complejo",
    "excesivamente compleja", "excesivamente largo", "excesivamente larga",
    "excesivamente estricto", "excesivamente estricta",
    "excesivamente exigente", "excesivamente exigentes",
    "excesivamente burocrático", "excesivamente burocrática",
    "excesivamente formal", "excesivamente informal",
    "excesivamente rígido", "excesivamente rígida",
    "excesivamente permisivo", "excesivamente permisiva",
    "excesivamente indiferente", "excesivamente distante",
    "excesivamente ausente", "excesivamente ocupado", "excesivamente ocupada",
    "excesivamente tarde", "excesivamente pronto",
    "excesivamente seguido", "excesivamente espaciado",
    "excesivamente espaciada", "excesivamente ruidoso",
    "excesivamente ruidosa", "excesivamente caluroso",
    "excesivamente calurosa", "excesivamente frío", "excesivamente fría",
    "excesivamente pequeño", "excesivamente pequeña",
    "excesivamente estrecho", "excesivamente estrecha",
    "excesivamente sucio", "excesivamente sucia",
    "excesivamente desordenado", "excesivamente desordenada",
    "excesivamente desorganizado", "excesivamente desorganizada",
    "excesivamente alto", "excesivamente alta",
    "excesivamente bajo", "excesivamente baja",
    "excesivamente rápido", "excesivamente rápida",
    "excesivamente simple", "excesivamente básico", "excesivamente básica",
    "excesivamente superficial", "excesivamente repetitivo",
    "excesivamente repetitiva", "excesivamente monótono",
    "excesivamente monótona", "excesivamente aburrido",
    "excesivamente aburrida", "excesivamente confuso",
    "excesivamente confusa", "excesivamente difícil",
    "excesivamente complejo", "excesivamente compleja",
    "excesivamente extenso", "excesivamente extensa",
    "excesivamente largo", "excesivamente larga",
    "excesivamente corto", "excesivamente corta",
    "excesivamente caro", "excesivamente cara",
    "excesivamente lento", "excesivamente lenta",
    "excesivamente estricto", "excesivamente estricta",
    "excesivamente exigente", "excesivamente exigentes",
    "excesivamente burocrático", "excesivamente burocrática",
    "excesivamente formal", "excesivamente informal",
    "excesivamente rígido", "excesivamente rígida",
    "excesivamente permisivo", "excesivamente permisiva",
    "excesivamente indiferente", "excesivamente distante",
    "excesivamente ausente", "excesivamente ocupado", "excesivamente ocupada",
    "excesivamente tarde", "excesivamente pronto",
    "excesivamente seguido", "excesivamente espaciado",
    "excesivamente espaciada", "excesivamente ruidoso",
    "excesivamente ruidosa", "excesivamente caluroso",
    "excesivamente calurosa", "excesivamente frío", "excesivamente fría",
    "excesivamente pequeño", "excesivamente pequeña",
    "excesivamente estrecho", "excesivamente estrecha",
    "excesivamente sucio", "excesivamente sucia",
    "excesivamente desordenado", "excesivamente desordenada",
    "excesivamente desorganizado", "excesivamente desorganizada",
    "excesivamente alto", "excesivamente alta",
    "excesivamente bajo", "excesivamente baja",
    "excesivamente rápido", "excesivamente rápida",
    "excesivamente simple", "excesivamente básico", "excesivamente básica",
    "excesivamente superficial", "excesivamente repetitivo",
    "excesivamente repetitiva", "excesivamente monótono",
    "excesivamente monótona", "excesivamente aburrido",
    "excesivamente aburrida", "excesivamente confuso",
    "excesivamente confusa",
    # --- Ampliación léxica basada en el vocabulario real del dataset ---
    "malísimo", "malísima", "pésimamente", "deplorable", "deplorables",
    "lamentable", "lamentables", "penoso", "penosa", "vergonzoso",
    "vergonzosa", "inadmisible", "inadmisible", "intolerable", "intolerables",
    "insoportable", "insoportables", "inaguantable", "inaguantables",
    "desastroso", "desastrosa", "desastrosos", "desastrosas", "desastre",
    "caótico", "caótica", "caóticos", "caóticas", "caos", "colapso",
    "colapsado", "colapsada", "colapsados", "colapsadas", "saturado",
    "saturada", "saturados", "saturadas", "saturación", "sobrecarga",
    "sobrecargado", "sobrecargada", "congestionado", "congestionada",
    "trabado", "trabada", "trabados", "trabadas", "trabarse", "cuelga",
    "colgado", "colgada", "congela", "congelado", "congelada", "reinicia",
    "reiniciar", "crashea", "crasheo", "bug", "bugs", "defecto", "defectos",
    "defectuoso", "defectuosa", "defectuosos", "defectuosas", "avería",
    "averías", "averiado", "averiada", "dañado", "dañada", "dañados",
    "dañadas", "roto", "rota", "rotos", "rotas", "estropeado", "estropeada",
    "deterioros", "deteriorando", "abandonado", "abandonada", "abandonados",
    "abandonadas", "descuidado", "descuidada", "descuidados", "descuidada",
    "desaseado", "desaseada", "sucísimo", "sucísima", "inmundo", "inmunda",
    "apestoso", "apestosa", "hedor", "mal olor", "malos olores", "humedad",
    "húmedo", "húmeda", "filtración", "filtraciones", "gotea", "goteo",
    "caluroso", "calurosa", "calurosos", "calurosas", "sofocante",
    "sofocantes", "frío", "fría", "fríos", "frías", "helado", "helada",
    "incómodos", "incómodas", "incomodidad", "incomodidades", "molestia",
    "molestias", "molestan", "molestando", "estorbo", "estorbos", "estorban",
    "ruidos", "ruidosa", "ruidosas", "ruidosos", "escándalo", "escándalos",
    "estrechos", "estrechas", "reducido", "reducida", "reducidos",
    "reducidas", "insuficiencia", "insuficiencias", "escasez", "escaseces",
    "carencias", "falta", "faltan", "faltaba", "faltaban", "faltará",
    "faltaría", "faltante", "faltantes", "ausencia", "ausencias", "ausente",
    "ausentes", "inexistente", "inexistentes", "inexistencia", "nulo",
    "nula", "nulos", "nulas", "nula", "deficiencias", "deficiente",
    "deficientes", "precario", "precaria", "precarios", "precarias",
    "precariedad", "limitaciones", "limitante", "limitantes", "restringido",
    "restringida", "restringidos", "restringidas", "restricción",
    "restricciones", "restringe", "restringen", "obstáculo", "obstáculos",
    "impedimento", "impedimentos", "impide", "impiden", "dificulta",
    "dificultan", "dificultoso", "dificultosa", "complicado", "complicada",
    "complicados", "complicadas", "complejo", "compleja", "complejos",
    "complejas", "enredado", "enredada", "enredados", "enredadas",
    "engorroso", "engorrosa", "engorrosos", "engorrosas", "tedioso",
    "tediosa", "tediosos", "tediosas", "aburrido", "aburrida", "aburridos",
    "aburridas", "monótono", "monótona", "monótonos", "monótonas",
    "repetitivo", "repetitiva", "repetitivos", "repetitivas", "redundante",
    "redundantes", "superficial", "superficiales", "incompleto",
    "incompleta", "incompletos", "incompletas", "incompletitud", "parcial",
    "parciales", "parcialidad", "sesgado", "sesgada", "sesgados",
    "sesgadas", "ambiguo", "ambigua", "ambiguos", "ambiguas", "ambigüedad",
    "impreciso", "imprecisa", "imprecisos", "imprecisas", "imprecisión",
    "vago", "vaga", "vagos", "vagas", "vaguedad", "desactualización",
    "obsoletos", "obsoletas", "anticuado", "anticuada", "anticuados",
    "anticuadas", "anticuado", "desfasado", "desfasada", "desfasados",
    "desfasadas", "atrasado", "atrasada", "atrasados", "atrasadas",
    "atraso", "atrasos", "retrasa", "retrasan", "retrasada", "retrasadas",
    "retrasados", "demorado", "demorada", "demorados", "demoradas",
    "demoró", "demoran", "demorando", "tardanza", "tardanzas", "tardó",
    "tardan", "tardando", "lentamente", "lentitud", "ralentiza",
    "ralentizan", "ralentización", "lentísimo", "lentísima", "lentísimos",
    "lentísimas", "inestabilidad", "inestabilidades", "intermitente",
    "intermitentes", "intermitencia", "desconexión", "desconexiones",
    "desconecta", "desconectan", "desconectado", "desconectada", "cortes",
    "corte", "se cae", "se cayó", "se cae", "no carga", "no cargan",
    "no abre", "no abren", "no guarda", "no guardan", "no envía",
    "no envían", "no reconoce", "no reconocen", "no permite", "no permiten",
    "no deja", "no dejan", "no aparece", "no aparecen", "no actualiza",
    "no actualizan", "no sincroniza", "no sincronizan", "no responde",
    "no responden", "no contestan", "no contesta", "no atienden",
    "no atiende", "no soluciona", "no solucionan", "no resuelve",
    "no resuelven", "no sirve", "no sirven", "no vale", "no alcanza",
    "no alcanzan", "no llega", "no llegan", "no hay", "no existe",
    "no existen", "no tiene", "no tienen", "no cuenta", "no cuentan",
    "no cumple", "no cumplen", "no respeta", "no respetan", "no explica",
    "no explican", "no enseña", "no enseñan", "no orienta", "no orientan",
    "no informa", "no informan", "no avisa", "no avisan", "no notifica",
    "no notifican", "no responde dudas", "no responde correos",
    "sin respuesta", "sin respuestas", "sin solución", "sin soluciones",
    "sin internet", "sin conexión", "sin señal", "sin acceso", "sin luz",
    "sin agua", "sin aire", "sin ventilación", "sin mantenimiento",
    "sin información", "sin claridad", "sin criterio", "sin organización",
    "sin orden", "sin limpieza", "sin equipos", "sin recursos",
    "sin presupuesto", "sin personal", "sin apoyo", "sin seguimiento",
    "sin acompañamiento", "sin orientación", "sin explicación",
    "sin explicaciones", "sin justificación", "sin aviso", "sin avisos",
    "sin previo aviso", "sin notificación", "sin notificaciones",
    "poca variedad", "poca práctica", "poca claridad", "poca información",
    "poca disponibilidad", "poca capacidad", "poca cobertura", "poca luz",
    "poca ventilación", "poca higiene", "poca limpieza", "poca atención",
    "poco espacio", "poco tiempo", "poco claro", "poco clara",
    "poco profesional", "poco profesionalismo", "poco útil", "poco útil",
    "poco accesible", "poco amable", "poco puntual", "poco organizado",
    "poco organizada", "poco preparado", "poco preparada", "poco capacitado",
    "poco capacitada", "poco flexible", "poco transparente",
    "mala atención", "mal servicio", "mal trato", "mal estado",
    "malas condiciones", "mal funcionamiento", "mal diseñado",
    "mal diseñada", "mal organizado", "mal organizada", "mal planificado",
    "mal planificada", "mal distribuido", "mal distribuida",
    "excesivamente", "excesivo", "excesiva", "excesivos", "excesivas",
    "exceso", "excesos", "abusivo", "abusiva", "abusivos", "abusivas",
    "abuso", "abusos", "injusto", "injusta", "injustos", "injustas",
    "injusticia", "injusticias", "arbitrario", "arbitraria", "arbitrarios",
    "arbitrarias", "arbitrariedad", "discriminatorio", "discriminatoria",
    "discriminación", "discrimina", "discriminan", "favoritismo",
    "favoritismos", "nepotismo", "corrupción", "irregular", "irregulares",
    "irregularidad", "irregularidades", "incumplimiento", "incumplimientos",
    "incumple", "incumplen", "incumplido", "incumplida", "incumplidos",
    "incumplidas", "irresponsable", "irresponsables", "irresponsabilidad",
    "desinterés", "desinteresado", "desinteresada", "desinteresados",
    "desinteresadas", "indiferencia", "indiferente", "indiferentes",
    "despreocupado", "despreocupada", "despreocupados", "despreocupadas",
    "negligente", "negligentes", "negligencia", "negligencia", "descuidado",
    "descuidada", "descuidados", "descuidada", "descuido", "descuidos",
    "improvisado", "improvisada", "improvisados", "improvisadas",
    "improvisación", "descoordinado", "descoordinada", "descoordinación",
    "descoordinados", "descoordinadas", "desinformado", "desinformada",
    "desinformados", "desinformadas", "desinformación", "confusión",
    "confusiones", "confunde", "confunden", "confundido", "confundida",
    "confundidos", "confundidas", "contradicción", "contradicciones",
    "contradictorios", "contradictorias", "incoherente", "incoherentes",
    "incoherencia", "incoherencias", "ilógico", "ilógica", "ilógicos",
    "ilógicas", "absurdo", "absurda", "absurdos", "absurdas", "ridículo",
    "ridícula", "ridículos", "ridículas", "vergonzante", "vergonzantes",
    "decepcionante", "decepcionantes", "decepción", "decepciones",
    "decepcionado", "decepcionada", "decepcionados", "decepcionadas",
    "frustrado", "frustrada", "frustrados", "frustradas", "frustrantes",
    "desilusionado", "desilusionada", "desilusión", "desilusiones",
    "desmotivado", "desmotivada", "desmotivados", "desmotivadas",
    "desmotivación", "desánimo", "desanimado", "desanimada", "desanimados",
    "desanimadas", "cansado", "cansada", "cansados", "cansadas", "cansancio",
    "agotado", "agotada", "agotados", "agotadas", "agotamiento", "estrés",
    "estresante", "estresantes", "presión", "presiones", "sobrecarga",
    "sobrecargas", "sobrecargado", "sobrecargada", "sobrecargados",
    "sobrecargadas", "exigencia", "exigencias", "exigente", "exigentes",
    "injustificada", "injustificadas", "injustificado", "injustificados",
    "desproporcionado", "desproporcionada", "desproporcionados",
    "desproporcionadas", "desmedido", "desmedida", "desmedidos",
    "desmedidas", "insostenible", "insostenibles", "inviable", "inviables",
    "imposible", "imposibles", "impracticable", "impracticables",
    "inoperante", "inoperantes", "inoperatividad", "inutilizable",
    "inutilizables", "inservible", "inservibles", "inutilidad",
    "desperdicio", "desperdicios", "pérdida de tiempo", "pérdidas de tiempo",
    "perder tiempo", "pierde tiempo", "pierden tiempo", "tiempo perdido",
    "no vale la pena", "no sirve para nada", "no funciona nada",
    "no funciona bien", "no funciona correctamente", "no está disponible",
    "no está actualizado", "no está actualizada", "no está habilitado",
    "no está habilitada", "no está operativo", "no está operativa",
    "fuera de servicio", "fuera de línea", "fuera de línea", "caído",
    "caída", "caídas", "caído el sistema", "sistema caído",
    "servidor caído", "servidores caídos", "plataforma caída",
    "plataforma lenta", "plataforma inestable", "plataforma deficiente",
    "internet lento", "internet inestable", "internet deficiente",
    "señal débil", "señal deficiente", "conexión lenta", "conexión inestable",
    "conexión deficiente", "wifi lento", "wifi inestable", "wifi deficiente",
    "sin wifi", "sin señal de wifi", "no hay wifi", "no hay internet",
    "no hay conexión", "no hay señal", "no hay equipos", "no hay recursos",
    "no hay personal", "no hay presupuesto", "no hay mantenimiento",
    "no hay limpieza", "no hay agua", "no hay luz", "no hay aire",
    "no hay ventilación", "no hay espacio", "no hay cupos", "no hay cupo",
    "no hay información", "no hay claridad", "no hay organización",
    "no hay orden", "no hay seguimiento", "no hay apoyo",
    "no hay acompañamiento", "no hay orientación", "no hay respuesta",
    "no hay solución", "no hay soluciones", "no hay aviso", "no hay avisos",
    "no hay notificación", "no hay notificaciones", "no hay comunicación",
    "no hay coordinación", "no hay planificación", "no hay criterio",
    "no hay control", "no hay supervisión", "no hay evaluación",
    "no hay retroalimentación", "no hay feedback", "no hay tutoría",
    "no hay asesoría", "no hay seguimiento académico",
}

NEGADORES = {"no", "nunca", "jamás", "ni", "sin", "tampoco", "nada", "ningún",
             "ninguna", "ninguno", "ningunos", "ningunas"}

# Verbos de carencia: "falta mejorar" invierte el sentido de lo que sigue.
FALTAR = {"falta", "faltan", "faltó", "faltaba", "faltaban", "faltaría",
          "faltante", "faltantes", "carece", "carecen", "carecía"}

# Verbos de necesidad: "necesita mantenimiento" implica una carencia.
NECESITAR = {"necesita", "necesitan", "necesitaba", "necesitaban",
             "necesitaría", "requiere", "requieren", "requería", "requerían",
             "urge", "urgen", "exige", "exigen"}

# Cuantificadores que convierten una palabra positiva en queja.
CUANTIFICADOR_NEG = {"poca", "poco", "pocas", "pocos", "escasa", "escaso",
                     "escasas", "escasos", "insuficiente", "insuficientes",
                     "demasiada", "demasiado", "demasiadas", "demasiados",
                     "excesiva", "excesivo", "excesivas", "excesivos"}

# Verbos que, negados, expresan una queja ("no entiendo", "no responde").
VERBO_POSITIVO = {"entender", "entiendo", "entiende", "entienden", "comprender",
                  "comprendo", "comprende", "comprenden", "aprender", "aprendo",
                  "aprende", "aprenden", "responder", "responde", "responden",
                  "explicar", "explica", "explican", "enseñar", "enseña",
                  "enseñan", "orientar", "orienta", "orientan", "guiar",
                  "guía", "guían", "acompañar", "acompaña", "acompañan",
                  "evaluar", "evalúa", "evalúan", "corregir", "corrige",
                  "corrigen", "retroalimentar", "retroalimenta",
                  "retroalimentan", "motivar", "motiva", "motivan",
                  "dominar", "domina", "dominan", "saber", "sabe", "saben",
                  "conocer", "conoce", "conocen", "preparar", "prepara",
                  "preparan", "capacitar", "capacita", "capacitan",
                  "actualizar", "actualiza", "actualizan", "innovar",
                  "innova", "innovan", "respetar", "respeta", "respetan",
                  "cumplir", "cumple", "cumplen", "entregar", "entrega",
                  "entregan", "publicar", "publica", "publican", "subir",
                  "sube", "suben", "cargar", "carga", "cargan", "abrir",
                  "abre", "abren", "descargar", "descarga", "descargan",
                  "instalar", "instala", "instalan", "permitir", "permite",
                  "permiten", "dejar", "deja", "dejan", "reconocer",
                  "reconoce", "reconocen", "validar", "valida", "validan",
                  "guardar", "guarda", "guardan", "enviar", "envía", "envían",
                  "recibir", "recibe", "reciben", "notificar", "notifica",
                  "notifican", "avisar", "avisa", "avisan", "informar",
                  "informa", "informan", "comunicar", "comunica", "comunican",
                  "coordinar", "coordina", "coordinan", "planificar",
                  "planifica", "planifican", "organizar", "organiza",
                  "organizan", "supervisar", "supervisa", "supervisan",
                  "controlar", "controla", "controlan", "atender", "atiende",
                  "atienden", "contestar", "contesta", "contestan",
                  "solucionar", "soluciona", "solucionan", "resolver",
                  "resuelve", "resuelven", "arreglar", "arregla", "arreglan",
                  "reparar", "repara", "reparan", "mantener", "mantiene",
                  "mantienen", "limpiar", "limpia", "limpian", "ventilar",
                  "ventila", "ventilan", "climatizar", "climatiza",
                  "climatizan", "iluminar", "ilumina", "iluminan", "equipar",
                  "equipa", "equipan", "invertir", "invierte", "invierten",
                  "asignar", "asigna", "asignan", "contratar", "contrata",
                  "contratan", "funcionar", "funciona", "funcionan",
                  "servir", "sirve", "sirven", "valer", "vale", "valen",
                  "alcanzar", "alcanza", "alcanzan", "cubrir", "cubre",
                  "cubren", "llegar", "llega", "llegan", "tener", "tiene",
                  "tienen", "haber", "hay", "existir", "existe", "existen",
                  "contar", "cuenta", "cuentan", "disponer", "dispone",
                  "disponen", "acceder", "accede", "acceden", "conectar",
                  "conecta", "conectan", "sincronizar", "sincroniza",
                  "sincronizan", "actualizarse", "actualiza", "actualizan"}

INTENSIFICADORES = {
    "muy": 1.5, "mucho": 1.5, "muchísimo": 2.0, "demasiado": 1.8,
    "demasiada": 1.8, "excesivamente": 1.8, "extremadamente": 2.0,
    "bastante": 1.3, "super": 1.5, "súper": 1.5, "totalmente": 1.6,
    "completamente": 1.6, "poco": 0.6, "apenas": 0.5, "algo": 0.7,
}

# Conectores concesivos: "aunque el tema es complejo, el docente tiene paciencia".
# El hablante reconoce un aspecto negativo pero el balance es positivo.
CONCESIVOS = {"aunque", "pese", "pesar", "obstante", "embargo", "sino"}

# "sería útil", "sería bueno": sugerencia de mejora, no elogio.
CONDICIONAL_SUGERENCIA = {"sería", "seria", "serían", "serian", "podría",
                          "podria", "podrían", "podrian", "debería", "deberia",
                          "deberían", "deberian", "convendría", "convendria"}

# "sin demoras", "sin inconvenientes": el negativo se anula y refuerza lo positivo.
# "sin internet ... es imposible": la carencia refuerza el negativo.
SIN_ANULADORES = {"demora", "demoras", "inconveniente", "inconvenientes",
                  "problema", "problemas", "error", "errores", "falla",
                  "fallas", "retraso", "retrasos", "queja", "quejas",
                  "dificultad", "dificultades", "contratiempo",
                  "contratiempos", "interrupción", "interrupcion",
                  "interrupciones", "incidente", "incidentes"}

# "sin internet", "sin equipos": la carencia de un recurso es una queja.
SIN_RECURSOS = {"internet", "conexión", "conexion", "señal", "senal", "wifi",
                "red", "redes", "luz", "agua", "aire", "ventilación",
                "ventilacion", "equipos", "computadoras", "computadores",
                "recursos", "presupuesto", "personal", "material", "libros",
                "acceso", "mantenimiento", "limpieza", "espacio", "cupos",
                "información", "informacion", "claridad", "apoyo",
                "seguimiento", "orientación", "orientacion", "respuesta",
                "solución", "solucion", "aviso", "avisos", "notificación",
                "notificacion", "notificaciones", "coordinación", "coordinacion",
                "organización", "organizacion", "planificación", "planificacion",
                "supervisión", "supervision", "control", "criterio",
                "retroalimentación", "retroalimentacion", "tutoría", "tutoria",
                "asesoría", "asesoria", "acompañamiento", "acompanamiento"}

# "mejor limpieza", "mejorar el tiempo": comparativo de mejora, no elogio.
MEJORA_COMPARATIVA = {"mejor", "mejores", "mejorar", "mejore", "mejoren",
                      "mejorando", "mejoraría", "mejoraria"}

# Frases de queja que el tokenizador separa y hay que recomponer.
FRASES_NEGATIVAS = {"no entiendo nada", "no entiendo", "no comprendo nada",
                    "no aprendo nada", "no sirve para nada", "nada claro",
                    "no responde dudas", "no responde", "no explica nada"}

TOKEN_RE = re.compile(r"[a-záéíóúüñ]+")


def _normalize(word: str) -> str:
    return strip_accents(word.lower())


POS_NORM = {_normalize(w) for w in POSITIVAS}
NEG_NORM = {_normalize(w) for w in NEGATIVAS}
NEGADORES_NORM = {_normalize(w) for w in NEGADORES}
FALTAR_NORM = {_normalize(w) for w in FALTAR}
NECESITAR_NORM = {_normalize(w) for w in NECESITAR}
CUANTIFICADOR_NEG_NORM = {_normalize(w) for w in CUANTIFICADOR_NEG}
VERBO_POSITIVO_NORM = {_normalize(w) for w in VERBO_POSITIVO}

# Términos neutros que se vuelven negativos tras "poca"/"demasiada".
NEUTRO_MEJORABLE = {"práctica", "practica", "teoría", "teoria", "profundidad",
                    "exigencia", "rigurosidad", "claridad", "información",
                    "informacion", "orientación", "orientacion", "atención",
                    "atencion", "organización", "organizacion", "planificación",
                    "planificacion", "comunicación", "comunicacion",
                    "mantenimiento", "limpieza", "ventilación", "ventilacion",
                    "iluminación", "iluminacion", "equipamiento", "mobiliario",
                    "presupuesto", "personal", "docentes", "equipos",
                    "laboratorios", "computadoras", "computadores", "libros",
                    "material", "recursos", "espacio", "tiempo", "variedad",
                    "contenido", "contenidos", "seguimiento", "retroalimentación",
                    "retroalimentacion", "tutoría", "tutoria", "asesoría",
                    "asesoria", "acompañamiento", "acompanamiento"}
NEUTRO_MEJORABLE_NORM = {_normalize(w) for w in NEUTRO_MEJORABLE}
INTENS_NORM = {_normalize(k): v for k, v in INTENSIFICADORES.items()}
CONCESIVOS_NORM = {_normalize(w) for w in CONCESIVOS}
CONDICIONAL_NORM = {_normalize(w) for w in CONDICIONAL_SUGERENCIA}
SIN_ANULADORES_NORM = {_normalize(w) for w in SIN_ANULADORES}
SIN_RECURSOS_NORM = {_normalize(w) for w in SIN_RECURSOS}
MEJORA_NORM = {_normalize(w) for w in MEJORA_COMPARATIVA}


def score_text(text: str) -> tuple[float, list[tuple[str, float]]]:
    """Devuelve (score normalizado, lista de (palabra, aporte)).

    Una sola pasada sobre los tokens. Cada token recibe como máximo un aporte,
    de modo que las reglas de negación no se suman dos veces.
    """
    tokens = TOKEN_RE.findall(text.lower())
    if not tokens:
        return 0.0, []

    norms = [_normalize(t) for t in tokens]
    total = 0.0
    hits: list[tuple[str, float]] = []

    # Frases de queja que sobreviven al tokenizado ("no entiendo nada").
    texto_norm = " ".join(norms)
    for frase in FRASES_NEGATIVAS:
        if frase in texto_norm:
            total -= 1.0
            hits.append((frase, -1.0))

    for i, norm in enumerate(norms):
        polarity = 0.0
        etiqueta = tokens[i]

        if norm in POS_NORM:
            polarity = 1.0
        elif norm in NEG_NORM:
            polarity = -1.0

        # Reglas de contexto: solo se aplican si el token tiene carga propia.
        if polarity != 0.0:
            prev = norms[max(0, i - 3):i]
            if any(w in NEGADORES_NORM for w in prev):
                polarity *= -1
                etiqueta = f"{tokens[i]} (negado)"
            if i > 0 and norms[i - 1] in INTENS_NORM:
                polarity *= INTENS_NORM[norms[i - 1]]
                etiqueta = f"{tokens[i]} (intensificado)"
            # "sin demoras": el negativo se anula y cuenta como positivo.
            if (i > 0 and norms[i - 1] == "sin"
                    and norm in SIN_ANULADORES_NORM):
                polarity = 1.0
                etiqueta = f"sin {tokens[i]}"
            # "sin internet": la carencia de un recurso es una queja.
            if (i > 0 and norms[i - 1] == "sin"
                    and norm in SIN_RECURSOS_NORM):
                polarity = -1.0
                etiqueta = f"sin {tokens[i]}"
            # "sin internet": la carencia de un recurso es una queja.
            if (i > 0 and norms[i - 1] == "sin"
                    and norm in SIN_RECURSOS_NORM):
                polarity = -1.0
                etiqueta = f"sin {tokens[i]}"
            # "sería útil": sugerencia, no valoración positiva.
            if any(w in CONDICIONAL_NORM for w in prev) and polarity > 0:
                polarity = 0.0
            # "aunque ... complejo": concesión, el balance es positivo.
            if any(w in CONCESIVOS_NORM for w in prev) and polarity < 0:
                polarity = 0.0
            # "mejor limpieza": comparativo de mejora, no elogio.
            if i > 0 and norms[i - 1] in MEJORA_NORM and polarity > 0:
                polarity = 0.0
        else:
            # "falta mejorar", "poca práctica": el token anterior invierte el sentido.
            if i > 0:
                prev_norm = norms[i - 1]
                if prev_norm in FALTAR_NORM or prev_norm in CUANTIFICADOR_NEG_NORM:
                    if (norm in VERBO_POSITIVO_NORM or norm in POS_NORM
                            or norm in NEUTRO_MEJORABLE_NORM):
                        polarity = -1.0
                        etiqueta = f"{tokens[i - 1]} {tokens[i]}"
                elif prev_norm in NECESITAR_NORM and norm in NEG_NORM:
                    polarity = -1.0
                    etiqueta = f"{tokens[i - 1]} {tokens[i]}"

        if polarity == 0.0:
            continue

        total += polarity
        hits.append((etiqueta, polarity))

    score = total / (len(tokens) ** 0.5)
    return score, hits


def classify(score: float) -> str:
    if score > UMBRAL_NEUTRO:
        return "Positiva"
    if score < -UMBRAL_NEUTRO:
        return "Negativa"
    return "Neutra"


def analyze(df: pd.DataFrame) -> pd.DataFrame:
    results = df["comentario"].map(score_text)
    out = df.copy()
    out["score"] = [r[0] for r in results]
    out["evidencias"] = ["; ".join(f"{w}({p:+.1f})" for w, p in r[1]) for r in results]
    out["polaridad_calculada"] = out["score"].map(classify)
    out["acierto"] = out["polaridad_calculada"] == out["polaridad_referencia"]
    return out


def confusion_matrix_df(df: pd.DataFrame) -> pd.DataFrame:
    labels = ["Positiva", "Negativa", "Neutra"]
    matrix = pd.crosstab(
        df["polaridad_referencia"], df["polaridad_calculada"]
    ).reindex(index=labels, columns=labels, fill_value=0)
    matrix.index.name = "referencia"
    matrix.columns.name = "calculada"
    return matrix
