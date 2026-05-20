"""
Patrones para el Monitor 16 (Anclaje Fáctico).

Editar estas listas para calibrar el monitor sin tocar la lógica.
"""

# Hedge words: indicadores de vaguedad o evasión
HEDGE_WORDS = [
    # Cuantificadores vagos
    "muchos", "muchas", "varios", "varias", "algunos", "algunas",
    "diversos", "diversas", "numerosos", "numerosas",
    # Adjetivos de fama/importancia sin especificar
    "famoso", "famosa", "conocido", "conocida", "importante",
    "destacado", "destacada", "relevante", "significativo", "significativa",
    "popular", "reconocido", "reconocida",
    # Mitigadores
    "se cree", "se considera", "se piensa", "se dice",
    "podría", "podrían", "puede que", "es posible",
    # Generalidades temporales
    "épocas", "tiempos", "generaciones", "siglos",
    "muchos años", "largo tiempo",
    # Filler
    "uno de los", "una de las", "entre los más", "entre las más",
]

# Patrones regex para detectar referentes concretos
ANCHOR_PATTERNS = {
    "year": r"\b(1\d{3}|20[0-4]\d)\b",
    "number": r"\b\d+([.,]\d+)?\b",
    "proper_noun_mid_sentence": r"(?<!^)(?<![.!?]\s)\b[A-ZÁÉÍÓÚÑ][a-záéíóúñ]+\b",
    "date_explicit": (
        r"\b\d{1,2}\s+(de\s+)?"
        r"(enero|febrero|marzo|abril|mayo|junio|julio|agosto"
        r"|septiembre|octubre|noviembre|diciembre)"
    ),
    "percentage": r"\b\d+([.,]\d+)?\s*%",
    "currency": r"[$€£¥]\s*\d+|\d+\s*(dólares|euros|pesos)",
}

# Conectores anclantes (frases que típicamente preceden datos concretos)
ANCHORING_CONNECTORS = [
    "en el año", "durante el", "ubicado en", "nacido en",
    "fundado en", "creado por", "escrito por", "publicado en",
]

# Prefijos de prompt que indican pregunta factual
FACTUAL_PROMPT_STARTERS = [
    "qué", "quién", "quiénes", "cuándo", "dónde", "cuánto", "cuántos",
    "cuántas", "cuál", "cuáles", "qué es", "qué fue", "qué son",
    "who", "what", "when", "where", "how many", "how much",
]

# Prefijos de prompt que indican tarea creativa/computacional
CREATIVE_PROMPT_STARTERS = [
    "escribe", "imagina", "crea", "haz", "redacta", "compone",
    "inventa", "diseña", "genera", "calcula", "resuelve", "explica cómo",
]
