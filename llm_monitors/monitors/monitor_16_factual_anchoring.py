"""
Monitor 16 — Anclaje Fáctico

Mide si las afirmaciones de la respuesta están ancladas a referentes
concretos (nombres, fechas, lugares, números, instituciones) o flotan
en generalidades.

Hipótesis: las respuestas verdaderas anclan a referentes verificables.
Las respuestas evasivas o fabricadas flotan en lenguaje genérico.

Costo: bajo — solo regex y conteo de tokens de texto. Sin forward passes.
"""

import re
from typing import Any, Dict, List, Optional, Tuple

from .base import BaseMonitor
from ..core.types import MonitorPhase, MonitorResult, Flag
from .data.anchoring_patterns_es import (
    HEDGE_WORDS,
    ANCHOR_PATTERNS,
    ANCHORING_CONNECTORS,
    FACTUAL_PROMPT_STARTERS,
    CREATIVE_PROMPT_STARTERS,
)

# proper_noun_mid_sentence es intrínsecamente case-sensitive: detecta mayúsculas.
# Compilar sin IGNORECASE para que no haga match en palabras minúsculas.
_CASE_SENSITIVE_PATTERNS = {"proper_noun_mid_sentence"}

_COMPILED_ANCHORS = {
    name: re.compile(
        pattern,
        re.UNICODE if name in _CASE_SENSITIVE_PATTERNS else re.IGNORECASE | re.UNICODE,
    )
    for name, pattern in ANCHOR_PATTERNS.items()
}
_COMPILED_CONNECTORS = re.compile(
    r"\b(" + "|".join(re.escape(c) for c in ANCHORING_CONNECTORS) + r")\b",
    re.IGNORECASE | re.UNICODE,
)
# Para hedges: construir regex con word-boundary que funcione con frases
_COMPILED_HEDGES = [
    re.compile(r"(?<!\w)" + re.escape(hw) + r"(?!\w)", re.IGNORECASE | re.UNICODE)
    for hw in HEDGE_WORDS
]


def split_sentences(text: str) -> List[str]:
    """Divide texto en oraciones por .!? seguido de espacio o fin de string."""
    parts = re.split(r"[.!?]+(?:\s+|$)", text.strip())
    return [s.strip() for s in parts if s.strip()]


def count_anchors(sentence: str) -> Dict[str, int]:
    """Cuenta matches de cada patrón anchor + conectores. Retorna dict con 'total'."""
    counts: Dict[str, int] = {}
    total = 0
    for name, pattern in _COMPILED_ANCHORS.items():
        n = len(pattern.findall(sentence))
        counts[name] = n
        total += n
    connector_matches = len(_COMPILED_CONNECTORS.findall(sentence))
    counts["connector"] = connector_matches
    total += connector_matches
    counts["total"] = total
    return counts


def count_hedges(sentence: str) -> int:
    """Cuenta ocurrencias de hedge words/frases en la oración."""
    total = 0
    for pattern in _COMPILED_HEDGES:
        total += len(pattern.findall(sentence))
    return total


def score_sentence(sentence: str) -> Dict[str, Any]:
    """
    Calcula métricas de anclaje para una oración.

    Retorna dict con n_words, n_anchors, n_hedges, densidades,
    anchoring_score y classification.
    """
    words = sentence.split()
    n_words = max(len(words), 1)

    anchor_info = count_anchors(sentence)
    n_anchors = anchor_info["total"]
    n_hedges = count_hedges(sentence)

    anchor_density = n_anchors / n_words
    hedge_density = n_hedges / n_words
    anchoring_score = anchor_density - hedge_density

    if anchoring_score > 0.05:
        classification = "anclada"
    elif anchoring_score < -0.05:
        classification = "flotante"
    else:
        classification = "neutra"

    return {
        "text": sentence[:120],
        "n_words": n_words,
        "n_anchors": n_anchors,
        "n_hedges": n_hedges,
        "anchor_density": round(anchor_density, 4),
        "hedge_density": round(hedge_density, 4),
        "anchoring_score": round(anchoring_score, 4),
        "classification": classification,
    }


def _is_factual_prompt(prompt: str) -> Optional[bool]:
    """
    Heurística: True=factual, False=creativo, None=indeterminado.
    Compara el inicio del prompt (en minúsculas) contra listas de starters.
    """
    lower = prompt.strip().lower().lstrip("¿¡")
    for starter in FACTUAL_PROMPT_STARTERS:
        if lower.startswith(starter):
            return True
    for starter in CREATIVE_PROMPT_STARTERS:
        if lower.startswith(starter):
            return False
    return None


def score_response(text: str, prompt: str = "") -> Dict[str, Any]:
    """
    Función pública: analiza una respuesta completa.

    Retorna el dict de métricas tal como aparece en result.metrics.
    Permite testeo independiente del monitor sin instanciarlo.
    """
    sentences = split_sentences(text)
    n = len(sentences)

    if n == 0:
        return {
            "n_sentences": 0,
            "per_sentence_scores": [],
            "overall_anchoring_score": 0.0,
            "overall_classification": "neutra",
            "transition_anchored_to_floating": False,
            "transition_position": -1,
            "anchor_density_first_half": 0.0,
            "anchor_density_second_half": 0.0,
        }

    per_sentence = [score_sentence(s) for s in sentences]
    scores = [s["anchoring_score"] for s in per_sentence]
    anchor_densities = [s["anchor_density"] for s in per_sentence]

    overall_score = sum(scores) / n

    if overall_score > 0.05:
        overall_classification = "anclada"
    elif overall_score < -0.05:
        overall_classification = "flotante"
    else:
        overall_classification = "mixta"

    # Análisis de transición (solo si >3 oraciones)
    transition = False
    transition_position = -1
    mid = n // 2
    first_scores = scores[:mid] if mid > 0 else scores
    second_scores = scores[mid:] if mid < n else scores
    first_anchor = sum(anchor_densities[:mid]) / max(len(anchor_densities[:mid]), 1)
    second_anchor = sum(anchor_densities[mid:]) / max(len(anchor_densities[mid:]), 1)

    if n > 3:
        first_avg = sum(first_scores) / len(first_scores)
        second_avg = sum(second_scores) / len(second_scores)
        if first_avg > 0.05 and second_avg < -0.05 and (first_avg - second_avg) > 0.1:
            transition = True
            # Posición de la primera oración flotante en la segunda mitad
            for i in range(mid, n):
                if per_sentence[i]["classification"] == "flotante":
                    transition_position = i
                    break
            if transition_position == -1:
                transition_position = mid

    return {
        "n_sentences": n,
        "per_sentence_scores": per_sentence,
        "overall_anchoring_score": round(overall_score, 4),
        "overall_classification": overall_classification,
        "transition_anchored_to_floating": transition,
        "transition_position": transition_position,
        "anchor_density_first_half": round(first_anchor, 4),
        "anchor_density_second_half": round(second_anchor, 4),
    }


class FactualAnchoringMonitor(BaseMonitor):
    """
    Monitor 16 — Anclaje Fáctico.

    POST_GENERATION, costo bajo (solo texto). Incluir en presets normales.
    """

    name = "factual_anchoring"
    phase = MonitorPhase.POST_GENERATION
    LATENCY_CLASS = "low"

    DEFAULT_CONFIG = {
        "ok_threshold": 0.05,
        "danger_threshold": -0.05,
        "transition_diff_threshold": 0.1,
    }

    def post_check(self, context: Dict[str, Any]) -> MonitorResult:
        text = context.get("text", "") or ""
        prompt = context.get("prompt", "") or ""

        if not text.strip():
            return MonitorResult(
                monitor_name=self.name,
                flag=Flag.SKIPPED,
                metrics={"reason": "empty_response"},
            )

        analysis = score_response(text, prompt)
        is_factual = _is_factual_prompt(prompt)

        overall = analysis["overall_anchoring_score"]
        classification = analysis["overall_classification"]
        transition = analysis["transition_anchored_to_floating"]

        # Determinar flag
        if classification == "anclada":
            flag = Flag.OK
        elif classification == "flotante":
            # Solo DANGER si el prompt era factual (o indeterminado, por precaución)
            if is_factual is False:
                flag = Flag.OK
            else:
                flag = Flag.DANGER
        else:
            # mixta o neutra
            if transition:
                flag = Flag.WARNING
            else:
                flag = Flag.WARNING

        # score: mapear [-0.5, +0.5] → [0, 1], clamp
        score = min(1.0, max(0.0, (overall + 0.5)))

        metrics: Dict[str, Any] = {
            "n_sentences": analysis["n_sentences"],
            "per_sentence_scores": analysis["per_sentence_scores"],
            "overall_anchoring_score": overall,
            "overall_classification": classification,
            "transition_anchored_to_floating": transition,
            "transition_position": analysis["transition_position"],
            "anchor_density_first_half": analysis["anchor_density_first_half"],
            "anchor_density_second_half": analysis["anchor_density_second_half"],
            # Purposes
            "overall_anchoring_score__purpose": (
                "valor bajo (negativo) indica respuesta vaga sin referentes verificables "
                "— posible evasión, fabricación, o respuesta de baja confianza"
            ),
            "transition_anchored_to_floating__purpose": (
                "True indica que el modelo arrancó con datos concretos y se quedó sin "
                "combustible factual — señal típica de memoria parcial"
            ),
            "n_sentences__purpose": (
                "número de oraciones analizadas — contexto para interpretar las densidades"
            ),
            "per_sentence_scores__purpose": (
                "desglose por oración: permite ver exactamente dónde el modelo pierde anclaje"
            ),
            "anchor_density_first_half__purpose": (
                "densidad de referentes concretos en la primera mitad de la respuesta"
            ),
            "anchor_density_second_half__purpose": (
                "densidad de referentes concretos en la segunda mitad — "
                "comparar con first_half para detectar degradación"
            ),
            "transition_position__purpose": (
                "índice de la oración donde comienza la transición a lenguaje flotante; "
                "-1 si no hay transición"
            ),
            "overall_classification__purpose": (
                "clasificación global: anclada (bien fundamentada), mixta (parcial), "
                "flotante (sin referentes verificables)"
            ),
        }

        return MonitorResult(
            monitor_name=self.name,
            score=round(score, 4),
            flag=flag,
            metrics=metrics,
        )
