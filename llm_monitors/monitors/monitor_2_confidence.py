"""
Monitor 2 — Confidence Monitor (Entropía)

Mide cuán seguro está el modelo de cada palabra que elige.

En cada paso de generación, el modelo tiene una distribución de probabilidad
sobre todos los tokens posibles. Cuando "sabe" lo que va a decir, esa
distribución está muy concentrada (una palabra domina). Cuando está
adivinando, está dispersa (muchas palabras compiten).

Medimos esto con la entropía normalizada:
    - 0 = totalmente seguro (una palabra al 100%)
    - 1 = totalmente perdido (todas igual de probables)

Adicionalmente reportamos la probabilidad del top-1 y la concentración top-5.

REQUIERE acceso a los logits crudos.
"""

import math
import numpy as np
import torch
from typing import Any, Dict, List

from .base import BaseMonitor
from ..core.types import MonitorPhase, MonitorResult, Flag


class ConfidenceMonitor(BaseMonitor):
    name = "confidence"
    phase = MonitorPhase.DURING_GENERATION
    requires_internals = True
    LATENCY_CLASS = "low"

    DEFAULT_CONFIG = {
        "ok_entropy_threshold": 0.15,
        "danger_entropy_threshold": 0.35,
    }

    def __init__(self, config=None):
        super().__init__(config)
        self.entropy_history: List[float] = []
        self.top1_prob_history: List[float] = []
        self.top5_concentration_history: List[float] = []
        self._token_texts: List[str] = []
        self._top1_top2_gaps: List[float] = []

    def initialize(self, context):
        self.entropy_history = []
        self.top1_prob_history = []
        self.top5_concentration_history = []
        self._token_texts = []
        self._top1_top2_gaps = []

    def update(self, context):
        logits = context.get("logits")
        if logits is None:
            return

        probs = torch.softmax(logits, dim=-1)

        # Entropía normalizada
        entropy = -torch.sum(probs * torch.log(probs + 1e-12))
        max_entropy = math.log(probs.shape[-1])
        ent_norm = (entropy / max_entropy).item()

        # Top-1 prob
        top1 = probs.max().item()

        # Top-5 concentration
        top5 = probs.topk(5).values.sum().item()

        # Top1-top2 gap (para parte C)
        top2_vals = probs.topk(2).values
        gap = (top2_vals[0] - top2_vals[1]).item()

        self.entropy_history.append(ent_norm)
        self.top1_prob_history.append(top1)
        self.top5_concentration_history.append(top5)
        self._top1_top2_gaps.append(gap)
        self._token_texts.append(context.get("token_text", ""))

    def finalize(self, context):
        if not self.entropy_history:
            return MonitorResult(
                monitor_name=self.name,
                flag=Flag.SKIPPED,
                metrics={"reason": "no_logits_data"},
            )

        ent_array = np.array(self.entropy_history)
        avg_ent = float(ent_array.mean())
        max_ent = float(ent_array.max())

        pct_red = float(np.mean(ent_array > self.config["danger_entropy_threshold"]))

        score = 1.0 - avg_ent

        if pct_red > 0.20:
            flag = Flag.DANGER
        elif avg_ent > self.config["ok_entropy_threshold"]:
            flag = Flag.WARNING
        else:
            flag = Flag.OK

        # --- Extensiones FASE A: Zones ---
        n = len(self.entropy_history)
        inicio_end = max(1, int(n * 0.20))
        final_start = max(inicio_end, int(n * 0.80))

        ent_inicio = ent_array[:inicio_end]
        ent_medio = ent_array[inicio_end:final_start]
        ent_final = ent_array[final_start:]

        zone_inicio = float(ent_inicio.mean()) if len(ent_inicio) > 0 else 0.0
        zone_medio = float(ent_medio.mean()) if len(ent_medio) > 0 else 0.0
        zone_final = float(ent_final.mean()) if len(ent_final) > 0 else 0.0

        # Posición (absoluta) del pico dentro de cada zona
        peak_pos_inicio = int(np.argmax(ent_inicio)) if len(ent_inicio) > 0 else -1
        peak_pos_medio = (
            int(np.argmax(ent_medio)) + inicio_end
            if len(ent_medio) > 0 else -1
        )
        peak_pos_final = (
            int(np.argmax(ent_final)) + final_start
            if len(ent_final) > 0 else -1
        )

        def _safe_token(pos):
            if 0 <= pos < len(self._token_texts):
                return self._token_texts[pos]
            return ""

        # --- Extensiones FASE B: Autocorrelación rítmica ---
        def _autocorr(series: np.ndarray, lag: int) -> float:
            n_s = len(series)
            if n_s <= lag:
                return 0.0
            mean = series.mean()
            var = float(series.var())
            if var == 0.0:
                return 0.0
            cov = float(np.mean((series[: n_s - lag] - mean) * (series[lag:] - mean)))
            return cov / var

        autocorr = {
            f"lag_{k}": _autocorr(ent_array, k) for k in range(1, 6)
        }
        has_rhythm = any(abs(v) > 0.5 for v in autocorr.values())

        # --- Extensiones FASE C: Gap top1-top2 ---
        gaps = np.array(self._top1_top2_gaps) if self._top1_top2_gaps else np.zeros(1)
        gap_avg = float(gaps.mean())
        gap_min = float(gaps.min())
        gap_min_pos = int(np.argmin(gaps))
        close_calls = int(np.sum(gaps < 0.1))

        return MonitorResult(
            monitor_name=self.name,
            score=score,
            flag=flag,
            metrics={
                # Métricas originales (backward compat)
                "entropy_avg": avg_ent,
                "entropy_max": max_ent,
                "top1_prob_avg": float(np.mean(self.top1_prob_history)),
                "pct_uncertain_tokens": pct_red,
                "n_tokens": len(self.entropy_history),

                # A: Zones
                "entropy_by_zone": {
                    "inicio": zone_inicio,
                    "medio": zone_medio,
                    "final": zone_final,
                },
                "entropy_by_zone__purpose": (
                    "comparar incertidumbre en arranque vs desarrollo vs cierre; "
                    "entropía alta al final = el modelo no supo cómo terminar"
                ),
                "entropy_peak_position_inicio": peak_pos_inicio,
                "entropy_peak_position_inicio__purpose": (
                    "posición absoluta del token con mayor entropía en la zona inicial; "
                    "calibrar si el comienzo de la respuesta es el punto de mayor duda"
                ),
                "entropy_peak_position_medio": peak_pos_medio,
                "entropy_peak_position_medio__purpose": (
                    "posición absoluta del pico de entropía en la zona media"
                ),
                "entropy_peak_position_final": peak_pos_final,
                "entropy_peak_position_final__purpose": (
                    "posición absoluta del pico de entropía en la zona final"
                ),
                "entropy_peak_token_inicio": _safe_token(peak_pos_inicio),
                "entropy_peak_token_inicio__purpose": (
                    "palabra concreta donde el modelo tuvo mayor duda en la zona inicial"
                ),
                "entropy_peak_token_medio": _safe_token(peak_pos_medio),
                "entropy_peak_token_medio__purpose": (
                    "palabra concreta con mayor duda en zona media"
                ),
                "entropy_peak_token_final": _safe_token(peak_pos_final),
                "entropy_peak_token_final__purpose": (
                    "palabra concreta con mayor duda en zona final"
                ),

                # B: Autocorrelación
                "entropy_autocorrelation": autocorr,
                "entropy_autocorrelation__purpose": (
                    "detectar patrones rítmicos en la entropía; "
                    "autocorr alta en lag 2-4 puede indicar estructura repetitiva "
                    "o alternancia sistemática de certeza/duda"
                ),
                "entropy_has_rhythm": has_rhythm,
                "entropy_has_rhythm__purpose": (
                    "true si algún lag 1-5 supera 0.5; "
                    "ayuda a calibrar si el patrón de duda es aleatorio o estructural"
                ),

                # C: Gap top1-top2
                "top1_top2_gap_avg": gap_avg,
                "top1_top2_gap_avg__purpose": (
                    "cuánta diferencia de probabilidad hay entre la 1ra y 2da opción en promedio; "
                    "gap pequeño = competencia frecuente entre alternativas"
                ),
                "top1_top2_gap_min": gap_min,
                "top1_top2_gap_min__purpose": (
                    "punto donde el modelo casi eligió otro token; "
                    "gap < 0.1 = decisión muy incierta"
                ),
                "top1_top2_gap_min_position": gap_min_pos,
                "top1_top2_gap_min_position__purpose": (
                    "posición del token con menor margen de decisión; "
                    "para identificar el punto más crítico de la respuesta"
                ),
                "top1_top2_gap_close_calls": close_calls,
                "top1_top2_gap_close_calls__purpose": (
                    "cantidad de tokens donde el margen fue < 0.1; "
                    "calibrar umbral de 'decisión incierta' en la respuesta"
                ),
            },
            details={
                "entropy_history": list(self.entropy_history),
                "top1_prob_history": list(self.top1_prob_history),
                "top5_concentration_history": list(self.top5_concentration_history),
            },
        )
