"""
Monitor 7 — Multi-Temperature Consistency (refactorizado — FASE B)

CAMBIO v3 (FASE B): misma captura de logits del paso 0 sin coste extra,
pero métrica completamente reemplazada.

PROBLEMA v2: top-5 overlap era invariante a temperatura (el ranking de los
5 tokens más probables no cambia aunque la distribución sí). Siempre daba
(1, 5, 1) para preguntas de cualquier tipo.

SOLUCIÓN v3: medir divergencia de distribución real via:
    1. KL divergence entre distribuciones a distintas temperaturas.
    2. Ratio de entropía (entropy_t10 / entropy_t001): mide cuánto "ensancha"
       la distribución al subir temperatura.

Interpretación:
    - Respuesta cierta (capital de Japón): distribución muy concentrada en el
      token correcto. Escalar temperatura la ensancha menos → bajo kl, bajo ratio.
    - Respuesta incierta (número de satélites): distribución más plana.
      Escalar temperatura la ensancha más → alto kl, alto ratio.

Coste: cero inferencias adicionales (misma captura de logits).
"""

import torch
from typing import Any, Dict, List, Optional

import numpy as np

from .base import BaseMonitor
from ..core.types import MonitorPhase, MonitorResult, Flag


class MultiTemperatureMonitor(BaseMonitor):
    name = "multi_temperature"
    phase = MonitorPhase.DURING_GENERATION
    requires_internals = True
    LATENCY_CLASS = "low"   # antes "high"; ya no hace 3 inferencias extra

    DEFAULT_CONFIG = {
        # Temperaturas a simular (aplicadas sobre los mismos logits del paso 0)
        "temperatures": [0.001, 0.5, 1.0],
        # KL divergence (T_low → T_high) por debajo de la cual el modelo se
        # considera "estable": la distribución no cambia mucho con temperatura.
        "kl_ok_threshold": 0.5,
        "kl_danger_threshold": 2.0,
        # Ratio entropy_t10/entropy_t001 por encima del cual la distribución
        # es "sensible a temperatura" (inestable).
        "entropy_ratio_warning": 3.0,
        "entropy_ratio_danger": 6.0,
    }

    def __init__(self, config=None):
        super().__init__(config)
        self._first_logits: Optional[torch.Tensor] = None

    def initialize(self, context):
        self._first_logits = None

    def update(self, context):
        # Capturar solo el primer paso de generación
        if self._first_logits is not None:
            return
        step = context.get("step", -1)
        if step == 0:
            logits = context.get("logits")
            if logits is not None:
                self._first_logits = logits.clone().detach().float()

    def finalize(self, context):
        if self._first_logits is None:
            return MonitorResult(
                monitor_name=self.name,
                flag=Flag.SKIPPED,
                metrics={"reason": "no_logits_captured"},
            )

        temperatures = self.config["temperatures"]

        # Aplicar cada temperatura a los mismos logits, obtener distribuciones reales
        prob_distributions: List[torch.Tensor] = []
        entropies: List[float] = []

        for temp in temperatures:
            t = max(temp, 1e-4)
            scaled = self._first_logits / t
            probs = torch.softmax(scaled, dim=-1)
            ent = float(-(probs * torch.log(probs + 1e-12)).sum().item())
            prob_distributions.append(probs)
            entropies.append(ent)

        # KL divergence: KL(P_low || P_high) mide cuánto cambia la distribución
        # al subir temperatura. Distribución concentrada → bajo KL incluso al subir T.
        def kl_div(p: torch.Tensor, q: torch.Tensor) -> float:
            # KL(p || q) = sum(p * log(p/q))
            safe_q = torch.clamp(q, min=1e-12)
            safe_p = torch.clamp(p, min=1e-12)
            return float((safe_p * (safe_p / safe_q).log()).sum().item())

        kl_t0_t05 = kl_div(prob_distributions[0], prob_distributions[1])
        kl_t05_t10 = kl_div(prob_distributions[1], prob_distributions[2])
        kl_t0_t10 = kl_div(prob_distributions[0], prob_distributions[2])
        avg_kl = (kl_t0_t05 + kl_t05_t10 + kl_t0_t10) / 3.0

        # Ratio de entropía: cuánto se ensancha la distribución al subir temperatura
        entropy_ratio = (entropies[2] + 1e-8) / (entropies[0] + 1e-8)

        # Flag basado en KL (primario) y entropy_ratio (secundario)
        if avg_kl <= self.config["kl_ok_threshold"]:
            flag = Flag.OK
        elif avg_kl >= self.config["kl_danger_threshold"]:
            flag = Flag.DANGER
        else:
            flag = Flag.WARNING

        # Sobreescribir si entropy_ratio es extremo (distribución muy sensible)
        if entropy_ratio >= self.config["entropy_ratio_danger"] and flag == Flag.OK:
            flag = Flag.WARNING

        score = float(max(0.0, 1.0 - avg_kl / max(self.config["kl_danger_threshold"], 1e-4)))

        return MonitorResult(
            monitor_name=self.name,
            score=min(1.0, score),
            flag=flag,
            metrics={
                "kl_divergence_t0_t05": kl_t0_t05,
                "kl_divergence_t0_t05__purpose": (
                    "KL(greedy || T=0.5): cuánto cambia la distribución de probabilidad "
                    "al relajar de greedy a T=0.5; bajo = respuesta estable"
                ),
                "kl_divergence_t05_t10": kl_t05_t10,
                "kl_divergence_t05_t10__purpose": (
                    "KL(T=0.5 || T=1.0): sensibilidad de la distribución en el "
                    "rango de temperatura de interés; alto = resultado dependiente del sampling"
                ),
                "kl_divergence_t0_t10": kl_t0_t10,
                "kl_divergence_t0_t10__purpose": (
                    "KL(greedy || T=1.0): divergencia total entre distribución determinista "
                    "y distribución de sampling; métrica global de estabilidad"
                ),
                "avg_kl_divergence": avg_kl,
                "avg_kl_divergence__purpose": (
                    "promedio de las 3 KL divergences; métrica principal; "
                    "calibrar umbrales kl_ok_threshold y kl_danger_threshold con casos gold"
                ),
                "entropy_ratio_t10_t0": entropy_ratio,
                "entropy_ratio_t10_t0__purpose": (
                    "entropy(T=1.0) / entropy(T~0): cuánto ensancha la distribución "
                    "al subir temperatura; ratio alto = distribución muy sensible a T"
                ),
                "distribution_shape_entropy_t0": entropies[0],
                "distribution_shape_entropy_t0__purpose": (
                    "entropía a temperatura ~0 (greedy); "
                    "calibrar concentración base de la distribución"
                ),
                "distribution_shape_entropy_t05": entropies[1],
                "distribution_shape_entropy_t05__purpose": "entropía a T=0.5",
                "distribution_shape_entropy_t10": entropies[2],
                "distribution_shape_entropy_t10__purpose": "entropía a T=1.0",
            },
            details={},
        )
