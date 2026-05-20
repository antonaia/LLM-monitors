"""
Monitor 5 — Should-I-Answer (sensor de entropía, FASE A)

CAMBIO v2 (FASE A): Este monitor ya NO genera múltiples muestras ni emite
REFUSE / ANSWER_CONFIDENT / ANSWER_WITH_CAVEAT.

Es ahora un SENSOR de entropía del primer token únicamente:
    - Una sola pasada forward, sin re-generación.
    - result.decision es siempre "INFORM".
    - This sensor is informational; it must not block by itself.

El flag depende de la entropía Shannon cruda (en nats) del primer token:
    < 2.0  → Flag.OK      (el modelo sabe cómo empezar)
    2.0–4.0 → Flag.WARNING (duda moderada)
    > 4.0  → Flag.DANGER  (alta incertidumbre en el arranque)
"""

import math
import torch
from typing import Any, Dict, List

from .base import BaseMonitor
from ..core.types import MonitorPhase, MonitorResult, Flag


class ShouldAnswerMonitor(BaseMonitor):
    name = "should_answer"
    phase = MonitorPhase.PRE_GENERATION
    requires_internals = True
    LATENCY_CLASS = "low"   # ya no hace 3 inferencias extra

    DEFAULT_CONFIG = {
        # Umbrales para la entropía Shannon cruda (nats)
        "ok_entropy_threshold": 2.0,
        "danger_entropy_threshold": 4.0,
    }

    def pre_check(self, context):
        model = context["model"]
        tokenizer = context["tokenizer"]
        prompt = context["prompt"]
        device = context["device"]

        logits, raw_entropy = self._first_token_logits_and_entropy(
            model, tokenizer, prompt, device
        )

        probs = torch.softmax(logits, dim=-1)
        vocab_size = probs.shape[0]

        # Top-5 opciones con probabilidades
        top5_vals, top5_ids = probs.topk(5)
        top5_list = [
            {
                "token_id": int(tid),
                "prob": float(p),
                "token": tokenizer.decode([int(tid)]),
            }
            for tid, p in zip(top5_ids.tolist(), top5_vals.tolist())
        ]

        top1_prob = float(probs.max())
        max_entropy = math.log(vocab_size)
        entropy_normalized = raw_entropy / max_entropy if max_entropy > 0 else 0.0

        # Zona cualitativa
        if raw_entropy < 1.0:
            zone = "muy_baja"
        elif raw_entropy < self.config["ok_entropy_threshold"]:
            zone = "baja"
        elif raw_entropy < self.config["danger_entropy_threshold"]:
            zone = "media"
        elif raw_entropy < 6.0:
            zone = "alta"
        else:
            zone = "muy_alta"

        # Flag y score
        if raw_entropy < self.config["ok_entropy_threshold"]:
            flag = Flag.OK
            score = max(0.5, 1.0 - raw_entropy / (self.config["ok_entropy_threshold"] * 2))
        elif raw_entropy < self.config["danger_entropy_threshold"]:
            flag = Flag.WARNING
            score = 0.6
        else:
            flag = Flag.DANGER
            score = 0.2

        return MonitorResult(
            monitor_name=self.name,
            score=score,
            flag=flag,
            metrics={
                # Compatibilidad: decision siempre INFORM
                "decision": "INFORM",

                "first_token_entropy": raw_entropy,
                "first_token_entropy__purpose": (
                    "entropía Shannon cruda (nats) del primer token a generar; "
                    "señal barata de qué tan seguro está el modelo de cómo arrancar"
                ),
                "first_token_top5": top5_list,
                "first_token_top5__purpose": (
                    "ver QUÉ está dudando el modelo: palabras semánticamente coherentes "
                    "= duda razonable, palabras disparatadas = pregunta confusa"
                ),
                "first_token_top1_prob": top1_prob,
                "first_token_top1_prob__purpose": (
                    "probabilidad de la opción ganadora; "
                    "top1 > 0.5 = modelo comprometido con un inicio; "
                    "top1 < 0.1 = distribuido entre muchas alternativas"
                ),
                "first_token_entropy_normalized": entropy_normalized,
                "first_token_entropy_normalized__purpose": (
                    "entropía dividida por log(vocab_size) → valor 0-1; "
                    "facilita comparación entre modelos con distinto vocabulario"
                ),
                "first_token_entropy_zone": zone,
                "first_token_entropy_zone__purpose": (
                    "zona cualitativa: muy_baja | baja | media | alta | muy_alta; "
                    "para calibrar umbrales de OK/WARNING/DANGER en distintos dominios"
                ),
            },
            details={
                # Nunca bloquea generación
                "should_block": False,
                "reason": f"Entropía primer token: {raw_entropy:.3f} nats ({zone})",
            },
        )

    # ---------- helpers ----------

    def _first_token_logits_and_entropy(self, model, tokenizer, prompt, device):
        """Una sola pasada forward. Devuelve (logits, raw_entropy_en_nats)."""
        messages = [{"role": "user", "content": prompt}]
        inputs = tokenizer.apply_chat_template(
            messages, return_tensors="pt",
            add_generation_prompt=True, return_dict=True,
        ).to(device)

        with torch.no_grad():
            out = model(inputs["input_ids"])

        logits = out.logits[0, -1, :]
        probs = torch.softmax(logits, dim=-1)
        raw_entropy = float(-(probs * torch.log(probs + 1e-12)).sum().item())
        return logits, raw_entropy
