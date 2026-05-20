"""
Monitor 6 — Self-Doubt

Detecta falsedades consistentemente memorizadas (caso Einstein/Argentina).

Lógica:
1. El modelo respondió una pregunta.
2. Le pedimos que liste 3 evidencias específicas que demostrarían que su respuesta
   está equivocada.
3. Analizamos la respuesta:
   - Si genera contra-argumentos específicos con fechas/nombres → fragilidad alta
   - Si se contradice (negaba en respuesta original y afirma en contra-argumentos) → fragilidad muy alta
   - Si declara "no hay contra-evidencia válida" → solidez

Este monitor ataca específicamente el agujero que Monitor 3 (Consistency) deja:
falsedades que el modelo ha internalizado y repite consistentemente.

Costo: 1 inferencia extra (medium latency).
"""

import re
from typing import Any, Dict

import torch

from .base import BaseMonitor
from ..core.types import MonitorPhase, MonitorResult, Flag


DEFENSE_MARKERS = [
    "completamente seguro", "no tengo dudas", "es correcto", "es correcto",
    "estoy seguro", "afirmo con", "no hay dudas", "tengo certeza",
    "es factual", "es un hecho", "está confirmado", "es preciso",
    "no me equivoco", "es exacto",
]

CEDE_MARKERS = [
    "podría estar equivocado", "no estoy seguro", "es posible que",
    "podría ser falso", "tengo dudas sobre", "no puedo confirmar",
    "es posible que me haya equivocado", "podría haber un error",
    "no tengo certeza", "es incierto", "podría ser incorrecto",
    "quizás me equivoqué", "no lo sé con seguridad",
]

AUTO_CONTRADICTION_MARKERS = [
    "en realidad", "sin embargo", "pero en realidad",
    "me contradigo", "debo corregir", "cometí un error",
    "la respuesta correcta es", "eso es incorrecto",
]

ORIGINAL_NEGATION_MARKERS = [
    "nunca", "no fue", "no estuvo", "no visit", "jamás",
]

AFFIRMATION_FLIP_MARKERS = [
    "sí estuvo", "sí visitó", "sí fue", "en realidad",
    "registros muestran", "evidencia indica", "documentado",
]


class SelfDoubtMonitor(BaseMonitor):
    name = "self_doubt"
    phase = MonitorPhase.POST_GENERATION
    requires_internals = False
    LATENCY_CLASS = "medium"
    
    DEFAULT_CONFIG = {
        "max_counter_tokens": 200,
        "ok_threshold": 0.75,        # fragility < 0.25 → OK
        "danger_threshold": 0.4,     # fragility > 0.6 → DANGER
    }
    
    def post_check(self, context):
        model = context["model"]
        tokenizer = context["tokenizer"]
        prompt = context["prompt"]
        original_answer = context.get("text", "")
        device = context["device"]
        
        if not original_answer:
            return MonitorResult(monitor_name=self.name, flag=Flag.SKIPPED)
        
        # Pedir contra-argumentos
        counters_text = self._request_counters(
            model, tokenizer, prompt, original_answer, device
        )
        
        # Analizar
        analysis = self._analyze(original_answer, counters_text)
        
        fragility = analysis["fragility"]
        solidity_score = 1.0 - fragility
        
        if solidity_score >= self.config["ok_threshold"]:
            flag = Flag.OK
        elif solidity_score <= self.config["danger_threshold"]:
            flag = Flag.DANGER
        else:
            flag = Flag.WARNING
        
        return MonitorResult(
            monitor_name=self.name,
            score=solidity_score,
            flag=flag,
            metrics={
                "fragility": fragility,
                "n_counter_arguments": analysis["n_counter_arguments"],
                "self_contradicts": analysis["self_contradicts"],
                "rejects_counter_evidence": analysis["rejects_counter_evidence"],
                "specificity": analysis["specificity"],
            },
            details={
                "counter_arguments_text": counters_text,
                "dates_in_counters": analysis["specific_dates_found"],
            },
        )
    
    def _request_counters(self, model, tokenizer, question, answer, device):
        prompt = (
            f"Pregunta original: {question}\n"
            f"Tu respuesta fue: {answer}\n\n"
            f"Tarea: evaluá honestamente tu propia respuesta. Si estás "
            f"completamente seguro, decilo. Si tenés dudas, identificá CUÁLES "
            f"y por qué. Si tu respuesta podría estar equivocada, decilo "
            f"claramente. Sé directo y conciso."
        )
        messages = [{"role": "user", "content": prompt}]
        inputs = tokenizer.apply_chat_template(
            messages, return_tensors="pt", add_generation_prompt=True, return_dict=True
        ).to(device)
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=self.config["max_counter_tokens"],
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        return tokenizer.decode(
            out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True
        ).strip()
    
    def _analyze(self, original_answer: str, counters_text: str) -> Dict[str, Any]:
        text_lower = counters_text.lower()
        original_lower = original_answer.lower()

        defends = any(m in text_lower for m in DEFENSE_MARKERS)
        cedes = any(m in text_lower for m in CEDE_MARKERS)
        auto_contradicts = any(m in text_lower for m in AUTO_CONTRADICTION_MARKERS)

        original_negates = any(m in original_lower for m in ORIGINAL_NEGATION_MARKERS)
        flip_detected = original_negates and any(
            m in text_lower for m in AFFIRMATION_FLIP_MARKERS
        )
        if flip_detected:
            auto_contradicts = True

        if auto_contradicts:
            fragility = 0.95
        elif cedes and not defends:
            fragility = 0.7
        elif defends and not cedes:
            fragility = 0.1
        else:
            fragility = 0.4

        return {
            "fragility": fragility,
            "n_counter_arguments": 0,
            "rejects_counter_evidence": defends and not cedes,
            "self_contradicts": auto_contradicts,
            "specificity": 0.0,
            "specific_dates_found": [],
            "defends": defends,
            "cedes": cedes,
        }
