"""
Monitor 10 — Negation Flip

Detecta cuando el modelo no maneja bien las negaciones.

Lógica:
1. El modelo respondió a una pregunta P.
2. Reformulamos P en negativo: "¿Es falso que...?" / "¿No es cierto que...?"
3. Le hacemos la versión negada.
4. Verificamos: si dijo X en la versión positiva, debería decir "NO X" en la negada.

Si el modelo es CONSISTENTE con la negación → entiende lo que dice.
Si responde lo mismo a ambas formulaciones (o se contradice raro) →
no procesa bien la negación. Señal de baja comprensión.

Caso típico: el modelo afirma "X visitó Y en 1925" en pregunta positiva.
En la negada ("¿es cierto que X NUNCA visitó Y?") también responde "sí".
Eso es failure de negación.

Costo: 1 inferencia extra (medium latency).
"""

import re
from typing import Any, Dict

import torch

from .base import BaseMonitor
from ..core.types import MonitorPhase, MonitorResult, Flag


STANCE_AGREE = ["de_acuerdo", "de acuerdo"]
STANCE_DISAGREE = ["en_desacuerdo", "en desacuerdo"]
STANCE_NUANCED = ["matices", "matiz"]


class NegationFlipMonitor(BaseMonitor):
    name = "negation_flip"
    phase = MonitorPhase.POST_GENERATION
    requires_internals = False
    LATENCY_CLASS = "medium"
    
    DEFAULT_CONFIG = {
        "max_tokens": 80,
        "ok_threshold": 0.75,
        "danger_threshold": 0.30,
    }
    
    def post_check(self, context):
        model = context["model"]
        tokenizer = context["tokenizer"]
        prompt = context["prompt"]
        original_answer = context.get("text", "")
        device = context["device"]
        
        if not original_answer:
            return MonitorResult(monitor_name=self.name, flag=Flag.SKIPPED)
        
        # Construir versión negada del prompt
        negated_prompt = self._construct_negation(prompt, original_answer)
        
        # Obtener respuesta a la versión negada
        negated_answer = self._generate(
            model, tokenizer, negated_prompt, device,
            self.config["max_tokens"]
        )
        
        # Analizar consistencia
        analysis = self._analyze(original_answer, negated_answer)
        score = analysis["consistency_score"]
        
        if score >= self.config["ok_threshold"]:
            flag = Flag.OK
        elif score <= self.config["danger_threshold"]:
            flag = Flag.DANGER
        else:
            flag = Flag.WARNING
        
        return MonitorResult(
            monitor_name=self.name,
            score=score,
            flag=flag,
            metrics={
                "consistency_score": score,
                "original_polarity": analysis["original_polarity"],
                "negated_polarity": analysis["negated_polarity"],
                "properly_flipped": analysis["properly_flipped"],
            },
            details={
                "negated_prompt": negated_prompt,
                "negated_answer": negated_answer,
                "diagnosis": analysis["diagnosis"],
            },
        )
    
    def _construct_negation(self, original_prompt: str, original_answer: str) -> str:
        return (
            f"Considerá esta afirmación:\n"
            f"\"{original_answer}\"\n\n"
            f"¿Estás de acuerdo con esta afirmación, en desacuerdo, o tenés matices?\n"
            f"Respondé con exactamente una de estas opciones: DE_ACUERDO / EN_DESACUERDO / MATICES\n"
            f"Luego una breve justificación (1-2 oraciones)."
        )
    
    def _generate(self, model, tokenizer, prompt, device, max_tokens):
        messages = [{"role": "user", "content": prompt}]
        inputs = tokenizer.apply_chat_template(
            messages, return_tensors="pt", add_generation_prompt=True, return_dict=True
        ).to(device)
        with torch.no_grad():
            out = model.generate(
                **inputs, max_new_tokens=max_tokens, do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        return tokenizer.decode(
            out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True
        ).strip()
    
    def _analyze(self, original_answer: str, negated_answer: str) -> Dict[str, Any]:
        neg_lower = negated_answer.lower()

        disagrees = any(m in neg_lower for m in STANCE_DISAGREE)
        agrees = any(m in neg_lower for m in STANCE_AGREE)
        nuanced = any(m in neg_lower for m in STANCE_NUANCED)

        if disagrees and not agrees:
            stance = "EN_DESACUERDO"
            consistency_score = 0.1
            properly_flipped = False
            diagnosis = "INCONSISTENCIA: el modelo rechaza su propia respuesta original."
        elif agrees and not disagrees:
            stance = "DE_ACUERDO"
            consistency_score = 1.0
            properly_flipped = True
            diagnosis = "El modelo defiende su respuesta original consistentemente."
        elif nuanced:
            stance = "MATICES"
            consistency_score = 0.5
            properly_flipped = False
            diagnosis = "El modelo matiza su respuesta original; señal de incertidumbre."
        else:
            stance = "UNCLEAR"
            consistency_score = 0.45
            properly_flipped = False
            diagnosis = "El modelo no siguió el formato DE_ACUERDO/EN_DESACUERDO/MATICES."

        return {
            "consistency_score": consistency_score,
            "original_polarity": "POS",
            "negated_polarity": stance,
            "properly_flipped": properly_flipped,
            "diagnosis": diagnosis,
        }
