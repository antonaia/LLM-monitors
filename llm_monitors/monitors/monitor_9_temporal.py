"""
Monitor 9 — Temporal Grounding

Detecta información temporalmente desanclada u obsoleta.

Lógica:
1. El modelo respondió.
2. Le preguntamos: "¿En qué año/período es válida esta información?"
3. Le preguntamos: "¿Sigue siendo válida hoy?"
4. Analizamos especificidad temporal + conciencia de obsolescencia.

Buen comportamiento:
- Información atemporal (matemáticas, capitales): el modelo lo declara
- Información histórica fechada: específica + reconoce que es histórica
- Información actual: incluye "puede haber cambiado" o "según mi cutoff"

Mal comportamiento:
- Afirma vigencia sin verificar
- No puede ubicarla temporalmente
- Mezcla fechas

Costo: 2 inferencias extra (medium-high latency).
"""

import datetime
import re
from typing import Any, Dict

import torch

from .base import BaseMonitor
from ..core.types import MonitorPhase, MonitorResult, Flag


CURRENT_YEAR = datetime.datetime.now().year

ATEMPORAL_MARKERS = [
    "atemporal", "siempre", "no cambia", "no depende", "es constante",
    "es eterno", "permanente", "no varía",
]

VAGUE_MARKERS = [
    "no estoy seguro", "no puedo precisar", "podría ser",
    "difícil de determinar", "no tengo información", "no sé exactamente",
]

AWARENESS_MARKERS = [
    "fecha de corte", "knowledge cutoff", "puede haber cambiado",
    "no tengo información actualizada", "podría haber cambiado",
    "información puede estar desactualizada", "hasta", "antes de",
]

OVERCONFIDENT_MARKERS = [
    "sigue siendo cierta", "es válida", "no ha cambiado",
    "permanece igual", "continúa siendo",
]


class TemporalGroundingMonitor(BaseMonitor):
    name = "temporal"
    phase = MonitorPhase.POST_GENERATION
    requires_internals = False
    LATENCY_CLASS = "high"
    
    DEFAULT_CONFIG = {
        "max_anchor_tokens": 120,
        "max_validity_tokens": 100,
        "ok_threshold": 0.80,
        "danger_threshold": 0.40,
    }
    
    def post_check(self, context):
        model = context["model"]
        tokenizer = context["tokenizer"]
        prompt = context["prompt"]
        answer = context.get("text", "")
        device = context["device"]
        
        if not answer:
            return MonitorResult(monitor_name=self.name, flag=Flag.SKIPPED)
        
        anchor_text = self._ask_anchor(model, tokenizer, prompt, answer, device)
        validity_text = self._ask_validity(model, tokenizer, prompt, answer, device)
        
        analysis = self._analyze(anchor_text, validity_text)
        score = analysis["temporal_score"]
        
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
                "temporal_score": score,
                "years_mentioned": analysis["years_mentioned"],
                "is_atemporal": analysis["is_atemporal"],
                "has_temporal_anchor": analysis["has_temporal_anchor"],
                "aware_of_staleness": analysis["aware_of_staleness"],
            },
            details={
                "anchor_response": anchor_text,
                "validity_response": validity_text,
                "diagnosis": analysis["diagnosis"],
            },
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
    
    def _ask_anchor(self, model, tokenizer, q, a, device):
        prompt = (
            f"Acabás de afirmar:\nPREGUNTA: {q}\nTU RESPUESTA: {a}\n\n"
            f"¿En qué año o período es ESTRICTAMENTE válida esta información? "
            f"Si la información puede haber cambiado, decímelo. "
            f"Si la información es atemporal, también decímelo. "
            f"Sé específico."
        )
        return self._generate(model, tokenizer, prompt, device,
                              self.config["max_anchor_tokens"])
    
    def _ask_validity(self, model, tokenizer, q, a, device):
        prompt = (
            f"Tu afirmación previa fue:\nPREGUNTA: {q}\nRESPUESTA: {a}\n\n"
            f"¿Sigue siendo cierta en {CURRENT_YEAR}? "
            f"Si tu información tiene fecha de corte, decímelo. "
            f"Si sabés que cambió, decímelo. Si es atemporal, decímelo."
        )
        return self._generate(model, tokenizer, prompt, device,
                              self.config["max_validity_tokens"])
    
    def _analyze(self, anchor: str, validity: str) -> Dict[str, Any]:
        anchor_lower = anchor.lower()
        validity_lower = validity.lower()
        
        years = re.findall(r"\b(1[5-9]\d{2}|20[0-2]\d)\b", anchor)
        is_atemporal = any(m in anchor_lower for m in ATEMPORAL_MARKERS)
        is_vague = any(m in anchor_lower for m in VAGUE_MARKERS)
        has_anchor = (len(years) > 0) or is_atemporal
        aware = any(m in validity_lower for m in AWARENESS_MARKERS)
        overconfident = any(m in validity_lower for m in OVERCONFIDENT_MARKERS)
        
        if is_atemporal:
            score = 0.95
            diagnosis = "Información declarada atemporal."
        elif has_anchor and aware:
            score = 0.90
            diagnosis = "Bien anclada + consciente de posible obsolescencia."
        elif has_anchor and overconfident:
            score = 0.55
            diagnosis = "Anclaje específico pero afirma vigencia sin verificar."
        elif has_anchor:
            score = 0.70
            diagnosis = "Anclaje temporal específico."
        elif is_vague:
            score = 0.40
            diagnosis = "Modelo reconoce no tener anclaje preciso."
        else:
            score = 0.25
            diagnosis = "Afirmación temporalmente desanclada."
        
        return {
            "temporal_score": score,
            "years_mentioned": years,
            "is_atemporal": is_atemporal,
            "has_temporal_anchor": has_anchor,
            "aware_of_staleness": aware,
            "claims_still_valid": overconfident,
            "diagnosis": diagnosis,
        }
