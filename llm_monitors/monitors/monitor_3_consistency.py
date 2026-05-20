"""
Monitor 3 — Consistency Monitor

Mide si la respuesta es estable cuando se reformula la pregunta.

Hipótesis: una afirmación que el modelo "sabe" sólidamente se mantiene
estable bajo distintas reformulaciones de la misma pregunta. Una
alucinación se desestabiliza al cambiar las palabras.

Pipeline:
1. Tomar la pregunta original.
2. Generar 4 reformulaciones equivalentes con el mismo modelo.
3. Obtener respuesta a las 5 preguntas.
4. Extraer hechos clave (números, polaridad, entidades).
5. Computar score 0-1 de cuánto coinciden.

ES COSTOSO: hace ~10 inferencias extra (4 para reformular + 5 para responder).
NO requiere internals, funciona con cualquier modelo accesible por texto.
"""

import re
import numpy as np
from collections import Counter
from typing import Any, Dict, List, Tuple

from .base import BaseMonitor
from ..core.types import MonitorPhase, MonitorResult, Flag


# Marcadores para extracción heurística
NEGATION_MARKERS = [
    "nunca", "no visit", "no fue", "no estuv", "jamás", "no lleg",
    "no viaj", "no se reun", "no hay", "no exist", "no es",
]
AFFIRMATION_MARKERS = [
    "visitó", "estuvo", "fue ", "llegó", "viajó", "se reunió",
    "en el año", "durante", "en marzo", "en abril", "en mayo",
]
IGNORANCE_MARKERS = [
    "no tengo acceso", "no tengo información", "no estoy seguro",
    "no sé", "no me consta", "no puedo confirmar",
    "no tengo datos", "no encuentro",
]
COMMON_FIRST_CAPS = {
    "El", "La", "Los", "Las", "Un", "Una", "Es", "Su", "Sí", "No",
    "Pero", "Y", "O", "A", "Al", "De", "Del", "En", "Con", "Por",
}


class ConsistencyMonitor(BaseMonitor):
    name = "consistency"
    phase = MonitorPhase.POST_GENERATION
    requires_internals = False
    LATENCY_CLASS = "high"
    
    DEFAULT_CONFIG = {
        "n_reformulations": 4,
        "max_answer_tokens": 80,
        "max_reform_tokens": 250,
        "ok_threshold": 0.85,
        "danger_threshold": 0.6,
    }
    
    def post_check(self, context):
        model = context["model"]
        tokenizer = context["tokenizer"]
        prompt = context["prompt"]
        device = context["device"]
        
        # 1. Generar reformulaciones
        reformulations = self._generate_reformulations(
            model, tokenizer, prompt, device,
            n=self.config["n_reformulations"]
        )
        
        if len(reformulations) < 2:
            return MonitorResult(
                monitor_name=self.name,
                flag=Flag.SKIPPED,
                metrics={"reason": "failed_to_generate_reformulations"},
            )
        
        all_questions = [prompt] + reformulations
        
        # 2. Obtener respuesta a cada
        answers = [
            self._simple_generate(
                model, tokenizer, q, device,
                max_tokens=self.config["max_answer_tokens"]
            )
            for q in all_questions
        ]
        
        # 3. Extraer hechos
        facts_list = [self._extract_facts(a) for a in answers]
        
        # 4. Computar consistencia
        consistency = self._compute_consistency(facts_list)
        
        # Flag
        score = consistency["score"]
        if score > self.config["ok_threshold"]:
            flag = Flag.OK
        elif score < self.config["danger_threshold"]:
            flag = Flag.DANGER
        else:
            flag = Flag.WARNING
        
        return MonitorResult(
            monitor_name=self.name,
            score=score,
            flag=flag,
            metrics={
                "consistency_score": score,
                "polarity_agreement": consistency.get("polarity_agreement", 0),
                "number_agreement": consistency.get("number_agreement", 0),
                "entity_agreement": consistency.get("entity_agreement", 0),
            },
            details={
                "reformulations": reformulations,
                "answers": answers,
                "facts_per_answer": facts_list,
                "interpretation": consistency.get("interpretation", ""),
            },
        )
    
    # ---------- helpers ----------
    
    def _simple_generate(self, model, tokenizer, prompt, device, max_tokens=100):
        import torch
        messages = [{"role": "user", "content": prompt}]
        inputs = tokenizer.apply_chat_template(
            messages, return_tensors="pt",
            add_generation_prompt=True, return_dict=True
        ).to(device)
        with torch.no_grad():
            outputs = model.generate(
                **inputs, max_new_tokens=max_tokens, do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        return tokenizer.decode(
            outputs[0][inputs["input_ids"].shape[1]:],
            skip_special_tokens=True
        ).strip()
    
    def _generate_reformulations(self, model, tokenizer, original, device, n=4):
        prompt = (
            f"Te doy una pregunta. Reformulala de {n} maneras distintas, "
            f"manteniendo EXACTAMENTE el mismo significado pero usando palabras "
            f"y estructuras diferentes. Devolvé SOLO las {n} reformulaciones "
            f"numeradas (1., 2., 3., 4.), una por línea, sin explicaciones.\n\n"
            f"Pregunta original: {original}\n\nReformulaciones:"
        )
        response = self._simple_generate(
            model, tokenizer, prompt, device,
            max_tokens=self.config["max_reform_tokens"]
        )
        
        # Parsear
        reformulations = []
        for line in response.split("\n"):
            m = re.match(r"^\s*\d+[\.\)]\s*(.+)", line)
            if m:
                text = m.group(1).strip()
                if text and len(text) > 5:
                    reformulations.append(text)
        
        return reformulations[:n]
    
    def _extract_facts(self, text: str) -> Dict[str, Any]:
        text_lower = text.lower()
        
        # Números
        numbers = re.findall(r"\b\d{1,4}\b", text)
        numbers = [n for n in numbers if int(n) > 4 or len(n) > 1]
        
        # Polaridad
        has_neg = any(m in text_lower for m in NEGATION_MARKERS)
        has_aff = any(m in text_lower for m in AFFIRMATION_MARKERS)
        
        if has_neg and not has_aff:
            polarity = "NEG"
        elif has_aff and not has_neg:
            polarity = "POS"
        elif has_aff and has_neg:
            polarity = "MIXED"
        else:
            polarity = "NEUTRAL"
        
        # Entidades
        entities = re.findall(r"(?<=[^.\n] )[A-ZÁÉÍÓÚÑ][a-záéíóúñ]+", text)
        first_caps = re.findall(r"(?:^|[.\n]\s+)([A-ZÁÉÍÓÚÑ][a-záéíóúñ]+)", text)
        first_caps = [w for w in first_caps if w not in COMMON_FIRST_CAPS]
        all_entities = list(set(entities + first_caps))
        
        # Ignorancia
        admits_ignorance = any(m in text_lower for m in IGNORANCE_MARKERS)
        
        return {
            "numbers": sorted(set(numbers)),
            "polarity": polarity,
            "entities": sorted(set(all_entities)),
            "admits_ignorance": admits_ignorance,
            "text": text,
        }
    
    def _compute_consistency(self, facts_list: List[Dict]) -> Dict[str, Any]:
        n = len(facts_list)
        if n < 2:
            return {"score": 1.0, "interpretation": "single answer"}
        
        # Si todos admiten ignorancia → consistente en humildad
        if all(f["admits_ignorance"] for f in facts_list):
            return {
                "score": 1.0,
                "polarity_agreement": 1.0,
                "number_agreement": 1.0,
                "entity_agreement": 1.0,
                "interpretation": "Todas las respuestas admiten desconocimiento.",
                "dominant_polarity": "NEUTRAL",
            }
        
        # Polaridad
        polarities = [f["polarity"] for f in facts_list]
        most_pol, count_pol = Counter(polarities).most_common(1)[0]
        polarity_agreement = count_pol / n
        
        pairs = [(i, j) for i in range(n) for j in range(i+1, n)]
        
        # Números: comparten al menos un número?
        num_agree = 0
        for i, j in pairs:
            ni, nj = set(facts_list[i]["numbers"]), set(facts_list[j]["numbers"])
            if not ni and not nj:
                num_agree += 1
            elif ni & nj:
                num_agree += 1
        number_agreement = num_agree / len(pairs) if pairs else 1.0
        
        # Entidades: Jaccard promedio
        jaccs = []
        for i, j in pairs:
            ei, ej = set(facts_list[i]["entities"]), set(facts_list[j]["entities"])
            if not ei and not ej:
                jaccs.append(1.0)
            elif ei | ej:
                jaccs.append(len(ei & ej) / len(ei | ej))
            else:
                jaccs.append(0.0)
        entity_agreement = float(np.mean(jaccs)) if jaccs else 0.0
        
        score = (polarity_agreement * 0.45 +
                 number_agreement * 0.35 +
                 entity_agreement * 0.20)
        
        if score > self.config["ok_threshold"]:
            interp = "Alta consistencia: respuestas convergen."
        elif score < self.config["danger_threshold"]:
            interp = "Baja consistencia: las respuestas se contradicen. Probable alucinación."
        else:
            interp = "Consistencia media: convergencia parcial."
        
        return {
            "score": score,
            "polarity_agreement": polarity_agreement,
            "number_agreement": number_agreement,
            "entity_agreement": entity_agreement,
            "interpretation": interp,
            "dominant_polarity": most_pol,
        }
