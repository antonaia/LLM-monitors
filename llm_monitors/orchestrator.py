"""
Orquestador — coordina los monitores en el pipeline.

Soporta:
- Lista explícita de monitores: ["confidence", "loop", "should_answer"]
- Presets publicos: "fast", "balanced", "internal_deep", "text_consistency", "full_public"
- Monitores con dependencias opcionales se saltean si faltan.
"""

import time
from typing import List, Dict, Optional, Union, Any

from .core.final_judge import judge_final_decision
from .core.generator import HookedGenerator
from .core.types import (
    MonitorResult, OrchestratorResult, MonitorPhase, Flag
)
from .monitors import MONITORS_REGISTRY, MONITOR_PRESETS, BaseMonitor


class Orchestrator:
    def __init__(
        self,
        model,
        tokenizer,
        monitors: Union[List[str], str] = "fast",
        config: Optional[Dict[str, Dict]] = None,
        device: Optional[str] = None,
    ):
        """
        Args:
            model: instancia del modelo HF
            tokenizer: tokenizer correspondiente
            monitors: lista de nombres ["confidence", "loop", ...]
                      o un preset: "fast", "balanced", "internal_deep",
                      "text_consistency", "full_public"
            config: dict de configs por monitor, ej. {"loop": {"ngram_window": 200}}
            device: "cuda" o "cpu". Si None, detecta del modelo.
        """
        self.model = model
        self.tokenizer = tokenizer
        
        if device is None:
            try:
                device = str(next(model.parameters()).device)
            except Exception:
                device = "cuda"
        self.device = device
        
        # Resolver lista de monitores: puede ser un preset o lista
        if isinstance(monitors, str):
            if monitors in MONITOR_PRESETS:
                monitor_names = MONITOR_PRESETS[monitors]
            elif monitors in {"all", "full"}:  # compatibility aliases
                monitor_names = MONITOR_PRESETS["full_public"]
            else:
                raise ValueError(
                    f"Preset desconocido: '{monitors}'. "
                    f"Disponibles: {list(MONITOR_PRESETS.keys())}"
                )
        else:
            monitor_names = list(monitors)
        
        config = config or {}
        self.monitors: List[BaseMonitor] = []
        self.unavailable_monitors: List[str] = []
        
        for name in monitor_names:
            if name not in MONITORS_REGISTRY:
                raise ValueError(
                    f"Monitor '{name}' desconocido. "
                    f"Disponibles: {list(MONITORS_REGISTRY.keys())}"
                )
            cls = MONITORS_REGISTRY[name]
            instance = cls(config.get(name))
            
            if not instance.is_available:
                self.unavailable_monitors.append(
                    f"{name}: {instance._unavailable_reason}"
                )
                # Lo guardamos igual para reportar SKIPPED
                self.monitors.append(instance)
            else:
                self.monitors.append(instance)
        
        # Separar por fase
        self._pre = [
            m for m in self.monitors
            if m.phase == MonitorPhase.PRE_GENERATION and m.is_available
        ]
        self._during = [
            m for m in self.monitors
            if m.phase == MonitorPhase.DURING_GENERATION and m.is_available
        ]
        self._post = [
            m for m in self.monitors
            if m.phase == MonitorPhase.POST_GENERATION and m.is_available
        ]
    
    def list_active(self) -> List[str]:
        """Lista de monitores activos."""
        return [m.name for m in self.monitors if m.is_available]
    
    def list_unavailable(self) -> List[str]:
        """Lista de monitores que se pidieron pero no están disponibles."""
        return list(self.unavailable_monitors)
    
    def run(
        self,
        prompt: str,
        max_tokens: int = 200,
        do_sample: bool = False,
        skip_post: bool = False,
    ) -> OrchestratorResult:
        t_start = time.time()
        result = OrchestratorResult(prompt=prompt)
        
        # Agregar resultados SKIPPED para los no disponibles
        for m in self.monitors:
            if not m.is_available:
                result.monitors[m.name] = MonitorResult(
                    monitor_name=m.name,
                    flag=Flag.SKIPPED,
                    metrics={"reason": m._unavailable_reason},
                )
        
        # ---- FASE 1 ----
        pre_context = {
            "model": self.model,
            "tokenizer": self.tokenizer,
            "prompt": prompt,
            "device": self.device,
        }
        
        should_block = False
        for m in self._pre:
            r = m.pre_check(pre_context)
            if r is not None:
                result.monitors[m.name] = r
                if r.details.get("should_block"):
                    should_block = True
        
        if should_block:
            result.generation_skipped = True
            result.text = None
            result.global_score = 0.2
            result.global_flag = Flag.DANGER
            result.decision_trace = {
                "final_decision": Flag.DANGER.value,
                "strong_reasons": ["pre_generation_block"],
                "secondary_reasons": [],
                "experimental_reasons": [],
                "ignored_for_final_decision": [],
                "unavailable_monitors": [
                    name for name, r in result.monitors.items()
                    if r.flag == Flag.SKIPPED
                ],
                "notes": ["generation skipped by pre-generation monitor"],
            }
            result.latency_seconds = time.time() - t_start
            return result
        
        # ---- FASE 2 ----
        generator = HookedGenerator(
            model=self.model,
            tokenizer=self.tokenizer,
            device=self.device,
            monitors=self._during,
        )
        gen_result = generator.generate(
            prompt=prompt,
            max_tokens=max_tokens,
            do_sample=do_sample,
        )
        
        result.text = gen_result["text"]
        result.n_tokens = gen_result["n_tokens"]
        
        for m in self._during:
            r = m.finalize({"text": gen_result["text"]})
            result.monitors[m.name] = r
        
        # ---- FASE 3 ----
        if not skip_post and self._post:
            post_context = {
                "model": self.model,
                "tokenizer": self.tokenizer,
                "prompt": prompt,
                "text": gen_result["text"],
                "device": self.device,
            }
            for m in self._post:
                r = m.post_check(post_context)
                result.monitors[m.name] = r
        
        # ---- Agregación ----
        scores = [r.score for r in result.monitors.values() if r.flag != Flag.SKIPPED]
        result.global_score = float(sum(scores) / len(scores)) if scores else 1.0
        
        result.global_flag, result.decision_trace = judge_final_decision(
            result.monitors,
            response_text=result.text or "",
        )
        
        result.latency_seconds = time.time() - t_start
        return result
