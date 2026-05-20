"""
Clase base para todos los monitores.

REQUISITOS que cada monitor declara (afectan lo que el generador habilita):
    requires_attentions: necesita matrices de atención (attn_implementation="eager")
    requires_hidden_states: necesita hidden states (output_hidden_states=True)
    requires_internals: necesita logits crudos del forward pass
    requires_external_resource: depende de algo externo (2do modelo, sae_lens, etc.)

Si requires_external_resource=True, el monitor puede declararse "no disponible"
en su __init__ con mark_unavailable(reason). El orquestador lo saltea sin romper.

LATENCY_CLASS: ayuda al usuario a decidir qué activar.
    "low"       — costo despreciable (durante generación, sin extras)
    "medium"    — 2-3x latencia base (genera muestras o consultas extras)
    "high"      — 5-10x latencia base (multiples inferencias)
    "very_high" — requiere ablations o procesamiento intensivo
"""

from typing import Any, Dict, Optional

from ..core.types import MonitorPhase, MonitorResult, Flag


class BaseMonitor:
    name: str = "base"
    phase: MonitorPhase = MonitorPhase.POST_GENERATION
    
    requires_attentions: bool = False
    requires_hidden_states: bool = False
    requires_internals: bool = False
    requires_external_resource: bool = False
    
    LATENCY_CLASS: str = "low"
    
    DEFAULT_CONFIG: Dict[str, Any] = {}
    
    def __init__(self, config: Optional[Dict] = None):
        merged = dict(self.DEFAULT_CONFIG)
        if config:
            merged.update(config)
        self.config = merged
        self._available = True
        self._unavailable_reason = ""
    
    @property
    def is_available(self) -> bool:
        return self._available
    
    def mark_unavailable(self, reason: str):
        self._available = False
        self._unavailable_reason = reason
    
    def pre_check(self, context: Dict[str, Any]) -> Optional[MonitorResult]:
        return None
    
    def initialize(self, context: Dict[str, Any]) -> None:
        pass

    def pre_sample(self, context: Dict[str, Any]) -> None:
        """
        Se llama ANTES del sampling. El monitor puede modificar context['logits']
        para intervenir en la elección del próximo token.

        context contiene: logits (mutable), attentions, hidden_states, step,
        instr_len, model, tokenizer, device.
        """
        pass
    
    def update(self, context: Dict[str, Any]) -> None:
        pass
    
    def post_check(self, context: Dict[str, Any]) -> MonitorResult:
        return MonitorResult(monitor_name=self.name)
    
    def finalize(self, context: Dict[str, Any]) -> MonitorResult:
        return MonitorResult(monitor_name=self.name)
    
    def __repr__(self):
        avail = "OK" if self._available else f"UNAVAILABLE({self._unavailable_reason})"
        return f"<{self.__class__.__name__} name={self.name} phase={self.phase.value} {avail}>"
