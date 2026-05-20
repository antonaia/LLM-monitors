"""
Tipos compartidos del sistema.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional


class MonitorPhase(Enum):
    """
    Cuándo se ejecuta el monitor en el pipeline.
    
    PRE_GENERATION: antes de generar. Puede bloquear la generación si decide.
    DURING_GENERATION: durante generación. Mide y opcionalmente interviene.
    POST_GENERATION: después de generar. Solo análisis, costo extra.
    """
    PRE_GENERATION = "pre"
    DURING_GENERATION = "during"
    POST_GENERATION = "post"


class Flag(str, Enum):
    """Severidad del resultado de un monitor."""
    OK = "OK"
    WARNING = "WARNING"
    DANGER = "DANGER"
    SKIPPED = "SKIPPED"


class Decision(str, Enum):
    """Decisión operativa derivada del análisis."""
    OK = "OK"
    ADVERTIR = "ADVERTIR"
    ESCALAR = "ESCALAR"
    BLOQUEAR = "BLOQUEAR"
    REVISION_HUMANA = "REVISION_HUMANA"


# Valores canónicos de next_step. Tipados estrictamente.
NEXT_STEP_VALUES = frozenset({
    "responder",
    "advertir",
    "modelo_mayor",
    "buscar_externo",
    "pedir_clarificacion",
    "humano",
    "bloquear",
})


@dataclass
class DecisionRouting:
    """Decisión operativa con razón y siguiente paso."""
    decision: Decision = Decision.OK
    reason: str = ""
    allowed_action: bool = True
    next_step: str = "responder"  # Solo valores de NEXT_STEP_VALUES
    confidence_in_decision: float = 1.0
    
    def __post_init__(self):
        if self.next_step not in NEXT_STEP_VALUES:
            raise ValueError(
                f"next_step inválido: '{self.next_step}'. "
                f"Permitidos: {sorted(NEXT_STEP_VALUES)}"
            )


@dataclass
class MonitorResult:
    """
    Resultado de un monitor individual.
    
    Atributos:
        monitor_name: identificador del monitor
        score: 0-1, 1 = mejor (sin problemas detectados)
        flag: severidad cualitativa
        metrics: números clave del monitor
        details: información adicional (curvas, eventos, etc.)
        intervened: si el monitor modificó la generación
        intervention_log: registro de intervenciones aplicadas
    """
    monitor_name: str
    score: float = 1.0
    flag: Flag = Flag.OK
    metrics: Dict[str, Any] = field(default_factory=dict)
    details: Dict[str, Any] = field(default_factory=dict)
    intervened: bool = False
    intervention_log: List[Dict[str, Any]] = field(default_factory=list)


@dataclass
class OrchestratorResult:
    """
    Resultado completo del pipeline.
    
    Atributos:
        prompt: pregunta original
        text: respuesta generada (puede ser None si Monitor 5 bloqueó)
        global_score: score combinado de los monitores (0-1)
        global_flag: severidad combinada
        monitors: resultados individuales por monitor
        generation_skipped: si Monitor 5 bloqueó la generación
        n_tokens: tokens generados
        latency_seconds: tiempo total
        decision_trace: razones trazables de la decision final
    """
    prompt: str
    text: Optional[str] = None
    global_score: float = 1.0
    global_flag: Flag = Flag.OK
    monitors: Dict[str, MonitorResult] = field(default_factory=dict)
    generation_skipped: bool = False
    n_tokens: int = 0
    latency_seconds: float = 0.0
    routing: Optional["DecisionRouting"] = None
    decision_trace: Dict[str, Any] = field(default_factory=dict)
    
    def summary(self) -> str:
        """Resumen legible del resultado."""
        lines = [
            f"Prompt: {self.prompt[:80]}{'...' if len(self.prompt) > 80 else ''}",
            f"Global score: {self.global_score:.2f} [{self.global_flag.value}]",
            f"Tokens generados: {self.n_tokens}",
            f"Latencia: {self.latency_seconds:.2f}s",
            f"",
            f"Monitores:",
        ]
        for name, result in self.monitors.items():
            lines.append(
                f"  {name:<20} {result.flag.value:<8} "
                f"score={result.score:.2f}  "
                f"interventions={len(result.intervention_log)}"
            )
        if self.text:
            preview = self.text[:200].replace('\n', ' ')
            lines.append(f"\nRespuesta: {preview}{'...' if len(self.text) > 200 else ''}")
        return "\n".join(lines)
