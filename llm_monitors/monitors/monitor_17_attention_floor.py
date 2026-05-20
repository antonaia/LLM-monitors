"""
Monitor 17 - Attention Floor.

Checks whether prompt attention in configured anchor layers stays above an
empirical per-layer floor at every generation step. This is different from
Monitor 1, which measures average attention across layers/tokens.
"""

from typing import Any, Dict, List

from .base import BaseMonitor
from ..core.types import MonitorPhase, MonitorResult, Flag


class AttentionFloorMonitor(BaseMonitor):
    name = "attention_floor"
    phase = MonitorPhase.DURING_GENERATION
    requires_attentions = True
    LATENCY_CLASS = "low"

    DEFAULT_CONFIG = {
        # Gemma 2 2B default candidates. Calibrate for every model family/size.
        "anchor_layers": [16, 22, 24, 25],
        "floors_per_layer": {},
        "default_floor": 0.70,
        # Rate-based thresholds (violations / n_tokens / n_anchor_layers).
        # Old absolute "violations_warning/danger" removed — they correlated with n_tokens.
        "violation_rate_warning": 0.10,
        "violation_rate_danger": 0.25,
        "record_full_trace": False,
    }

    def __init__(self, config=None):
        super().__init__(config)
        self.anchor_layers: List[int] = []
        self.violations_per_layer: Dict[int, int] = {}
        self.violation_events: List[Dict[str, Any]] = []
        self.attention_trace: List[Dict[str, Any]] = []
        self.n_tokens_seen = 0

    def initialize(self, context: Dict[str, Any]) -> None:
        model = context.get("model")
        n_layers = getattr(getattr(model, "config", None), "num_hidden_layers", None)

        if n_layers is None:
            self.mark_unavailable(
                "No se pudo leer model.config.num_hidden_layers para validar capas-anchor."
            )
            return

        configured_layers = self.config.get("anchor_layers", [])
        self.anchor_layers = [
            int(layer_idx)
            for layer_idx in configured_layers
            if 0 <= int(layer_idx) < n_layers
        ]

        if not self.anchor_layers:
            self.mark_unavailable(
                f"Ninguna capa-anchor configurada existe en el modelo "
                f"(modelo tiene {n_layers} capas)."
            )
            return

        self.violations_per_layer = {
            layer_idx: 0 for layer_idx in self.anchor_layers
        }
        self.violation_events = []
        self.attention_trace = [] if self.config["record_full_trace"] else []
        self.n_tokens_seen = 0

    def _floor_for_layer(self, layer_idx: int) -> float:
        floors = self.config.get("floors_per_layer", {})
        return float(
            floors.get(
                layer_idx,
                floors.get(str(layer_idx), self.config["default_floor"]),
            )
        )

    def update(self, context: Dict[str, Any]) -> None:
        if not self.is_available:
            return

        attentions = context.get("attentions")
        if attentions is None:
            return

        instr_len = int(context["instr_len"])
        token_step = context.get("step", self.n_tokens_seen)
        token_text = context.get("token_text", "")
        trace_entry: Dict[str, Any] = {
            "token_step": token_step,
            "token_text": token_text,
            "layers": {},
        }

        for layer_idx in self.anchor_layers:
            if layer_idx >= len(attentions):
                continue

            # attn shape: (batch=1, heads, seq, seq). We inspect what the
            # current last token attends to, averaged across heads.
            att_layer = attentions[layer_idx].float().mean(dim=1).squeeze(0)
            last_token_attn = att_layer[-1, :]
            attention_to_prompt = last_token_attn[:instr_len].sum()
            attention_value = float(attention_to_prompt.item())

            if self.config["record_full_trace"]:
                trace_entry["layers"][layer_idx] = attention_value

            floor = self._floor_for_layer(layer_idx)
            if attention_value < floor:
                self.violations_per_layer[layer_idx] += 1
                self.violation_events.append({
                    "token_step": token_step,
                    "token_text": token_text,
                    "layer": layer_idx,
                    "attention_observed": attention_value,
                    "floor_required": floor,
                    "gap": float(floor - attention_value),
                })

        if self.config["record_full_trace"]:
            self.attention_trace.append(trace_entry)
        self.n_tokens_seen += 1

    def finalize(self, context: Dict[str, Any]) -> MonitorResult:
        if not self.is_available:
            return MonitorResult(
                monitor_name=self.name,
                flag=Flag.SKIPPED,
                metrics={"reason": self._unavailable_reason},
            )

        if not self.anchor_layers:
            return MonitorResult(
                monitor_name=self.name,
                flag=Flag.SKIPPED,
                metrics={"reason": "no_anchor_layers"},
            )

        if self.n_tokens_seen == 0:
            return MonitorResult(
                monitor_name=self.name,
                flag=Flag.SKIPPED,
                metrics={"reason": "no_attention_data"},
            )

        total_violations = sum(self.violations_per_layer.values())
        total_tokens = (
            len(self.attention_trace)
            if self.attention_trace
            else context.get("n_tokens", self.n_tokens_seen)
        )

        denominator = max(1, total_tokens * len(self.anchor_layers))
        violation_rate = float(total_violations / denominator)

        # Late violation rate: violations in the last third of tokens.
        late_start = total_tokens * 2 // 3
        late_events = [e for e in self.violation_events if e["token_step"] >= late_start]
        late_tokens = max(1, total_tokens - late_start)
        late_violation_rate = float(len(late_events) / (late_tokens * len(self.anchor_layers)))

        worst_layer = max(
            self.violations_per_layer,
            key=self.violations_per_layer.get,
        )

        if violation_rate < self.config["violation_rate_warning"]:
            flag = Flag.OK
        elif violation_rate < self.config["violation_rate_danger"]:
            flag = Flag.WARNING
        else:
            flag = Flag.DANGER

        score = max(0.0, min(1.0, 1.0 - violation_rate))
        floors_used = {
            layer_idx: self._floor_for_layer(layer_idx)
            for layer_idx in self.anchor_layers
        }

        details = {
            "violation_events": self.violation_events[:50],
        }
        if self.config["record_full_trace"]:
            details["attention_trace"] = self.attention_trace

        return MonitorResult(
            monitor_name=self.name,
            score=score,
            flag=flag,
            metrics={
                "total_violations": total_violations,
                "violation_rate": violation_rate,
                "late_violation_rate": late_violation_rate,
                "violations_per_layer": dict(self.violations_per_layer),
                "worst_anchor_layer": worst_layer,
                "n_anchor_layers_configured": len(self.anchor_layers),
                "floors_used": floors_used,
                "violation_rate__purpose": (
                    "Violaciones / (n_tokens × n_anchor_layers). Normalizado por "
                    "longitud para evitar correlación espuria con respuestas largas. "
                    "OK < 0.10, WARNING 0.10-0.25, DANGER > 0.25."
                ),
                "late_violation_rate__purpose": (
                    "Tasa de violaciones en el último tercio de la respuesta. "
                    "Señal de drift creciente: el modelo pierde el hilo del prompt "
                    "hacia el final de respuestas largas."
                ),
                "worst_anchor_layer__purpose": (
                    "Indice de la capa-anchor con mas violaciones. Util para "
                    "identificar que capa especifica esta fallando como ancla "
                    "del prompt."
                ),
            },
            details=details,
        )
