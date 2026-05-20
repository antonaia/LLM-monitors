"""
Monitor 1 — Attention Monitor

Detecta drift de atención: cuánto está mirando el modelo a los tokens
de la instrucción del usuario a medida que genera.

Si la atención sobre la instrucción cae mucho, el modelo está "olvidando"
el pedido original y va a desviarse.

Funciona midiendo, en cada paso de generación, qué fracción de la masa
de atención del último token (el que va a generar el próximo) apunta a
los tokens de la instrucción. Se promedia sobre cabezas y se guarda
por capa.

REQUIERE acceso a las matrices de atención (attn_implementation="eager").
"""

import numpy as np
from typing import Any, Dict, List

from .base import BaseMonitor
from ..core.types import MonitorPhase, MonitorResult, Flag


class AttentionMonitor(BaseMonitor):
    name = "attention"
    phase = MonitorPhase.DURING_GENERATION
    requires_attentions = True
    LATENCY_CLASS = "low"

    DEFAULT_CONFIG = {
        "ok_threshold": 0.50,
        "danger_threshold": 0.30,
        # Umbral de varianza para clasificar capas como ancla vs leaker
        "anchor_variance_threshold": 0.01,
        # Caída sostenida mínima para considerar una capa como leaker
        "anchor_drop_threshold": 0.20,
    }

    def __init__(self, config=None):
        super().__init__(config)
        self.attention_avg_history: List[float] = []
        self.attention_per_layer_history: List[List[float]] = []
        self.attention_per_prompt_token_history: List[List[float]] = []
        self._tokenizer = None
        self._prompt = None

    def initialize(self, context):
        self.attention_avg_history = []
        self.attention_per_layer_history = []
        self.attention_per_prompt_token_history = []
        self._tokenizer = context.get("tokenizer")
        self._prompt = context.get("prompt")

    def update(self, context):
        attentions = context.get("attentions")
        if attentions is None:
            return

        instr_len = context["instr_len"]

        per_layer = []
        all_heads_per_layer: List[List[float]] = []

        for attn in attentions:
            # attn shape: (batch=1, heads, seq, seq)
            last_token_attn = attn[0, :, -1, :].float().mean(dim=0)  # (seq,)
            mass = last_token_attn[:instr_len].sum().item()
            per_layer.append(mass)
            all_heads_per_layer.append(last_token_attn[:instr_len].cpu().tolist())

        self.attention_per_layer_history.append(per_layer)
        self.attention_avg_history.append(float(np.mean(per_layer)))

        # Per-prompt-token attention averaged over all layers (for part C)
        if all_heads_per_layer:
            avg_over_layers = np.mean(all_heads_per_layer, axis=0).tolist()
        else:
            avg_over_layers = [0.0] * instr_len
        self.attention_per_prompt_token_history.append(avg_over_layers)

    def finalize(self, context):
        if not self.attention_avg_history:
            return MonitorResult(
                monitor_name=self.name,
                flag=Flag.SKIPPED,
                metrics={"reason": "no_attention_data"},
            )

        history = np.array(self.attention_avg_history)
        avg = float(history.mean())
        min_val = float(history.min())
        final = float(history[-1])
        decay = float(history[0] - history[-1]) if len(history) > 1 else 0.0

        score = min(1.0, max(0.0, avg))

        if min_val < self.config["danger_threshold"]:
            flag = Flag.DANGER
        elif avg < self.config["ok_threshold"]:
            flag = Flag.WARNING
        else:
            flag = Flag.OK

        # --- Extensiones FASE A ---

        # A: Anchor vs Leaker layers
        anchor_layers: List[int] = []
        leaker_layers: List[int] = []
        if self.attention_per_layer_history:
            per_layer_arr = np.array(self.attention_per_layer_history)  # (n_steps, n_layers)
            n_layers = per_layer_arr.shape[1]
            v_thresh = self.config["anchor_variance_threshold"]
            d_thresh = self.config["anchor_drop_threshold"]
            for layer_idx in range(n_layers):
                series = per_layer_arr[:, layer_idx]
                variance = float(np.var(series))
                sustained_drop = (
                    len(series) > 1 and
                    float(series[0] - series[-1]) > d_thresh
                )
                if variance < v_thresh and not sustained_drop:
                    anchor_layers.append(layer_idx)
                else:
                    leaker_layers.append(layer_idx)

        anchor_count = len(anchor_layers)
        leaker_count = len(leaker_layers)
        anchor_leaker_ratio = anchor_count / max(1, leaker_count)

        # B: Decay slope (regresión lineal sobre el historial promedio)
        if len(history) > 1:
            x = np.arange(len(history), dtype=float)
            decay_slope = float(np.polyfit(x, history, 1)[0])
        else:
            decay_slope = 0.0

        # Caída abrupta: >30% de drop relativo entre dos tokens consecutivos
        is_abrupt = False
        abrupt_position = -1
        for i in range(1, len(history)):
            if history[i - 1] > 0:
                relative_drop = (history[i - 1] - history[i]) / history[i - 1]
                if relative_drop > 0.30:
                    is_abrupt = True
                    abrupt_position = i
                    break

        # C: Lost prompt tokens (últimos 10 vs primeros 10 pasos de generación)
        lost_prompt_tokens: List[str] = []
        lost_prompt_indices: List[int] = []
        if self.attention_per_prompt_token_history:
            n_steps = len(self.attention_per_prompt_token_history)
            window = min(10, n_steps)
            early = np.mean(self.attention_per_prompt_token_history[:window], axis=0)
            late = np.mean(self.attention_per_prompt_token_history[-window:], axis=0)
            attention_drop = early - late
            # Top-5 índices con mayor caída
            top_drop_idx = np.argsort(attention_drop)[::-1][:5]
            # Solo incluir los que realmente cayeron
            lost_prompt_indices = [
                int(i) for i in top_drop_idx
                if attention_drop[i] > 0
            ][:5]
            # Decodificar tokens del prompt si hay tokenizer
            if self._tokenizer is not None and self._prompt is not None:
                try:
                    msgs = [{"role": "user", "content": self._prompt}]
                    token_ids = self._tokenizer.apply_chat_template(
                        msgs, return_tensors=None, add_generation_prompt=True
                    )
                    lost_prompt_tokens = [
                        self._tokenizer.decode([token_ids[i]])
                        for i in lost_prompt_indices
                        if i < len(token_ids)
                    ]
                except Exception:
                    lost_prompt_tokens = [f"<idx:{i}>" for i in lost_prompt_indices]
            else:
                lost_prompt_tokens = [f"<idx:{i}>" for i in lost_prompt_indices]

        return MonitorResult(
            monitor_name=self.name,
            score=score,
            flag=flag,
            metrics={
                # Métricas originales (backward compat)
                "attention_avg": avg,
                "attention_min": min_val,
                "attention_final": final,
                "attention_decay": decay,
                "n_tokens": len(history),

                # A: Anchor vs Leaker
                "attention_layers_anchor": anchor_layers,
                "attention_layers_anchor__purpose": (
                    "calibrar qué capas mantienen atención estable al prompt — "
                    "capas ancla = el modelo no olvidó el pedido en esa capa"
                ),
                "attention_layers_leaker": leaker_layers,
                "attention_layers_leaker__purpose": (
                    "calibrar qué capas pierden atención al prompt — "
                    "capas leaker = candidatas a diagnóstico de drift"
                ),
                "attention_anchor_vs_leaker_ratio": anchor_leaker_ratio,
                "attention_anchor_vs_leaker_ratio__purpose": (
                    "ratio ancla/leaker > 1 = mayoría de capas estables; "
                    "< 1 = mayoría pierde el prompt; calibrar umbral de alerta"
                ),

                # B: Velocity of decay
                "attention_decay_slope": decay_slope,
                "attention_decay_slope__purpose": (
                    "pendiente de la regresión lineal sobre la atención promedio; "
                    "negativa = decae, positiva = aumenta; calibrar alarma de drift"
                ),
                "attention_decay_is_abrupt": is_abrupt,
                "attention_decay_is_abrupt__purpose": (
                    "true si hubo un salto de >30% en atención entre dos tokens "
                    "consecutivos; útil para detectar eventos de distracción brusca"
                ),
                "attention_decay_abrupt_position": abrupt_position,
                "attention_decay_abrupt_position__purpose": (
                    "posición del token donde ocurrió la caída abrupta; "
                    "-1 si no hubo caída abrupta; para analizar qué parte del texto la dispara"
                ),

                # C: Lost prompt tokens
                "attention_lost_prompt_tokens": lost_prompt_tokens,
                "attention_lost_prompt_tokens__purpose": (
                    "tokens del prompt cuya atención cayó más entre inicio y fin de generación; "
                    "para identificar QUÉ parte del pedido ignoró el modelo"
                ),
                "attention_lost_prompt_indices": lost_prompt_indices,
                "attention_lost_prompt_indices__purpose": (
                    "índices de los tokens anteriores en el input tokenizado; "
                    "útil para correlacionar con posición en el chat template"
                ),
            },
            details={
                "attention_history_avg": list(self.attention_avg_history),
                "attention_history_per_layer": [list(p) for p in self.attention_per_layer_history],
            },
        )
