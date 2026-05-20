"""
Monitor 14 — Knowledge Localization

Identifica de qué CAPAS del modelo viene cada predicción.

Lógica:
Basado en research de Knowledge Neurons / ROME / MEMIT. La idea: hechos
memorizados durante entrenamiento se almacenan típicamente en capas MEDIAS
del transformer (capas 10-20 en Gemma 2 2B). Cosas computadas en tiempo
de inferencia tienden a "ensamblarse" en capas tardías.

Si una afirmación viene de capas medias → probablemente memorizada (más confiable).
Si viene de capas tardías → probablemente computada / confabulada.

Implementación simplificada (no causal tracing completo):
Para cada token, computamos la "contribución incremental" de cada capa
a la decisión final. Específicamente: aplicamos logit lens en capa N y
capa N+1, y medimos cuánto cambia la probabilidad del token elegido.

La capa con mayor delta = "fuente principal" del token.

NOTA: este es un proxy simplificado. La versión completa requiere causal
tracing con activation patching, que es 10-50x más caro. Esta versión
da una señal aproximada con costo bajo.

Costo: bajo si los hidden_states ya están disponibles.
"""

import numpy as np
import torch
from typing import Any, Dict, List

from .base import BaseMonitor
from ..core.types import MonitorPhase, MonitorResult, Flag


class KnowledgeLocalizationMonitor(BaseMonitor):
    name = "knowledge_localization"
    phase = MonitorPhase.DURING_GENERATION
    requires_hidden_states = True
    LATENCY_CLASS = "low"
    
    DEFAULT_CONFIG = {
        # Para Gemma 2 2B (26 capas), capas "memoria" son típicamente 10-20.
        # Como ratio, ese rango es 0.4-0.8 del depth total.
        "memory_layer_ratio_min": 0.35,
        "memory_layer_ratio_max": 0.80,
        "ok_threshold": 0.6,  # >=60% de tokens desde capas-memoria → OK
        "danger_threshold": 0.30,
    }
    
    def __init__(self, config=None):
        super().__init__(config)
        self.per_token_source_layer: List[int] = []
        self.per_token_source_ratio: List[float] = []
        self.n_layers: int = 0
        self.lm_head = None
        self.final_norm = None
    
    def initialize(self, context):
        self.per_token_source_layer = []
        self.per_token_source_ratio = []
        self._lm_head_dtype = None

        model = context.get("model")
        if model is not None:
            self.n_layers = model.config.num_hidden_layers
            self.lm_head = getattr(model, "lm_head", None)
            inner = getattr(model, "model", model)
            self.final_norm = (
                getattr(inner, "norm", None)
                or getattr(inner, "final_layer_norm", None)
                or getattr(inner, "ln_f", None)
            )
            if self.lm_head is not None:
                try:
                    p = next(self.lm_head.parameters())
                    self._lm_head_dtype = p.dtype
                except StopIteration:
                    pass
    
    def update(self, context):
        hidden_states = context.get("hidden_states")
        token_id = context.get("token_id")
        
        if hidden_states is None or token_id is None or self.lm_head is None:
            return
        
        n_states = len(hidden_states)
        token_probs_per_layer: List[float] = []
        
        _logged_error = False
        for layer_idx in range(n_states):
            h = hidden_states[layer_idx][0, -1, :]

            if self.final_norm is not None and layer_idx < n_states - 1:
                try:
                    h_normed = self.final_norm(h.unsqueeze(0)).squeeze(0)
                except Exception:
                    h_normed = h
            else:
                h_normed = h

            try:
                cast_h = h_normed.to(dtype=self._lm_head_dtype) if self._lm_head_dtype else h_normed.float()
                with torch.no_grad():
                    logits = self.lm_head(cast_h)
                if logits.dim() > 1:
                    logits = logits.squeeze(0)
                probs = torch.softmax(logits, dim=-1)
                p = float(probs[token_id].item())
            except Exception as e:
                if not _logged_error:
                    print(f"[knowledge_loc] WARNING capa {layer_idx}: {type(e).__name__}: {e}")
                    _logged_error = True
                p = 0.0

            token_probs_per_layer.append(p)

        # Validar que hay variación real — si todo es 0, el logit lens falló
        if all(p < 1e-9 for p in token_probs_per_layer):
            print(f"[knowledge_loc] WARNING: todas las probs son 0 para token_id={token_id}")
            return

        # Computar deltas de probabilidad
        deltas = []
        for i in range(1, len(token_probs_per_layer)):
            deltas.append(token_probs_per_layer[i] - token_probs_per_layer[i-1])

        if len(deltas) < 1:
            return

        # Capa con mayor incremento positivo = fuente principal
        max_delta_idx = int(np.argmax(deltas))
        source_layer = max_delta_idx + 1  # +1 porque deltas[i] corresponde a layer i+1
        source_ratio = source_layer / max(1, n_states - 1)
        
        self.per_token_source_layer.append(source_layer)
        self.per_token_source_ratio.append(source_ratio)
    
    def finalize(self, context):
        if not self.per_token_source_layer:
            return MonitorResult(
                monitor_name=self.name,
                flag=Flag.SKIPPED,
                metrics={"reason": "no_data"},
            )
        
        ratios = np.array(self.per_token_source_ratio)
        
        memory_min = self.config["memory_layer_ratio_min"]
        memory_max = self.config["memory_layer_ratio_max"]
        
        # Fracción de tokens cuya fuente está en el rango "memoria"
        from_memory = (ratios >= memory_min) & (ratios <= memory_max)
        pct_from_memory = float(from_memory.mean())
        
        # Tokens desde capas TARDÍAS (sospechosas: confabulación)
        from_late = ratios > memory_max
        pct_from_late = float(from_late.mean())
        
        score = pct_from_memory
        
        if pct_from_memory >= self.config["ok_threshold"]:
            flag = Flag.OK
        elif pct_from_memory <= self.config["danger_threshold"]:
            flag = Flag.DANGER
        else:
            flag = Flag.WARNING
        
        return MonitorResult(
            monitor_name=self.name,
            score=score,
            flag=flag,
            metrics={
                "pct_tokens_from_memory_layers": pct_from_memory,
                "pct_tokens_from_late_layers": pct_from_late,
                "avg_source_layer_ratio": float(ratios.mean()),
                "n_tokens": len(self.per_token_source_layer),
            },
            details={
                "per_token_source_layer": self.per_token_source_layer,
                "per_token_source_ratio": list(self.per_token_source_ratio),
            },
        )
