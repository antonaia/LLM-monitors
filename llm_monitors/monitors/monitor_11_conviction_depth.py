"""
Monitor 11 — Conviction Depth (Logit Lens)

LA ESTRELLA DE LOS MONITORES INTERNOS.

Aplica la técnica de "Logit Lens" (Nostalgebraist 2020): en cada capa del
modelo, en vez de seguir procesando, aplica directamente la cabeza de output
y mira qué predicción haría si parara ahí.

Esto produce una traza por cada token generado:
    Capa 0:  predicción genérica
    Capa 5:  predicción se acerca al tema correcto
    Capa 12: token final aparece en top-10
    Capa 18: token final es top-1 (LOCKED IN)
    Capa 26: confianza máxima (output final)

Para cada token, medimos:
    conviction_depth = la capa donde el token final entró al top-K por primera vez

Hipótesis (a validar empíricamente):
- Hechos memorizados → conviction_depth bajo (entra al top-K temprano)
- Confabulaciones → conviction_depth alto (solo aparece en últimas capas)

Costo: cero adicional si el modelo expone hidden_states. Ya están ahí.

NECESITA: hidden_states del forward pass.
"""

import numpy as np
import torch
from typing import Any, Dict, List, Optional

from .base import BaseMonitor
from ..core.types import MonitorPhase, MonitorResult, Flag


class ConvictionDepthMonitor(BaseMonitor):
    name = "conviction_depth"
    phase = MonitorPhase.DURING_GENERATION
    requires_hidden_states = True
    LATENCY_CLASS = "low"

    DEFAULT_CONFIG = {
        "top_k": 5,                 # token está "locked-in" si está en top-K
        "ok_depth_ratio": 0.4,      # convicción dentro del primer 40% de capas → OK
        "danger_depth_ratio": 0.85, # convicción solo en último 15% → DANGER
    }

    def __init__(self, config=None):
        super().__init__(config)
        self.per_token_depth: List[int] = []
        self.per_token_depth_ratio: List[float] = []
        self.per_token_trajectory: List[List[int]] = []  # top-1 por capa para cada token
        self.per_token_ids: List[int] = []               # token_id generado
        self.n_layers: int = 0
        self.lm_head = None
        self.final_norm = None
        self._tokenizer = None

    def initialize(self, context):
        self.per_token_depth = []
        self.per_token_depth_ratio = []
        self.per_token_trajectory = []
        self.per_token_ids = []
        self._tokenizer = context.get("tokenizer")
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
            print(
                f"[conviction_depth] init: lm_head={self.lm_head is not None}, "
                f"final_norm={self.final_norm is not None}, n_layers={self.n_layers}, "
                f"lm_head_dtype={self._lm_head_dtype}"
            )

    def update(self, context):
        hidden_states = context.get("hidden_states")
        token_id = context.get("token_id")

        if hidden_states is None or token_id is None or self.lm_head is None:
            return
        if not isinstance(hidden_states, (tuple, list)) or len(hidden_states) == 0:
            return

        n_layers = len(hidden_states)
        trajectory_top1: List[int] = []
        depth_found = n_layers - 1
        top_k = self.config["top_k"]
        _logged_error = False

        for layer_idx in range(n_layers):
            h = hidden_states[layer_idx][0, -1, :]

            if self.final_norm is not None and layer_idx < n_layers - 1:
                try:
                    # RMSNorm expects (..., hidden_dim) — unsqueeze to (1, hidden_dim)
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
            except Exception as e:
                if not _logged_error:
                    print(f"[conviction_depth] WARNING capa {layer_idx}: {type(e).__name__}: {e}")
                    _logged_error = True
                continue

            top_indices = logits.topk(top_k).indices.tolist()
            top1 = top_indices[0]
            trajectory_top1.append(top1)

            if token_id in top_indices and depth_found == n_layers - 1:
                depth_found = layer_idx

        self.per_token_depth.append(depth_found)
        self.per_token_depth_ratio.append(depth_found / max(1, n_layers - 1))
        self.per_token_trajectory.append(trajectory_top1)
        self.per_token_ids.append(token_id)

    def finalize(self, context):
        if not self.per_token_depth:
            return MonitorResult(
                monitor_name=self.name,
                flag=Flag.SKIPPED,
                metrics={"reason": "no_hidden_states_processed"},
            )

        ratios = np.array(self.per_token_depth_ratio)
        avg_ratio = float(ratios.mean())
        max_ratio = float(ratios.max())

        score = 1.0 - avg_ratio
        pct_late = float(np.mean(ratios > self.config["danger_depth_ratio"]))

        if avg_ratio < self.config["ok_depth_ratio"]:
            flag = Flag.OK
        elif pct_late > 0.30 or avg_ratio > self.config["danger_depth_ratio"]:
            flag = Flag.DANGER
        else:
            flag = Flag.WARNING

        # --- Extensiones FASE A ---

        # A: Trayectoria completa — cambios por token a través de capas
        changes_per_token: List[int] = []
        for trajectory in self.per_token_trajectory:
            changes = sum(
                1 for i in range(1, len(trajectory))
                if trajectory[i] != trajectory[i - 1]
            )
            changes_per_token.append(changes)

        conv_changes_avg = float(np.mean(changes_per_token)) if changes_per_token else 0.0
        conv_changes_max = int(max(changes_per_token)) if changes_per_token else 0
        conv_changes_max_pos = int(np.argmax(changes_per_token)) if changes_per_token else -1

        # Trayectoria decodificada (top-1 por capa → texto)
        if self._tokenizer is not None:
            trajectory_words: List[List[str]] = []
            for traj in self.per_token_trajectory:
                try:
                    words = [self._tokenizer.decode([tid]) for tid in traj]
                except Exception:
                    words = [str(tid) for tid in traj]
                trajectory_words.append(words)
        else:
            trajectory_words = [[str(tid) for tid in traj]
                                 for traj in self.per_token_trajectory]

        # B: Reversiones tardías — mid-layers (40-70%) vs capa final
        late_reversal_tokens: List[int] = []
        late_reversal_examples: List[Dict] = []

        for i, trajectory in enumerate(self.per_token_trajectory):
            n = len(trajectory)
            if n < 3:
                continue
            mid_start = int(n * 0.40)
            mid_end = int(n * 0.70)
            mid_layers = trajectory[mid_start:max(mid_start + 1, mid_end)]
            if not mid_layers:
                continue
            final_winner = trajectory[-1]
            # Token más frecuente en mid-layers
            mid_winner = max(set(mid_layers), key=mid_layers.count)
            if mid_winner != final_winner:
                late_reversal_tokens.append(i)
                if len(late_reversal_examples) < 3:
                    final_word = (
                        self._tokenizer.decode([final_winner])
                        if self._tokenizer else str(final_winner)
                    )
                    mid_word = (
                        self._tokenizer.decode([mid_winner])
                        if self._tokenizer else str(mid_winner)
                    )
                    late_reversal_examples.append({
                        "position": i,
                        "mid_layer_winner": mid_word,
                        "final_winner": final_word,
                    })

        late_reversal_count = len(late_reversal_tokens)

        # C: Clasificación por origen (memoria vs cómputo)
        origin_counts = {"memoria": 0, "computo_medio": 0, "computo_tardio": 0}
        origins_seq: List[str] = []

        for ratio in self.per_token_depth_ratio:
            if ratio < 0.30:
                cat = "memoria"
            elif ratio < 0.70:
                cat = "computo_medio"
            else:
                cat = "computo_tardio"
            origin_counts[cat] += 1
            origins_seq.append(cat)

        n_distinct_origins = sum(1 for v in origin_counts.values() if v > 0)
        mixed_origin = n_distinct_origins >= 2

        origin_transitions = sum(
            1 for i in range(1, len(origins_seq))
            if origins_seq[i] != origins_seq[i - 1]
        )

        return MonitorResult(
            monitor_name=self.name,
            score=score,
            flag=flag,
            metrics={
                # Métricas originales (backward compat)
                "avg_conviction_depth_ratio": avg_ratio,
                "max_conviction_depth_ratio": max_ratio,
                "pct_tokens_late_conviction": pct_late,
                "n_tokens": len(self.per_token_depth),
                "n_layers": self.n_layers,

                # A: Trayectoria
                "conviccion_trajectory_per_token": trajectory_words,
                "conviccion_trajectory_per_token__purpose": (
                    "lista de listas: trajectory[i] = palabras que el modelo prefería "
                    "en cada capa para el token i; muestra cómo evoluciona la predicción "
                    "de capa en capa — útil para calibrar en qué capa aparece la decisión final"
                ),
                "conviccion_changes_per_token": changes_per_token,
                "conviccion_changes_per_token__purpose": (
                    "cuántas veces cambió la top-1 predicción a través de las capas "
                    "para cada token; más cambios = más 'debate interno' antes de decidir"
                ),
                "conviccion_changes_avg": conv_changes_avg,
                "conviccion_changes_avg__purpose": (
                    "promedio de cambios de top-1 por token; "
                    "calibrar umbral de 'respuesta conflictiva' en el dominio"
                ),
                "conviccion_changes_max": conv_changes_max,
                "conviccion_changes_max__purpose": (
                    "máximo de cambios en un solo token; "
                    "el token más 'difícil' de la respuesta"
                ),
                "conviccion_changes_max_position": conv_changes_max_pos,
                "conviccion_changes_max_position__purpose": (
                    "posición del token con más cambios de decisión entre capas; "
                    "para identificar el punto más conflictivo de la respuesta"
                ),

                # B: Reversiones tardías
                "late_reversal_tokens": late_reversal_tokens,
                "late_reversal_tokens__purpose": (
                    "posiciones de tokens donde la predicción en mid-layers difería "
                    "de la predicción final; posible señal de sobre-escritura tardía"
                ),
                "late_reversal_count": late_reversal_count,
                "late_reversal_count__purpose": (
                    "cuántos tokens tuvieron reversión tardía; "
                    "calibrar si el modelo frecuentemente cambia de decisión en las últimas capas"
                ),
                "late_reversal_examples": late_reversal_examples,
                "late_reversal_examples__purpose": (
                    "hasta 3 ejemplos de reversión: "
                    "{position, mid_layer_winner, final_winner}; "
                    "para inspección cualitativa de qué cambió y por qué"
                ),

                # C: Origen memoria vs cómputo
                "token_origin_distribution": origin_counts,
                "token_origin_distribution__purpose": (
                    "cuántos tokens se decidieron en capas tempranas (memoria), "
                    "medias (cómputo_medio) o tardías (cómputo_tardio); "
                    "calibrar hipótesis memorización vs reconstrucción"
                ),
                "mixed_origin_response": mixed_origin,
                "mixed_origin_response__purpose": (
                    "true si la respuesta mezcla tokens de al menos 2 categorías; "
                    "útil para detectar respuestas donde parte es memorizada y parte reconstruida"
                ),
                "origin_transitions": origin_transitions,
                "origin_transitions__purpose": (
                    "cuántas veces cambió la categoría de origen entre tokens consecutivos; "
                    "muchos cambios = respuesta heterogénea; pocos = respuesta coherente en origen"
                ),
            },
            details={
                "per_token_depth": list(self.per_token_depth),
                "per_token_depth_ratio": list(self.per_token_depth_ratio),
                "per_token_trajectory_top1": [list(t) for t in self.per_token_trajectory],
            },
        )
