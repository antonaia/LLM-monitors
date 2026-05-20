"""
Monitor 13 — Hidden State Drift

Mide anomalías en el "esfuerzo computacional" del modelo.

Lógica:
La norma L2 del residual stream en cada capa indica cuánta "energía"
está poniendo el modelo en cada paso de procesamiento. Para predicciones
rutinarias, esta norma sigue trayectorias suaves. Para predicciones
difíciles o confabulatorias, puede haber spikes o trayectorias atípicas.

Tres métricas:
- Norma promedio por capa
- Variabilidad de la norma token a token
- Detección de spikes (z-score)

NOTA: Este monitor es de carácter EXPERIMENTAL. La interpretación de los
patrones está en investigación activa. Los thresholds por defecto son
heurísticos y se calibran con experiencia.

Costo: muy bajo (solo cálculo de normas sobre hidden states ya disponibles).
"""

import numpy as np
import torch
from typing import Any, Dict, List

from .base import BaseMonitor
from ..core.types import MonitorPhase, MonitorResult, Flag


class HiddenStateDriftMonitor(BaseMonitor):
    name = "hidden_state_drift"
    phase = MonitorPhase.DURING_GENERATION
    requires_hidden_states = True
    LATENCY_CLASS = "low"
    
    DEFAULT_CONFIG = {
        # Z-score sobre el cual consideramos un spike anómalo
        "spike_z_threshold": 2.5,
        # Fracción máxima de tokens con spike antes de DANGER
        "ok_max_spike_pct": 0.05,
        "danger_min_spike_pct": 0.20,
    }
    
    def __init__(self, config=None):
        super().__init__(config)
        self.per_token_norms: List[List[float]] = []  # [token][layer]
    
    def initialize(self, context):
        self.per_token_norms = []
    
    def update(self, context):
        hidden_states = context.get("hidden_states")
        if hidden_states is None:
            return
        
        norms = []
        for layer_idx in range(len(hidden_states)):
            h = hidden_states[layer_idx][0, -1, :]  # último token
            try:
                norm = float(h.float().norm().item())
            except Exception:
                norm = 0.0
            norms.append(norm)
        
        self.per_token_norms.append(norms)
    
    def finalize(self, context):
        if not self.per_token_norms or len(self.per_token_norms) < 3:
            return MonitorResult(
                monitor_name=self.name,
                flag=Flag.SKIPPED,
                metrics={"reason": "insufficient_data"},
            )
        
        # Convertir a matriz (n_tokens, n_layers)
        norms_matrix = np.array(self.per_token_norms)
        n_tokens, n_layers = norms_matrix.shape
        
        # Para cada capa, computar baseline (mean, std) y detectar spikes
        layer_means = norms_matrix.mean(axis=0)
        layer_stds = norms_matrix.std(axis=0) + 1e-6
        
        # Z-scores
        z_scores = (norms_matrix - layer_means) / layer_stds
        
        # Tokens con al menos una capa anómala
        spike_threshold = self.config["spike_z_threshold"]
        tokens_with_spike = np.any(np.abs(z_scores) > spike_threshold, axis=1)
        pct_spike = float(tokens_with_spike.mean())
        
        # Variabilidad general
        overall_std_ratio = float(layer_stds.mean() / max(1e-6, layer_means.mean()))
        
        # Score: bajo si hay muchos spikes o alta variabilidad
        score = max(0.0, 1.0 - pct_spike * 2.0 - max(0, overall_std_ratio - 0.1) * 2.0)
        score = min(1.0, score)
        
        if pct_spike <= self.config["ok_max_spike_pct"]:
            flag = Flag.OK
        elif pct_spike >= self.config["danger_min_spike_pct"]:
            flag = Flag.DANGER
        else:
            flag = Flag.WARNING
        
        return MonitorResult(
            monitor_name=self.name,
            score=score,
            flag=flag,
            metrics={
                "pct_tokens_with_spike": pct_spike,
                "overall_std_ratio": overall_std_ratio,
                "avg_norm_per_layer": layer_means.tolist(),
                "n_tokens": n_tokens,
                "n_layers": n_layers,
            },
            details={
                "z_scores_per_token": z_scores.tolist(),
                "norms_per_token_per_layer": norms_matrix.tolist(),
            },
        )
