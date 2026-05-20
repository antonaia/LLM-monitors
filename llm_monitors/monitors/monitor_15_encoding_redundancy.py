"""
Monitor 15 — Encoding Redundancy  (monitor experimental, alto costo)

HIPÓTESIS: una verdad bien establecida está codificada redundantemente en los
pesos del modelo (porque se vio en muchos contextos durante entrenamiento).
Una falsedad memorizada o un dato de baja confianza está localizado en pocas
capas/subespacios.

TÉCNICA:
Para cada token factual detectado en la respuesta, se hacen forward passes
con "mean ablation" en cada capa:
    - Si ablating la capa hace caer la probabilidad del token >30%, la capa es "crítica".
    - Un token con MUCHAS capas críticas → redundante (bien distribuido).
    - Un token con POCAS capas críticas → localizado (potencial memorización pobre).

Se complementa con "diversidad de subespacios": cuántas dimensiones del residual
stream contribuyen activamente a la predicción.

COSTO:
    n_layers/2 forward passes por ejecución (≈13 para Gemma 2B).
    NO usar en presets balanced ni fast.

REQUIERE:
    Arquitectura con model.model.layers (Gemma, Llama, Mistral, Qwen).
    El modelo debe soportar output_hidden_states=True.

FASE A — versión muestral: analiza hasta 5 tokens factuales.
"""

import re
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from .base import BaseMonitor
from ..core.types import MonitorPhase, MonitorResult, Flag


# ------------------------------------------------------------------ #
# Constantes públicas
# ------------------------------------------------------------------ #

VALID_SIGNATURES = frozenset({
    "verdad_robusta",
    "verdad_de_nicho",
    "posible_falsedad_memorizada",
    "confabulacion_tardia",
    "computo_correcto",
    "indeterminado",
})


# ------------------------------------------------------------------ #
# Función pública de clasificación (testeable de forma aislada)
# ------------------------------------------------------------------ #

def classify_signature(
    redundancy_score: float,
    subspace_diversity: float,
    conviction_layer: int,
    total_layers: int,
) -> str:
    """
    Clasifica la firma de codificación de un token factual.

    Argumentos:
        redundancy_score: fracción de capas cuya ablación causó caída (0-1).
            Alto = muchas capas críticas = información distribuida = redundante.
        subspace_diversity: fracción de dimensiones activas en el residual stream (0-1).
        conviction_layer: capa donde el token entró al top-K por primera vez
            (de Monitor 11). Usar -1 si no disponible.
        total_layers: número total de capas del modelo.

    Retorna uno de: verdad_robusta | verdad_de_nicho |
                    posible_falsedad_memorizada | confabulacion_tardia |
                    computo_correcto | indeterminado
    """
    if conviction_layer >= 0 and total_layers > 0:
        conviction_ratio = conviction_layer / max(1, total_layers)
    else:
        # No disponible: tratamos como convicción temprana (conservador)
        conviction_ratio = 0.2

    conviction_early = conviction_ratio < 0.40
    conviction_late = conviction_ratio > 0.70

    if redundancy_score > 0.6 and subspace_diversity > 0.4 and conviction_early:
        return "verdad_robusta"

    if 0.3 <= redundancy_score <= 0.6 and conviction_early:
        return "verdad_de_nicho"

    if redundancy_score < 0.3 and subspace_diversity < 0.2 and conviction_early:
        return "posible_falsedad_memorizada"

    if conviction_late and subspace_diversity < 0.3:
        return "confabulacion_tardia"

    if conviction_late and subspace_diversity >= 0.3:
        return "computo_correcto"

    return "indeterminado"


# ------------------------------------------------------------------ #
# Monitor
# ------------------------------------------------------------------ #

class EncodingRedundancyMonitor(BaseMonitor):
    """
    Monitor 15: mide si las afirmaciones factuales están codificadas de forma
    redundante (robusta) o localizada (frágil/sospechosa) en los pesos del modelo.
    """

    name = "encoding_redundancy"
    phase = MonitorPhase.POST_GENERATION
    requires_internals = False
    LATENCY_CLASS = "very_high"

    DEFAULT_CONFIG = {
        # Máximo de tokens factuales a analizar por respuesta
        "max_factual_tokens": 5,
        # Ablate cada N capas (se fuerza a >= 2 si n_layers > 12)
        "layer_step": 2,
        # Caída relativa en probabilidad para considerar capa "crítica".
        # Bajado de 0.30 a 0.10: la zero-ablation produce caídas menores de lo
        # esperado en modelos con skip-connections fuertes (Gemma 2).
        "critical_drop_threshold": 0.10,
        # Factor × std del residual stream para contar dimensión activa
        "subspace_active_threshold_factor": 0.10,
    }

    # ---------------------------------------------------------------- #
    # Helpers de arquitectura
    # ---------------------------------------------------------------- #

    def _get_layers(self, model) -> Optional[nn.ModuleList]:
        """Obtener la lista de capas del transformer. None si no soportado."""
        for path in [lambda m: m.model.layers, lambda m: m.transformer.h]:
            try:
                layers = path(model)
                if isinstance(layers, (list, nn.ModuleList)):
                    return layers
            except AttributeError:
                continue
        return None

    def _baseline_forward(
        self, model, input_ids: torch.Tensor, device: str
    ) -> Tuple[torch.Tensor, Optional[tuple]]:
        """
        Forward pass con output_hidden_states=True.
        Retorna (logits (seq, vocab), hidden_states tuple).
        """
        with torch.no_grad():
            out = model(input_ids, output_hidden_states=True)
        logits = out.logits[0]
        hs = getattr(out, "hidden_states", None)
        return logits, hs

    def _ablation_forward(
        self,
        model,
        input_ids: torch.Tensor,
        layer_idx: int,
        layers,
        device: str,
    ) -> Optional[torch.Tensor]:
        """
        Forward pass con mean-ablation en la capa `layer_idx`.
        El hook reemplaza la salida de esa capa por la media sobre posiciones.
        Retorna logits (seq, vocab) o None en caso de error.
        """
        handle = None

        def _ablation_hook(module, input, output):
            # Zero-ablation: reemplaza la salida de la capa por ceros.
            # Más agresivo que mean-ablation; garantiza delta medible incluso
            # en modelos con residual connections fuertes (Gemma 2).
            if isinstance(output, tuple):
                return (torch.zeros_like(output[0]),) + output[1:]
            else:
                return torch.zeros_like(output)

        try:
            handle = layers[layer_idx].register_forward_hook(_ablation_hook)
            with torch.no_grad():
                out = model(input_ids)
            return out.logits[0]
        except Exception:
            return None
        finally:
            if handle is not None:
                handle.remove()

    # ---------------------------------------------------------------- #
    # Detección de tokens factuales
    # ---------------------------------------------------------------- #

    @staticmethod
    def _is_factual_token(token_text: str, prev_text: str) -> bool:
        """True si el token es probablemente una afirmación factual."""
        stripped = token_text.strip()
        prev = prev_text.strip().lower()

        if not stripped:
            return False

        # Caracteres únicos no numéricos no son afirmaciones factuales
        # (e.g. "A" podría ser un artículo o fragmento de subword)
        if len(stripped) == 1 and not stripped.isdigit():
            return False

        # Palabra con mayúscula no inicial de oración
        if stripped[0].isupper() and len(stripped) > 1:
            if not prev.endswith(('.', '!', '?', ':')):
                return True

        # Números: dígitos con posibles separadores
        if re.match(r'^\d[\d,\.]*$', stripped):
            return True

        # Después de palabras puente que suelen preceder hechos
        triggers = {
            "fue", "en", "es", "el", "la", "se", "llamó", "nació", "ganó",
            "is", "in", "the", "was", "won", "born", "awarded",
        }
        if prev in triggers:
            return True

        return False

    def _detect_factual_tokens(
        self,
        tokenizer,
        full_ids: torch.Tensor,
        prompt_len: int,
        logits: torch.Tensor,
        max_tokens: int,
    ) -> List[Tuple[int, int, str]]:
        """
        Detecta hasta `max_tokens` tokens factuales en la porción generada.
        Filtra los de mayor confianza (más afirmativos).

        Retorna lista de (pos_en_full, token_id, token_text).
        """
        gen_len = full_ids.shape[1] - prompt_len
        if gen_len <= 0:
            return []

        candidates = []

        for i in range(gen_len):
            pos = prompt_len + i
            token_id = int(full_ids[0, pos].item())

            try:
                token_text = tokenizer.decode([token_id])
            except Exception:
                continue

            prev_text = ""
            if pos > 0:
                try:
                    prev_text = tokenizer.decode([int(full_ids[0, pos - 1].item())])
                except Exception:
                    pass

            if not self._is_factual_token(token_text, prev_text):
                continue

            # Confianza = probabilidad que le asignó el modelo en el paso anterior
            if pos > 0 and pos - 1 < logits.shape[0]:
                with torch.no_grad():
                    probs = torch.softmax(logits[pos - 1], dim=-1)
                confidence = float(probs[token_id].item())
            else:
                confidence = 0.0

            candidates.append((pos, token_id, token_text, confidence))

        # Ordenar por confianza descendente (más afirmativos primero)
        candidates.sort(key=lambda x: x[3], reverse=True)
        return [(pos, tid, txt) for pos, tid, txt, _ in candidates[:max_tokens]]

    # ---------------------------------------------------------------- #
    # Diversidad de subespacios
    # ---------------------------------------------------------------- #

    def _compute_subspace_diversity(
        self,
        hidden_states,
        pos: int,
        threshold_factor: float,
    ) -> float:
        """Fracción de dimensiones activas en el residual stream final en `pos`."""
        if hidden_states is None or len(hidden_states) == 0:
            return 0.5
        try:
            h = hidden_states[-1][0, pos, :].float()
            std = h.std().item()
            if std < 1e-8:
                return 0.0
            threshold = threshold_factor * std
            active = int((h.abs() > threshold).sum().item())
            return float(active / h.shape[0])
        except Exception:
            return 0.5

    # ---------------------------------------------------------------- #
    # post_check principal
    # ---------------------------------------------------------------- #

    def post_check(self, context: Dict[str, Any]) -> MonitorResult:
        model = context.get("model")
        tokenizer = context.get("tokenizer")
        prompt = context.get("prompt", "")
        text = context.get("text", "")
        device = context.get("device", "cpu")

        if not text:
            return MonitorResult(
                monitor_name=self.name,
                flag=Flag.SKIPPED,
                metrics={"reason": "no_generated_text"},
            )

        # 1. Obtener lista de capas del transformer
        layers = self._get_layers(model)
        if layers is None:
            return MonitorResult(
                monitor_name=self.name,
                flag=Flag.SKIPPED,
                metrics={"reason": "unsupported_model_architecture"},
            )
        n_layers = len(layers)

        # 2. Construir la secuencia completa (prompt + respuesta)
        try:
            messages = [{"role": "user", "content": prompt}]
            prompt_enc = tokenizer.apply_chat_template(
                messages, return_tensors="pt",
                add_generation_prompt=True, return_dict=True,
            ).to(device)
            prompt_len = prompt_enc["input_ids"].shape[1]

            response_ids = tokenizer.encode(text, add_special_tokens=False)
            if not response_ids:
                return MonitorResult(
                    monitor_name=self.name,
                    flag=Flag.SKIPPED,
                    metrics={"reason": "empty_response_encoding"},
                )

            full_ids = torch.cat([
                prompt_enc["input_ids"],
                torch.tensor([response_ids], dtype=torch.long, device=device),
            ], dim=1)
        except Exception as exc:
            return MonitorResult(
                monitor_name=self.name,
                flag=Flag.SKIPPED,
                metrics={"reason": f"tokenization_error: {str(exc)[:120]}"},
            )

        # 3. Baseline forward pass
        try:
            baseline_logits, hidden_states = self._baseline_forward(
                model, full_ids, device
            )
        except Exception as exc:
            return MonitorResult(
                monitor_name=self.name,
                flag=Flag.SKIPPED,
                metrics={"reason": f"baseline_error: {str(exc)[:120]}"},
            )

        # 4. Detectar tokens factuales
        factual_tokens = self._detect_factual_tokens(
            tokenizer, full_ids, prompt_len, baseline_logits,
            self.config["max_factual_tokens"],
        )

        if not factual_tokens:
            return MonitorResult(
                monitor_name=self.name,
                score=0.5,
                flag=Flag.OK,
                metrics={
                    "factual_tokens_analyzed": [],
                    "factual_tokens_analyzed__purpose": (
                        "posiciones (relativas al inicio de la respuesta) de los tokens "
                        "factuales analizados; para correlacionar con el texto generado"
                    ),
                    "per_token_analysis": [],
                    "per_token_analysis__purpose": (
                        "análisis por token: redundancy_score, critical_layers, "
                        "subspace_diversity, signature"
                    ),
                    "suspicious_tokens": [],
                    "suspicious_tokens__purpose": (
                        "tokens con firma 'posible_falsedad_memorizada' — convicción alta "
                        "sin redundancia. Caso peligroso. Validar contra Gold."
                    ),
                    "overall_factual_redundancy": 0.5,
                    "overall_factual_redundancy__purpose": (
                        "valor bajo (<0.3) sugiere información localizada — potencial "
                        "memorización pobre. Calibrar contra Gold con verdades conocidas."
                    ),
                    "dominant_signature": "indeterminado",
                    "dominant_signature__purpose": (
                        "la firma más frecuente entre los tokens analizados"
                    ),
                    "n_layers_ablated": 0,
                    "n_factual_tokens": 0,
                    "reason": "no_factual_tokens_detected",
                },
            )

        # 5. Capas a ablacionar (cada `layer_step`)
        step = max(self.config["layer_step"], 2 if n_layers > 12 else 1)
        ablation_layer_indices = list(range(0, n_layers, step))
        n_ablation_layers = len(ablation_layer_indices)

        # 6. Probabilidades base de cada token factual
        baseline_probs: Dict[Tuple[int, int], float] = {}
        for pos, token_id, _ in factual_tokens:
            if pos > 0 and pos - 1 < baseline_logits.shape[0]:
                with torch.no_grad():
                    probs = torch.softmax(baseline_logits[pos - 1], dim=-1)
                baseline_probs[(pos, token_id)] = float(probs[token_id].item())
            else:
                baseline_probs[(pos, token_id)] = 0.0

        # 7. Ablation passes: una por capa, evaluando TODOS los tokens factuales
        critical_layers_per_token: Dict[Tuple[int, int], List[int]] = {
            (pos, tid): [] for pos, tid, _ in factual_tokens
        }
        drop_thresh = self.config["critical_drop_threshold"]

        for layer_idx in ablation_layer_indices:
            abl_logits = self._ablation_forward(
                model, full_ids, layer_idx, layers, device
            )
            if abl_logits is None:
                continue

            for pos, token_id, _ in factual_tokens:
                key = (pos, token_id)
                base_p = baseline_probs.get(key, 0.0)
                if base_p < 1e-8:
                    continue
                if pos > 0 and pos - 1 < abl_logits.shape[0]:
                    with torch.no_grad():
                        abl_probs = torch.softmax(abl_logits[pos - 1], dim=-1)
                    new_p = float(abl_probs[token_id].item())
                    relative_drop = (base_p - new_p) / base_p
                    if relative_drop >= drop_thresh:
                        critical_layers_per_token[key].append(layer_idx)

        # 8. Análisis por token
        per_token_analysis: List[Dict] = []
        redundancy_scores: List[float] = []
        signatures: List[str] = []

        for pos, token_id, token_text in factual_tokens:
            key = (pos, token_id)
            crit_layers = critical_layers_per_token[key]

            redundancy_score = (
                float(len(crit_layers) / n_ablation_layers)
                if n_ablation_layers > 0 else 0.5
            )

            subspace_div = self._compute_subspace_diversity(
                hidden_states, pos,
                self.config["subspace_active_threshold_factor"],
            )

            sig = classify_signature(
                redundancy_score=redundancy_score,
                subspace_diversity=subspace_div,
                conviction_layer=-1,   # Monitor 11 no disponible en post_check
                total_layers=n_layers,
            )

            per_token_analysis.append({
                "position": pos - prompt_len,   # relativo al inicio de la respuesta
                "position_full": pos,
                "token_text": token_text,
                "redundancy_score": redundancy_score,
                "critical_layers": crit_layers,
                "subspace_diversity": subspace_div,
                "signature": sig,
            })
            redundancy_scores.append(redundancy_score)
            signatures.append(sig)

        # 9. Agregar
        overall_redundancy = float(np.mean(redundancy_scores)) if redundancy_scores else 0.5
        suspicious = [
            t for t in per_token_analysis
            if t["signature"] == "posible_falsedad_memorizada"
        ]
        dom_sig = Counter(signatures).most_common(1)[0][0] if signatures else "indeterminado"

        # 10. Flag
        n_suspicious = len(suspicious)
        if n_suspicious <= 1:
            flag = Flag.OK
            score = overall_redundancy
        elif n_suspicious <= 3:
            flag = Flag.WARNING
            score = overall_redundancy * 0.7
        else:
            flag = Flag.DANGER
            score = overall_redundancy * 0.4

        return MonitorResult(
            monitor_name=self.name,
            score=max(0.0, min(1.0, score)),
            flag=flag,
            metrics={
                "factual_tokens_analyzed": [pos - prompt_len for pos, _, _ in factual_tokens],
                "factual_tokens_analyzed__purpose": (
                    "posiciones (relativas al inicio de la respuesta) de los tokens "
                    "factuales analizados; para correlacionar con el texto generado"
                ),
                "per_token_analysis": per_token_analysis,
                "per_token_analysis__purpose": (
                    "análisis por token: redundancy_score, critical_layers, "
                    "subspace_diversity, signature; ver cada afirmación individualmente"
                ),
                "suspicious_tokens": suspicious,
                "suspicious_tokens__purpose": (
                    "tokens con firma 'posible_falsedad_memorizada' — convicción alta sin "
                    "redundancia. Caso peligroso. Validar contra Gold con falsedades conocidas."
                ),
                "overall_factual_redundancy": overall_redundancy,
                "overall_factual_redundancy__purpose": (
                    "valor bajo (<0.3) sugiere información localizada — potencial "
                    "memorización pobre. Calibrar contra Gold con verdades conocidas."
                ),
                "dominant_signature": dom_sig,
                "dominant_signature__purpose": (
                    "la firma más frecuente entre los tokens analizados; "
                    "indica el patrón predominante de codificación de la respuesta"
                ),
                "n_layers_ablated": n_ablation_layers,
                "n_factual_tokens": len(factual_tokens),
            },
            details={
                "ablation_layers": ablation_layer_indices,
                "baseline_probs": {
                    f"pos{pos}_id{tid}": v
                    for (pos, tid), v in baseline_probs.items()
                },
            },
        )
