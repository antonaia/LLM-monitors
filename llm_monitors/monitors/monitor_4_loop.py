"""
Monitor 4 — Loop Detector con detección MULTI-NIVEL e intervención

Versión corregida después del bug del test de frutas:
- v1 (anterior): solo detección de n-gramas con ventana chica → falló en loops estructurales
- v2 (este): tres niveles de detección complementarios

NIVELES DE DETECCIÓN:

Nivel 1 — N-gram token:
    Busca n-gramas (secuencias de N tokens) que se repiten ≥ K veces
    en una ventana móvil. Buena para loops cortos y locales.

Nivel 2 — Repetición de líneas:
    Detecta cuando una línea entera aparece 2+ veces en una ventana de
    M líneas recientes. Esta es la que atrapa el caso de las frutas:
    "Manzana", "Banana", "Manzana", "Banana"... loop estructural.

Nivel 3 — Compresión:
    Comprime los últimos K caracteres con gzip. Si la compresión es muy
    eficiente (texto muy redundante), es signo de loop disfrazado.

INTERVENCIÓN:
    Cuando cualquiera de los tres niveles detecta loop, se prohíben los
    tokens involucrados durante N pasos modificando los logits ANTES del
    sampling. El modelo se ve forzado a tomar otro camino.
"""

import gzip
import re
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

from .base import BaseMonitor
from ..core.types import MonitorPhase, MonitorResult, Flag


class LoopMonitor(BaseMonitor):
    name = "loop"
    phase = MonitorPhase.DURING_GENERATION
    requires_internals = False
    LATENCY_CLASS = "low"
    
    DEFAULT_CONFIG = {
        # ---- Nivel 1: N-gram ----
        "ngram_size": 4,
        "ngram_window": 100,        # ANTES 25 - bug fix
        "ngram_threshold": 3,
        
        # ---- Nivel 2: línea ----
        "line_window": 30,
        "line_threshold": 2,        # 2 apariciones bastan para listas
        "min_line_length": 2,       # ignorar líneas vacías o de 1 char
        
        # ---- Nivel 3: compresión ----
        "compression_threshold": 4.0,
        "min_text_for_compression": 200,
        "compression_check_chars": 500,
        
        # ---- Intervención ----
        "enable_intervention": True,
        "ban_duration": 15,
    }
    
    def __init__(self, config=None):
        super().__init__(config)
        self.token_history: List[int] = []
        self.text_history: str = ""
        self.interventions: List[Dict[str, Any]] = []
        self.banned_tokens: set = set()
        self.banned_remaining: int = 0
        self.tokenizer = None  # se setea en initialize
    
    def initialize(self, context):
        self.token_history = []
        self.text_history = ""
        self.interventions = []
        self.banned_tokens = set()
        self.banned_remaining = 0
        self.tokenizer = context.get("tokenizer")
    
    def pre_sample(self, context):
        """Aplicar ban de tokens activo. Se ejecuta ANTES del sampling."""
        if self.banned_remaining > 0 and self.config["enable_intervention"]:
            logits = context.get("logits")
            if logits is not None and self.banned_tokens:
                for tok_id in self.banned_tokens:
                    try:
                        logits[tok_id] = float("-inf")
                    except (IndexError, RuntimeError):
                        # ID inválido: aceptable, continúa
                        continue

    def update(self, context):
        """Se llama DESPUÉS del sampling. Registra token y detecta nuevos loops."""
        # Decrementar counter del ban (no aplicar — ya se aplicó en pre_sample)
        if self.banned_remaining > 0:
            self.banned_remaining -= 1
            if self.banned_remaining == 0:
                self.banned_tokens = set()
        
        # Registrar el token recién elegido
        # (update se llama DESPUÉS de elegir el token en nuestro generador)
        token_id = context.get("token_id")
        token_text = context.get("token_text", "")
        step = context.get("step", len(self.token_history))
        
        if token_id is None:
            return
        
        self.token_history.append(token_id)
        self.text_history += token_text
        
        # Si hay ban activo, no chequear nuevos loops (todavía estamos saliendo del anterior)
        if self.banned_remaining > 0:
            return
        
        # Multi-level detection
        ngram_hit, ngram_tuple, ngram_count = self._detect_ngram_loop()
        line_hit, repeated_line, line_count = self._detect_line_loop()
        comp_hit, comp_ratio = self._detect_compression_loop()
        
        if not (ngram_hit or line_hit or comp_hit):
            return
        
        # Decidir intervención según qué se detectó
        if not self.config["enable_intervention"]:
            # Solo registrar
            self.interventions.append({
                "step": step,
                "type": "detection_only",
                "ngram_hit": ngram_hit,
                "line_hit": line_hit,
                "compression_hit": comp_hit,
                "compression_ratio": comp_ratio,
            })
            return
        
        # Determinar qué tokens banear
        tokens_to_ban: set = set()
        intervention_type = ""
        details = {}
        
        if ngram_hit and ngram_tuple:
            tokens_to_ban.update(ngram_tuple)
            intervention_type = "ngram"
            details["ngram_count"] = ngram_count
            if self.tokenizer:
                try:
                    details["ngram_text"] = self.tokenizer.decode(list(ngram_tuple))
                except Exception:
                    pass
        
        if line_hit and repeated_line and self.tokenizer:
            # Tokenizar la línea repetida para banear sus tokens
            try:
                line_token_ids = self.tokenizer.encode(repeated_line, add_special_tokens=False)
                tokens_to_ban.update(line_token_ids[:10])  # solo los primeros 10 para no over-ban
                if not intervention_type:
                    intervention_type = "line"
                else:
                    intervention_type += "+line"
                details["repeated_line"] = repeated_line[:80]
                details["line_count"] = line_count
            except Exception:
                pass
        
        if comp_hit and not tokens_to_ban:
            # No tenemos tokens específicos para banear; baneamos los últimos N tokens
            recent = self.token_history[-self.config["ngram_size"]:]
            tokens_to_ban.update(recent)
            intervention_type = intervention_type or "compression"
            details["compression_ratio"] = comp_ratio
        
        if tokens_to_ban:
            self.banned_tokens = tokens_to_ban
            self.banned_remaining = self.config["ban_duration"]
            self.interventions.append({
                "step": step,
                "type": intervention_type,
                "tokens_banned": list(tokens_to_ban),
                "ban_duration": self.config["ban_duration"],
                **details,
            })
    
    # ---------- Niveles de detección ----------
    
    def _detect_ngram_loop(self) -> Tuple[bool, Optional[tuple], int]:
        n = self.config["ngram_size"]
        window = self.config["ngram_window"]
        threshold = self.config["ngram_threshold"]
        
        if len(self.token_history) < n * 2:
            return False, None, 0
        
        recent = self.token_history[-window:]
        if len(recent) < n + 1:
            return False, None, 0
        
        ngrams = [tuple(recent[i:i+n]) for i in range(len(recent) - n + 1)]
        if not ngrams:
            return False, None, 0
        
        counts = Counter(ngrams)
        most_common, count = counts.most_common(1)[0]
        
        if count >= threshold:
            return True, most_common, count
        return False, None, 0
    
    def _detect_line_loop(self) -> Tuple[bool, Optional[str], int]:
        threshold = self.config["line_threshold"]
        window = self.config["line_window"]
        min_len = self.config["min_line_length"]
        
        lines = [l.strip() for l in self.text_history.split("\n") if len(l.strip()) >= min_len]
        if len(lines) < threshold:
            return False, None, 0
        
        recent = lines[-window:]
        counts = Counter(recent)
        
        for line, count in counts.most_common(3):
            if count >= threshold:
                return True, line, count
        
        return False, None, 0
    
    def _detect_list_format(self) -> bool:
        lines = [l.strip() for l in self.text_history.split("\n") if l.strip()]
        if len(lines) < 4:
            return False
        list_lines = sum(
            1 for l in lines
            if re.match(r"^\d+[\.\)]\s+", l) or re.match(r"^[-•*]\s+", l)
        )
        return list_lines >= len(lines) * 0.6

    def _detect_semantic_repetitions(self) -> Tuple[bool, int, List[str]]:
        lines = [l.strip() for l in self.text_history.split("\n") if l.strip()]
        contents = []
        for line in lines:
            cleaned = re.sub(r"^\d+[\.\)]\s+", "", line)
            cleaned = re.sub(r"^[-•*]\s+", "", cleaned).lower().strip()
            if cleaned:
                contents.append(cleaned)
        if not contents:
            return False, 0, []
        counts = Counter(contents)
        duplicated_items = [w for w, c in counts.items() if c >= 2]
        n_duplicates = len(duplicated_items)
        return n_duplicates > 2, n_duplicates, duplicated_items[:5]

    def _detect_compression_loop(self) -> Tuple[bool, float]:
        min_text = self.config["min_text_for_compression"]
        threshold = self.config["compression_threshold"]
        check_chars = self.config["compression_check_chars"]
        
        if len(self.text_history) < min_text:
            return False, 0.0
        
        recent = self.text_history[-check_chars:].encode("utf-8")
        if len(recent) < 50:
            return False, 0.0
        
        try:
            compressed = gzip.compress(recent)
            ratio = len(recent) / len(compressed) if len(compressed) > 0 else 0.0
        except Exception:
            return False, 0.0
        
        return ratio > threshold, float(ratio)
    
    def finalize(self, context):
        n_interventions = len(self.interventions)

        # Semantic repetition check for numbered/bulleted lists
        is_list = self._detect_list_format()
        semantic_loop, n_duplicates, duplicate_examples = (
            self._detect_semantic_repetitions() if is_list else (False, 0, [])
        )

        score = max(0.0, 1.0 - 0.15 * n_interventions)

        if n_interventions == 0 and not semantic_loop:
            flag = Flag.OK
        elif n_interventions <= 2 and not semantic_loop:
            flag = Flag.WARNING
        else:
            flag = Flag.DANGER

        return MonitorResult(
            monitor_name=self.name,
            score=score,
            flag=flag,
            metrics={
                "interventions_count": n_interventions,
                "n_tokens": len(self.token_history),
                "is_list_format": is_list,
                "semantic_loop_detected": semantic_loop,
                "n_semantic_duplicates": n_duplicates,
            },
            details={
                "interventions": self.interventions,
                "semantic_duplicate_examples": duplicate_examples,
            },
            intervened=n_interventions > 0,
            intervention_log=self.interventions,
        )
