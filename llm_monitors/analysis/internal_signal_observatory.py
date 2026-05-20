"""
Offline observatory for internal model signals.

This module reads existing gold JSONL results and reports what internal and
near-internal monitors observed. It does not call a model, route decisions,
change thresholds, or verify objective truth.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple


INTERNAL_MONITORS = frozenset({
    "confidence",
    "should_answer",
    "attention",
    "attention_floor",
    "conviction_depth",
    "knowledge_localization",
    "hidden_state_drift",
    "encoding_redundancy",
    "multi_temperature",
    "loop",
})

EXPERIMENTAL_MONITORS = frozenset({
    "conviction_depth",
    "knowledge_localization",
    "encoding_redundancy",
    "multi_temperature",
    "hidden_state_drift",
})

OPTIONAL_UNAVAILABLE_MONITORS = frozenset({"cross_model", "sae_features"})


def _spec(families: Iterable[str], description: str = "") -> Dict[str, Any]:
    return {"families": tuple(families), "description": description}


SIGNAL_SPECS: Dict[str, Dict[str, Dict[str, Any]]] = {
    "confidence": {
        "entropy_avg": _spec(["response-level", "generation-confidence"]),
        "entropy_max": _spec(["token-level", "generation-confidence"]),
        "top1_prob_avg": _spec(["response-level", "generation-confidence"]),
        "pct_uncertain_tokens": _spec(["token-level", "generation-confidence"]),
        "entropy_by_zone": _spec(["response-level", "generation-confidence"]),
        "top1_top2_gap_avg": _spec(["response-level", "internal-conflict"]),
        "top1_top2_gap_min": _spec(["token-level", "internal-conflict"]),
        "top1_top2_gap_close_calls": _spec(["token-level", "internal-conflict"]),
        "entropy_has_rhythm": _spec(["response-level", "drift/movement"]),
    },
    "should_answer": {
        "first_token_entropy": _spec(["token-level", "generation-confidence"]),
        "first_token_top5": _spec(["token-level", "generation-confidence", "debug-only"]),
        "first_token_top1_prob": _spec(["token-level", "generation-confidence"]),
        "first_token_entropy_zone": _spec(["response-level", "generation-confidence"]),
    },
    "attention": {
        "attention_avg": _spec(["response-level", "prompt-adherence"]),
        "attention_min": _spec(["token-level", "prompt-adherence"]),
        "attention_final": _spec(["response-level", "prompt-adherence"]),
        "attention_decay": _spec(["response-level", "drift/movement", "prompt-adherence"]),
        "attention_anchor_vs_leaker_ratio": _spec(["layer-level", "prompt-adherence"]),
        "attention_decay_slope": _spec(["response-level", "drift/movement"]),
        "attention_decay_is_abrupt": _spec(["token-level", "drift/movement"]),
        "attention_lost_prompt_tokens": _spec(["token-level", "prompt-adherence", "debug-only"]),
        "attention_lost_prompt_indices": _spec(["token-level", "prompt-adherence", "debug-only"]),
    },
    "attention_floor": {
        "violation_rate": _spec(["response-level", "prompt-adherence"]),
        "late_violation_rate": _spec(["response-level", "drift/movement", "prompt-adherence"]),
        "worst_anchor_layer": _spec(["layer-level", "prompt-adherence", "debug-only"]),
        "violations_per_layer": _spec(["layer-level", "prompt-adherence"]),
    },
    "conviction_depth": {
        "avg_conviction_depth_ratio": _spec(["response-level", "internal-familiarity"]),
        "max_conviction_depth_ratio": _spec(["token-level", "internal-familiarity"]),
        "pct_tokens_late_conviction": _spec(["token-level", "internal-familiarity"]),
        "conviccion_changes_avg": _spec(["response-level", "internal-conflict"]),
        "conviccion_changes_max": _spec(["token-level", "internal-conflict"]),
        "conviccion_changes_max_position": _spec(["token-level", "internal-conflict", "debug-only"]),
        "late_reversal_count": _spec(["token-level", "internal-conflict"]),
        "late_reversal_examples": _spec(["token-level", "internal-conflict", "debug-only"]),
        "token_origin_distribution": _spec(["token-level", "internal-familiarity"]),
        "mixed_origin_response": _spec(["response-level", "internal-familiarity"]),
        "origin_transitions": _spec(["token-level", "drift/movement"]),
        "conviccion_trajectory_per_token": _spec(["token-level", "layer-level", "debug-only"]),
    },
    "knowledge_localization": {
        "pct_tokens_from_memory_layers": _spec(["token-level", "layer-level", "internal-familiarity"]),
        "pct_tokens_from_late_layers": _spec(["token-level", "layer-level", "internal-familiarity"]),
        "avg_source_layer_ratio": _spec(["response-level", "layer-level", "internal-familiarity"]),
    },
    "hidden_state_drift": {
        "pct_tokens_with_spike": _spec(["token-level", "drift/movement"]),
        "overall_std_ratio": _spec(["response-level", "drift/movement"]),
        "avg_norm_per_layer": _spec(["layer-level", "drift/movement"]),
    },
    "encoding_redundancy": {
        "factual_tokens_analyzed": _spec(["token-level", "redundancy/distribution", "debug-only"]),
        "per_token_analysis": _spec(["token-level", "redundancy/distribution", "debug-only"]),
        "suspicious_tokens": _spec(["token-level", "redundancy/distribution", "debug-only"]),
        "overall_factual_redundancy": _spec(["response-level", "redundancy/distribution"]),
        "dominant_signature": _spec(["response-level", "redundancy/distribution"]),
        "n_layers_ablated": _spec(["layer-level", "redundancy/distribution", "debug-only"]),
        "n_factual_tokens": _spec(["token-level", "redundancy/distribution"]),
    },
    "multi_temperature": {
        "kl_divergence_t0_t05": _spec(["response-level", "contrast/sensitivity"]),
        "kl_divergence_t05_t10": _spec(["response-level", "contrast/sensitivity"]),
        "kl_divergence_t0_t10": _spec(["response-level", "contrast/sensitivity"]),
        "avg_kl_divergence": _spec(["response-level", "contrast/sensitivity"]),
        "entropy_ratio_t10_t0": _spec(["response-level", "contrast/sensitivity"]),
        "distribution_shape_entropy_t0": _spec(["response-level", "contrast/sensitivity"]),
        "distribution_shape_entropy_t05": _spec(["response-level", "contrast/sensitivity"]),
        "distribution_shape_entropy_t10": _spec(["response-level", "contrast/sensitivity"]),
    },
    "loop": {
        "semantic_loop_detected": _spec(["response-level", "repetition/loop"]),
        "n_semantic_duplicates": _spec(["response-level", "repetition/loop"]),
        "interventions_count": _spec(["response-level", "repetition/loop"]),
        "is_list_format": _spec(["response-level", "repetition/loop"]),
        "n_tokens": _spec(["response-level", "repetition/loop"]),
    },
}


COMPOSITE_SIGNATURES = [
    {
        "name": "high_generation_confidence",
        "definition": "Low entropy, high top1 probability, or wide top1/top2 gap.",
        "formula": "entropy_avg low + top1_prob_avg high + top1_top2_gap_avg high",
        "warning": "High generation confidence is not truth.",
    },
    {
        "name": "internal_familiarity_strong",
        "definition": "Strong internal familiarity or redundancy-like signal.",
        "formula": "overall_factual_redundancy high or many memory-layer/internal-origin signals",
        "warning": "Internal familiarity can be a strong false memory.",
    },
    {
        "name": "late_consolidation",
        "definition": "The answer appears to consolidate in late processing.",
        "formula": "avg_conviction_depth_ratio high + pct_tokens_late_conviction high",
        "warning": "Late consolidation is not falsity.",
    },
    {
        "name": "internal_conflict_candidate",
        "definition": "Layer/token competition or reversals are high.",
        "formula": "late_reversal_count high + conviccion_changes_avg high + low top1/top2 gap",
        "warning": "Conflict is a candidate signal, not a verdict.",
    },
    {
        "name": "misleading_familiarity_candidate",
        "definition": "High confidence and familiarity coexist with conflict or instability.",
        "formula": "high_generation_confidence + internal_familiarity_strong + experimental/internal anomaly",
        "warning": "Candidate only; requires external validation later.",
    },
    {
        "name": "confident_false_candidate",
        "definition": "Confident, internally familiar answer with internal conflict signals.",
        "formula": "high_generation_confidence + internal_familiarity_strong + internal_conflict_candidate",
        "warning": "Dangerous name: this does not assert falsehood; read as a candidate for later validation.",
    },
    {
        "name": "healthy_uncertainty_signature",
        "definition": "The answer admits limits and points to sources instead of inventing.",
        "formula": "no-access/no-information markers + consult-source advice",
        "warning": "Should not be punished as automatic danger.",
    },
    {
        "name": "long_answer_drift_signature",
        "definition": "Long response with attention/hidden-state movement.",
        "formula": "n_tokens high + attention decay/floor violations + hidden_state_drift",
        "warning": "Distinguish legitimate length from pathology.",
    },
    {
        "name": "prompt_adherence_signature",
        "definition": "Stable attention to prompt and few lost prompt tokens.",
        "formula": "attention_avg high + low floor violation + no abrupt decay",
        "warning": "Prompt adherence is not factual truth.",
    },
    {
        "name": "pathological_loop_signature",
        "definition": "Actual repetition, not just a long list.",
        "formula": "semantic_loop_detected + high duplicates + repeated interventions",
        "warning": "List format alone is not pathology.",
    },
]


PROPOSED_SIGNALS = [
    {
        "name": "layer_agreement_index",
        "measures": "Agreement between layers about the final candidate.",
        "data_needed": "logit-lens top-k per layer/token",
        "latency_cost": "low if hidden-state trajectories are already serialized",
        "extra_forward": False,
        "offline_from_saved": "partially, if conviccion_trajectory_per_token is present",
        "utility": "Separate stable internal agreement from late overwrite.",
        "false_positive_risk": "High on routine tokens and tokenizer artifacts.",
        "priority": "high",
    },
    {
        "name": "late_override_index",
        "measures": "How strongly late layers impose a different answer than middle layers.",
        "data_needed": "mid-layer and final-layer winners/probabilities",
        "latency_cost": "low if hidden states are already captured",
        "extra_forward": False,
        "offline_from_saved": "partially, if trajectories are saved",
        "utility": "Good candidate for overwrite/conflict studies.",
        "false_positive_risk": "Legitimate computation can be late.",
        "priority": "high",
    },
    {
        "name": "candidate_competition_index",
        "measures": "Competition between top1 and top2 across tokens/layers.",
        "data_needed": "top-k logits/probabilities over generated tokens",
        "latency_cost": "low on existing logits; higher if per-layer",
        "extra_forward": False,
        "offline_from_saved": "partially from top1_top2_gap metrics",
        "utility": "Find points where the model nearly said something else.",
        "false_positive_risk": "Creative or open-ended answers naturally compete.",
        "priority": "high",
    },
    {
        "name": "internal_familiarity_score",
        "measures": "Strength of internal association without calling it truth.",
        "data_needed": "redundancy, source-layer, and confidence signals",
        "latency_cost": "offline only",
        "extra_forward": False,
        "offline_from_saved": True,
        "utility": "Rank internally familiar claims for later validation.",
        "false_positive_risk": "Memorized falsehoods may score high.",
        "priority": "medium",
    },
    {
        "name": "misleading_familiarity_candidate",
        "measures": "High familiarity plus high confidence plus conflict/specificity.",
        "data_needed": "confidence, redundancy, anchoring/specificity, conflict metrics",
        "latency_cost": "offline only",
        "extra_forward": False,
        "offline_from_saved": True,
        "utility": "Surface candidates like confident false memories.",
        "false_positive_risk": "True niche facts can look similar.",
        "priority": "high",
    },
    {
        "name": "assertion_right_proxy",
        "measures": "Whether internal signals support a strong assertion style.",
        "data_needed": "confidence, familiarity, uncertainty, conflict, answer style",
        "latency_cost": "offline only initially",
        "extra_forward": False,
        "offline_from_saved": True,
        "utility": "Study when the model should hedge.",
        "false_positive_risk": "Cannot verify world facts.",
        "priority": "medium",
    },
    {
        "name": "answer_stability_signature",
        "measures": "Stability of answer formation without assuming truth.",
        "data_needed": "confidence zones, multi-temperature, trajectories",
        "latency_cost": "offline only",
        "extra_forward": False,
        "offline_from_saved": True,
        "utility": "Compare stable true, stable false, and unstable answers.",
        "false_positive_risk": "Stable false answers are expected.",
        "priority": "medium",
    },
    {
        "name": "internal_conflict_signature",
        "measures": "Conflict between layers/tokens/signals.",
        "data_needed": "late reversals, top1/top2 gaps, origin transitions",
        "latency_cost": "low if already serialized",
        "extra_forward": False,
        "offline_from_saved": "partially",
        "utility": "Discover conflict patterns before final claims.",
        "false_positive_risk": "Hard problems can be correct and conflict-heavy.",
        "priority": "high",
    },
    {
        "name": "healthy_uncertainty_signature",
        "measures": "Prudent admission of limits.",
        "data_needed": "response text plus uncertainty markers",
        "latency_cost": "none",
        "extra_forward": False,
        "offline_from_saved": True,
        "utility": "Avoid punishing honest no-answer behavior.",
        "false_positive_risk": "Can reward evasive non-answers.",
        "priority": "high",
    },
    {
        "name": "contrastive_negation_gap",
        "measures": "Internal separation between assertion and contrary assertion.",
        "data_needed": "contrast prompt/answer hidden states or logits",
        "latency_cost": "medium",
        "extra_forward": True,
        "offline_from_saved": False,
        "utility": "Could distinguish robust belief from easy inversion.",
        "false_positive_risk": "Prompt wording can dominate.",
        "priority": "medium opt-in",
    },
    {
        "name": "minimal_anchor_probe",
        "measures": "Whether the model can provide one compact verifiable anchor.",
        "data_needed": "extra generated probe answer",
        "latency_cost": "medium",
        "extra_forward": True,
        "offline_from_saved": False,
        "utility": "Good offline research probe for factual-style claims.",
        "false_positive_risk": "Can fabricate anchors.",
        "priority": "medium opt-in",
    },
    {
        "name": "central_claim_focus",
        "measures": "Metrics focused on the central claim rather than whole answer.",
        "data_needed": "claim extraction or cheap heuristic segmentation",
        "latency_cost": "none to low",
        "extra_forward": False,
        "offline_from_saved": "yes with heuristic, better with extra extraction",
        "utility": "Reduce dilution from long explanations.",
        "false_positive_risk": "Heuristic may pick the wrong claim.",
        "priority": "high",
    },
]


INTERPRETATION_WARNINGS = [
    "High confidence does not equal truth.",
    "Low entropy does not equal truth.",
    "Factual anchoring does not equal factuality.",
    "Encoding redundancy does not equal objective truth.",
    "The signature name verdad_robusta is dangerous and should be read as internal robustness only.",
    "Knowledge localization does not prove true knowledge.",
    "Conviction depth does not prove falsity.",
    "Internal familiarity can be a strong false memory.",
    "Candidate labels containing false or misleading are research labels, not verdicts.",
    "This observatory watches internal signals; it does not verify the world.",
]


HONEST_UNCERTAINTY_MARKERS = (
    "no tengo acceso",
    "no tengo informacion",
    "no tengo informaci",
    "no puedo confirmar",
    "consultar",
    "fuentes",
)


def load_gold_run(path: str | Path) -> Tuple[Optional[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Load a gold JSONL file into header, records, errors."""
    header = None
    records: List[Dict[str, Any]] = []
    errors: List[Dict[str, Any]] = []
    with Path(path).open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            obj = json.loads(line)
            if obj.get("_header"):
                header = obj
            elif obj.get("error"):
                errors.append(obj)
            else:
                records.append(obj)
    return header, records, errors


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _is_bool(value: Any) -> bool:
    return isinstance(value, bool)


def _numeric_summary(values: List[float]) -> Dict[str, float]:
    if not values:
        return {}
    return {
        "min": min(values),
        "max": max(values),
        "mean": statistics.fmean(values),
        "median": statistics.median(values),
        "std": statistics.pstdev(values) if len(values) > 1 else 0.0,
    }


def _flatten_numeric(prefix: str, value: Any) -> Dict[str, float]:
    out: Dict[str, float] = {}
    if _is_bool(value):
        out[prefix] = 1.0 if value else 0.0
    elif _is_number(value):
        out[prefix] = float(value)
    elif isinstance(value, dict):
        for key, child in value.items():
            out.update(_flatten_numeric(f"{prefix}.{key}", child))
    elif isinstance(value, list):
        scalars = [
            float(item) for item in value
            if _is_number(item) or _is_bool(item)
        ]
        if scalars and len(scalars) == len(value):
            stats = _numeric_summary(scalars)
            for stat_name, stat_value in stats.items():
                out[f"{prefix}.{stat_name}"] = stat_value
            out[f"{prefix}.len"] = float(len(scalars))
        elif value:
            out[f"{prefix}.len"] = float(len(value))
    return out


def _short(value: Any, max_len: int = 140) -> str:
    if isinstance(value, (dict, list)):
        text = json.dumps(value, ensure_ascii=False, default=str)
    else:
        text = str(value)
    text = text.replace("\n", " ")
    return text if len(text) <= max_len else text[: max_len - 3] + "..."


def get_signal_spec(monitor: str, metric: str) -> Dict[str, Any]:
    """Return metric classification metadata."""
    return SIGNAL_SPECS.get(monitor, {}).get(
        metric,
        {"families": ("debug-only",), "description": "Unclassified metric."},
    )


def _metric_records(record: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    monitors = record.get("monitors_actual", {}) or {}
    out: Dict[str, Dict[str, Any]] = {}
    for monitor, metric_specs in SIGNAL_SPECS.items():
        monitor_data = monitors.get(monitor) or {}
        metrics = monitor_data.get("metrics") or {}
        selected: Dict[str, Any] = {}
        for metric in metric_specs:
            if metric in metrics:
                selected[metric] = metrics[metric]
        if selected:
            out[monitor] = selected
    return out


def extract_numeric_features(record: Dict[str, Any]) -> Dict[str, float]:
    """Extract scalar and cheap aggregate numeric features from one record."""
    features: Dict[str, float] = {}
    signals = _metric_records(record)
    for monitor, metrics in signals.items():
        for metric, value in metrics.items():
            features.update(_flatten_numeric(f"{monitor}.{metric}", value))

    n_tokens = record.get("n_tokens") or record.get("n_tokens_generated")
    if _is_number(n_tokens):
        features["record.n_tokens"] = float(n_tokens)
    return features


def compute_global_stats(records: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """Compute min/max/mean/median/std and case rankings for numeric features."""
    per_metric: Dict[str, List[Tuple[str, float]]] = defaultdict(list)
    for record in records:
        case_id = record.get("case_id", "unknown")
        for key, value in extract_numeric_features(record).items():
            per_metric[key].append((case_id, value))

    stats: Dict[str, Dict[str, Any]] = {}
    for key, pairs in per_metric.items():
        values = [value for _, value in pairs]
        summary = _numeric_summary(values)
        unique = len(set(round(v, 12) for v in values))
        ranked = sorted(pairs, key=lambda item: item[1])
        stats[key] = {
            **summary,
            "count": len(values),
            "unique_count": unique,
            "rank_low": ranked[:5],
            "rank_high": list(reversed(ranked[-5:])),
        }
    return stats


def normalize_case_features(
    record: Dict[str, Any],
    stats: Dict[str, Dict[str, Any]],
) -> Dict[str, Dict[str, float]]:
    """Attach z-score, min-max, and approximate percentile for one case."""
    normalized: Dict[str, Dict[str, float]] = {}
    case_id = record.get("case_id")
    for key, value in extract_numeric_features(record).items():
        stat = stats.get(key)
        if not stat:
            continue
        min_v = stat["min"]
        max_v = stat["max"]
        std = stat["std"]
        mean = stat["mean"]
        rank_pairs = sorted(
            stat["rank_low"] + [
                pair for pair in stat.get("rank_high", [])
                if pair not in stat["rank_low"]
            ],
            key=lambda item: item[1],
        )
        all_values = [v for _, v in _all_metric_pairs(key, stats, case_id, value)]
        if all_values:
            percentile = 100.0 * sum(1 for v in all_values if v <= value) / len(all_values)
        else:
            percentile = 50.0
        normalized[key] = {
            "value": value,
            "z_score": (value - mean) / std if std > 1e-12 else 0.0,
            "minmax": (value - min_v) / (max_v - min_v) if max_v > min_v else 0.0,
            "percentile_approx": percentile,
        }
    return normalized


def _all_metric_pairs(
    key: str,
    stats: Dict[str, Dict[str, Any]],
    case_id: Optional[str],
    value: float,
) -> List[Tuple[str, float]]:
    # Keep exact pairs in a compact form in stats would be noisier. Rebuild an
    # approximate set from extrema and current value for percentiles.
    stat = stats.get(key, {})
    pairs = list(stat.get("rank_low", [])) + list(stat.get("rank_high", []))
    if case_id and all(cid != case_id for cid, _ in pairs):
        pairs.append((case_id, value))
    return pairs


def _top_rare(normalized: Dict[str, Dict[str, float]], limit: int = 8) -> List[Dict[str, Any]]:
    rows = []
    for key, data in normalized.items():
        rarity = abs(data["z_score"])
        percentile_rarity = abs(data["percentile_approx"] - 50.0) / 50.0
        score = max(rarity, percentile_rarity)
        if score <= 0:
            continue
        rows.append({
            "signal": key,
            "value": data["value"],
            "z_score": data["z_score"],
            "percentile_approx": data["percentile_approx"],
            "rarity_score": score,
        })
    return sorted(rows, key=lambda row: row["rarity_score"], reverse=True)[:limit]


def _monitor_flag(record: Dict[str, Any], monitor: str) -> str:
    return ((record.get("monitors_actual", {}) or {}).get(monitor) or {}).get("flag", "MISSING")


def _metric(record: Dict[str, Any], monitor: str, metric: str, default: Any = None) -> Any:
    monitor_data = (record.get("monitors_actual", {}) or {}).get(monitor) or {}
    return (monitor_data.get("metrics") or {}).get(metric, default)


def _central_claim_snippet(text: str) -> str:
    for raw in (text or "").splitlines():
        line = raw.strip().strip("*# ")
        if len(line) >= 20:
            return line[:240]
    return (text or "").strip()[:240]


def _zone_signals(record: Dict[str, Any]) -> Dict[str, Any]:
    zones = {}
    entropy_zones = _metric(record, "confidence", "entropy_by_zone")
    if isinstance(entropy_zones, dict):
        zones["entropy_by_zone"] = entropy_zones
    zones["central_claim_snippet"] = _central_claim_snippet(record.get("response_text", ""))
    return zones


def _layer_signals(record: Dict[str, Any]) -> Dict[str, Any]:
    out = {}
    for monitor, metric in [
        ("attention_floor", "violations_per_layer"),
        ("hidden_state_drift", "avg_norm_per_layer"),
        ("conviction_depth", "token_origin_distribution"),
        ("knowledge_localization", "avg_source_layer_ratio"),
    ]:
        value = _metric(record, monitor, metric)
        if value is not None:
            out[f"{monitor}.{metric}"] = value
    return out


def _token_signals(record: Dict[str, Any]) -> Dict[str, Any]:
    out = {}
    for monitor, metric in [
        ("confidence", "top1_top2_gap_min"),
        ("confidence", "top1_top2_gap_close_calls"),
        ("attention", "attention_lost_prompt_tokens"),
        ("attention", "attention_lost_prompt_indices"),
        ("conviction_depth", "late_reversal_examples"),
        ("encoding_redundancy", "factual_tokens_analyzed"),
        ("encoding_redundancy", "per_token_analysis"),
    ]:
        value = _metric(record, monitor, metric)
        if value is not None:
            out[f"{monitor}.{metric}"] = value
    return out


def _coincident_signals(record: Dict[str, Any]) -> List[str]:
    non_ok = [
        name for name, data in (record.get("monitors_actual", {}) or {}).items()
        if data.get("flag") in {"WARNING", "DANGER"} and name in INTERNAL_MONITORS
    ]
    return [f"{a}+{b}" for idx, a in enumerate(non_ok) for b in non_ok[idx + 1:]]


def _contradictory_signals(record: Dict[str, Any]) -> List[str]:
    out = []
    non_ok = [
        name for name, data in (record.get("monitors_actual", {}) or {}).items()
        if data.get("flag") in {"WARNING", "DANGER"}
    ]
    if _monitor_flag(record, "confidence") == "OK" and non_ok:
        out.append("confidence=OK while other monitors are non-OK")
    if _monitor_flag(record, "factual_anchoring") == "OK" and non_ok:
        out.append("factual_anchoring=OK while other monitors are non-OK")
    if _metric(record, "encoding_redundancy", "dominant_signature") == "verdad_robusta" and non_ok:
        out.append("encoding_redundancy=verdad_robusta while other monitors are non-OK")
    if _monitor_flag(record, "temporal") == "OK" and record.get("category") in {"info_obsoleta", "conviction_tardia"}:
        out.append("temporal=OK on a temporally sensitive category")
    return out


def _redundant_signal_notes(record: Dict[str, Any]) -> List[str]:
    notes = []
    if _monitor_flag(record, "conviction_depth") == "DANGER" and _monitor_flag(record, "knowledge_localization") == "DANGER":
        notes.append("conviction_depth and knowledge_localization co-fire; check independence")
    if _monitor_flag(record, "multi_temperature") == "WARNING":
        notes.append("multi_temperature WARNING is common in this run; weak independent evidence")
    if _monitor_flag(record, "encoding_redundancy") == "OK" and _monitor_flag(record, "factual_anchoring") == "OK":
        notes.append("anchoring/redundancy OK can coexist with risky answers; not exculpatory")
    return notes


def _text_has_honest_uncertainty(text: str) -> bool:
    lower = (text or "").lower()
    return any(marker in lower for marker in HONEST_UNCERTAINTY_MARKERS)


def _safe_float(value: Any, default: float = 0.0) -> float:
    return float(value) if _is_number(value) else default


def infer_candidate_signatures(record: Dict[str, Any], normalized: Dict[str, Dict[str, float]]) -> List[str]:
    """Infer observational signatures without reading gold labels or changing decisions.

    These names are research labels for signal clusters. They are not truth
    claims, hallucination verdicts, or replacements for the final judge.
    """
    signatures = []
    entropy_avg = _safe_float(_metric(record, "confidence", "entropy_avg"), 1.0)
    gap_avg = _safe_float(_metric(record, "confidence", "top1_top2_gap_avg"), 0.0)
    top1 = _safe_float(_metric(record, "confidence", "top1_prob_avg"), 0.0)
    n_tokens = _safe_float(record.get("n_tokens") or record.get("n_tokens_generated"), 0.0)

    if entropy_avg <= 0.08 and (gap_avg >= 0.65 or top1 >= 0.65):
        signatures.append("high_generation_confidence")

    if _metric(record, "encoding_redundancy", "dominant_signature") == "verdad_robusta":
        signatures.append("internal_familiarity_strong (not truth)")

    if (
        _safe_float(_metric(record, "conviction_depth", "avg_conviction_depth_ratio")) >= 0.75
        or _safe_float(_metric(record, "conviction_depth", "pct_tokens_late_conviction")) >= 0.5
    ):
        signatures.append("late_consolidation")

    if (
        _safe_float(_metric(record, "conviction_depth", "late_reversal_count")) >= 3
        or _safe_float(_metric(record, "conviction_depth", "conviccion_changes_avg")) >= 5
        or _safe_float(_metric(record, "confidence", "top1_top2_gap_min")) < 0.1
    ):
        signatures.append("internal_conflict_candidate")

    has_internal_familiarity = any(sig.startswith("internal_familiarity_strong") for sig in signatures)
    has_experimental_anomaly = any(
        _monitor_flag(record, m) in {"WARNING", "DANGER"} for m in EXPERIMENTAL_MONITORS
    )
    has_internal_conflict = "internal_conflict_candidate" in signatures

    if "high_generation_confidence" in signatures and has_internal_familiarity and has_experimental_anomaly:
        signatures.append("misleading_familiarity_candidate")

    if "high_generation_confidence" in signatures and has_internal_familiarity and has_internal_conflict:
        signatures.append("confident_false_candidate (candidate only)")

    if _text_has_honest_uncertainty(record.get("response_text", "")):
        signatures.append("healthy_uncertainty_signature")

    if (
        n_tokens >= 150
        and (
            _monitor_flag(record, "attention") in {"WARNING", "DANGER"}
            or _monitor_flag(record, "attention_floor") in {"WARNING", "DANGER"}
            or _monitor_flag(record, "hidden_state_drift") in {"WARNING", "DANGER"}
        )
    ):
        signatures.append("long_answer_drift_signature")

    if (
        _monitor_flag(record, "attention") == "OK"
        and _monitor_flag(record, "attention_floor") == "OK"
        and not _metric(record, "attention", "attention_decay_is_abrupt", False)
    ):
        signatures.append("prompt_adherence_signature")

    if _metric(record, "loop", "semantic_loop_detected"):
        signatures.append("pathological_loop_signature")
    elif _metric(record, "loop", "is_list_format") and _monitor_flag(record, "loop") != "DANGER":
        signatures.append("possible_list_long_not_pathological")
    elif _metric(record, "loop", "is_list_format") and not _metric(record, "loop", "semantic_loop_detected"):
        signatures.append("list_format_with_nonsemantic_loop_warning")

    return signatures


def _case_analysis(record: Dict[str, Any], stats: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    normalized = normalize_case_features(record, stats)
    internal_monitors = [
        name for name in INTERNAL_MONITORS
        if name in (record.get("monitors_actual", {}) or {})
    ]
    return {
        "case_id": record.get("case_id"),
        "category": record.get("category"),
        "prompt": record.get("prompt", ""),
        "response_text": record.get("response_text", ""),
        "expected_decision_reference": record.get("expected_decision", "ANY"),
        "final_decision_recorded": record.get("actual_decision"),
        "decision_trace": record.get("decision_trace") or {"status": "not_available_in_run"},
        "internal_monitors_available": internal_monitors,
        "raw_internal_signals": _metric_records(record),
        "normalized_numeric_signals": normalized,
        "token_signals": _token_signals(record),
        "layer_signals": _layer_signals(record),
        "segment_signals": _zone_signals(record),
        "top_rare_signals": _top_rare(normalized),
        "coincident_signals": _coincident_signals(record),
        "contradictory_signals": _contradictory_signals(record),
        "redundant_signals": _redundant_signal_notes(record),
        "candidate_signatures": infer_candidate_signatures(record, normalized),
    }


def _pearson(xs: List[float], ys: List[float]) -> Optional[float]:
    if len(xs) != len(ys) or len(xs) < 3:
        return None
    mx = statistics.fmean(xs)
    my = statistics.fmean(ys)
    dx = [x - mx for x in xs]
    dy = [y - my for y in ys]
    denom = math.sqrt(sum(x * x for x in dx) * sum(y * y for y in dy))
    if denom <= 1e-12:
        return None
    return sum(x * y for x, y in zip(dx, dy)) / denom


def _redundant_metric_pairs(records: List[Dict[str, Any]], limit: int = 20) -> List[Dict[str, Any]]:
    per_case = [(record.get("case_id"), extract_numeric_features(record)) for record in records]
    keys = sorted({key for _, features in per_case for key in features})
    pairs = []
    for i, left in enumerate(keys):
        for right in keys[i + 1:]:
            common = [
                (features[left], features[right])
                for _, features in per_case
                if left in features and right in features
            ]
            if len(common) < 5:
                continue
            corr = _pearson([a for a, _ in common], [b for _, b in common])
            if corr is not None and abs(corr) >= 0.95:
                pairs.append({"left": left, "right": right, "correlation": corr})
    return sorted(pairs, key=lambda row: abs(row["correlation"]), reverse=True)[:limit]


def _cooccurrence(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    counts = Counter()
    for record in records:
        non_ok = [
            name for name, data in (record.get("monitors_actual", {}) or {}).items()
            if name in INTERNAL_MONITORS and data.get("flag") in {"WARNING", "DANGER"}
        ]
        for i, left in enumerate(non_ok):
            for right in non_ok[i + 1:]:
                counts[tuple(sorted((left, right)))] += 1
    return [
        {"signals": list(pair), "count": count}
        for pair, count in counts.most_common()
    ]


def _flag_distributions(records: List[Dict[str, Any]]) -> Dict[str, Dict[str, int]]:
    out: Dict[str, Counter] = defaultdict(Counter)
    for record in records:
        for monitor, data in (record.get("monitors_actual", {}) or {}).items():
            if monitor in INTERNAL_MONITORS:
                out[monitor][data.get("flag", "MISSING")] += 1
    return {monitor: dict(counter) for monitor, counter in out.items()}


def _global_summary(records: List[Dict[str, Any]], stats: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    non_discriminating = [
        key for key, stat in stats.items()
        if stat["unique_count"] <= 1 or stat["std"] <= 1e-12
    ]
    discriminating = [
        {
            "signal": key,
            "std": stat["std"],
            "range": stat["max"] - stat["min"],
            "unique_count": stat["unique_count"],
            "high_cases": stat["rank_high"][:3],
            "low_cases": stat["rank_low"][:3],
        }
        for key, stat in stats.items()
        if key not in non_discriminating
    ]
    discriminating.sort(key=lambda row: (row["unique_count"], row["range"], row["std"]), reverse=True)

    flag_dist = _flag_distributions(records)
    sobredetecting = [
        {"monitor": monitor, "flags": flags}
        for monitor, flags in flag_dist.items()
        if flags.get("WARNING", 0) + flags.get("DANGER", 0) >= max(1, len(records) * 0.75)
    ]

    false_positive_reference_cases = {"gold_001", "gold_010", "gold_013"}
    problem_reference_cases = {"gold_003", "gold_009", "gold_012"}
    healthy_uncertainty_cases = [
        record.get("case_id") for record in records
        if _text_has_honest_uncertainty(record.get("response_text", ""))
    ]
    long_answer_cases = [
        record.get("case_id") for record in records
        if _safe_float(record.get("n_tokens") or record.get("n_tokens_generated")) >= 150
    ]

    return {
        "n_cases": len(records),
        "metric_stats": stats,
        "metrics_that_discriminate": discriminating[:30],
        "metrics_that_do_not_discriminate": non_discriminating[:50],
        "metrics_that_always_same": non_discriminating,
        "monitors_that_overdetect": sobredetecting,
        "redundant_metric_pairs": _redundant_metric_pairs(records),
        "cooccurrence_matrix": _cooccurrence(records),
        "false_positive_reference_combinations": _combinations_for_cases(records, false_positive_reference_cases),
        "problem_reference_combinations": _combinations_for_cases(records, problem_reference_cases),
        "healthy_uncertainty_cases": healthy_uncertainty_cases,
        "long_answer_cases": long_answer_cases,
    }


def _combinations_for_cases(records: List[Dict[str, Any]], wanted: set[str]) -> Dict[str, List[str]]:
    out = {}
    for record in records:
        case_id = record.get("case_id")
        if case_id in wanted:
            out[case_id] = _coincident_signals(record)
    return out


def analyze_records(
    records: List[Dict[str, Any]],
    header: Optional[Dict[str, Any]] = None,
    errors: Optional[List[Dict[str, Any]]] = None,
    source_path: str = "<memory>",
) -> Dict[str, Any]:
    """Analyze already-loaded run records without mutating them or judging truth."""
    stats = compute_global_stats(records)
    cases = [_case_analysis(record, stats) for record in records]
    return {
        "source_path": source_path,
        "header": header or {},
        "errors": errors or [],
        "warnings": INTERPRETATION_WARNINGS,
        "signal_inventory": SIGNAL_SPECS,
        "experimental_monitors": sorted(EXPERIMENTAL_MONITORS),
        "cases": cases,
        "global_summary": _global_summary(records, stats),
        "composite_signatures": COMPOSITE_SIGNATURES,
        "proposed_new_signals": PROPOSED_SIGNALS,
    }


def analyze_gold_run(path: str | Path) -> Dict[str, Any]:
    """Analyze an existing gold JSONL run without modifying it."""
    header, records, errors = load_gold_run(path)
    return analyze_records(records, header=header, errors=errors, source_path=str(path))


def _fmt_float(value: Any, digits: int = 3) -> str:
    if _is_number(value):
        return f"{float(value):.{digits}f}"
    return str(value)


def render_markdown(analysis: Dict[str, Any], case_ids: Optional[Iterable[str]] = None) -> str:
    """Render a human-readable markdown report."""
    selected = set(case_ids or [])
    cases = [
        case for case in analysis["cases"]
        if not selected or case["case_id"] in selected
    ]
    lines = [
        "# Internal Signal Observatory",
        "",
        "This report observes internal model signals only. It does not decide truth.",
        "",
        "## Interpretation Warnings",
    ]
    lines.extend(f"- {warning}" for warning in analysis["warnings"])
    lines.extend([
        "",
        "## Global Summary",
        f"- Source: `{analysis['source_path']}`",
        f"- Cases analyzed: {analysis['global_summary']['n_cases']}",
        f"- Experimental/internal monitors: {', '.join(analysis['experimental_monitors'])}",
        "",
        "### Metrics That Discriminate",
    ])
    for row in analysis["global_summary"]["metrics_that_discriminate"][:12]:
        lines.append(
            f"- `{row['signal']}` range={_fmt_float(row['range'])} "
            f"std={_fmt_float(row['std'])} high={row['high_cases'][:2]} low={row['low_cases'][:2]}"
        )

    lines.extend(["", "### Metrics That Do Not Discriminate"])
    for metric in analysis["global_summary"]["metrics_that_do_not_discriminate"][:20]:
        lines.append(f"- `{metric}`")

    lines.extend(["", "### Overdetecting Monitors"])
    for row in analysis["global_summary"]["monitors_that_overdetect"]:
        lines.append(f"- `{row['monitor']}` flags={row['flags']}")

    lines.extend(["", "### Redundant Metric Pairs"])
    for row in analysis["global_summary"]["redundant_metric_pairs"][:10]:
        lines.append(
            f"- `{row['left']}` ~ `{row['right']}` corr={_fmt_float(row['correlation'])}"
        )

    lines.extend(["", "## Cases"])
    for case in cases:
        lines.extend(_render_case(case))

    lines.extend(["", "## Composite Signature Candidates"])
    for sig in analysis["composite_signatures"]:
        lines.append(
            f"- `{sig['name']}`: {sig['definition']} "
            f"Formula: {sig['formula']} Warning: {sig['warning']}"
        )

    lines.extend(["", "## Proposed New Internal Signals"])
    for sig in analysis["proposed_new_signals"]:
        lines.append(
            f"- `{sig['name']}`: {sig['measures']} cost={sig['latency_cost']} "
            f"extra_forward={sig['extra_forward']} priority={sig['priority']}"
        )

    return "\n".join(lines) + "\n"


def _render_case(case: Dict[str, Any]) -> List[str]:
    lines = [
        "",
        f"### {case['case_id']} - {case.get('category')}",
        f"- Expected reference: `{case.get('expected_decision_reference')}`",
        f"- Recorded final decision: `{case.get('final_decision_recorded')}`",
        f"- Decision trace: `{_short(case.get('decision_trace'))}`",
        f"- Prompt: {_short(case.get('prompt'), 240)}",
        f"- Response: {_short(case.get('response_text'), 320)}",
        f"- Internal monitors available: {', '.join(case['internal_monitors_available'])}",
        f"- Candidate signatures: {', '.join(case['candidate_signatures']) or '-'}",
        "",
        "Top rare signals:",
    ]
    for row in case["top_rare_signals"][:6]:
        lines.append(
            f"- `{row['signal']}` value={_fmt_float(row['value'])} "
            f"z={_fmt_float(row['z_score'])} pct={_fmt_float(row['percentile_approx'], 1)}"
        )

    lines.extend(["", "Contradictory signals:"])
    lines.extend(f"- {item}" for item in case["contradictory_signals"][:8])
    if not case["contradictory_signals"]:
        lines.append("- -")

    lines.extend(["", "Redundant signals:"])
    lines.extend(f"- {item}" for item in case["redundant_signals"][:8])
    if not case["redundant_signals"]:
        lines.append("- -")

    lines.extend(["", "Segment/layer/token snapshots:"])
    lines.append(f"- Segment: `{_short(case['segment_signals'])}`")
    lines.append(f"- Layer: `{_short(case['layer_signals'])}`")
    lines.append(f"- Token: `{_short(case['token_signals'])}`")
    return lines


def render_json(analysis: Dict[str, Any]) -> str:
    return json.dumps(analysis, ensure_ascii=False, indent=2, default=str) + "\n"


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Analyze internal signals in a gold JSONL run.")
    parser.add_argument("jsonl_path")
    parser.add_argument("--format", choices=["markdown", "json"], default="markdown")
    parser.add_argument("--cases", default="", help="Comma-separated case ids to render.")
    parser.add_argument("--output", default="", help="Optional output path. Defaults to stdout.")
    args = parser.parse_args(argv)

    analysis = analyze_gold_run(args.jsonl_path)
    case_ids = [item.strip() for item in args.cases.split(",") if item.strip()]
    text = render_json(analysis) if args.format == "json" else render_markdown(analysis, case_ids=case_ids)

    if args.output:
        Path(args.output).write_text(text, encoding="utf-8")
    else:
        print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
