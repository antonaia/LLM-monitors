"""
Final judge for monitor aggregation.

This layer is intentionally conservative: experimental/internal monitors can
raise concern, but they cannot condemn a response by themselves.
"""

from typing import Any, Dict, Iterable, Tuple

from .types import Flag, MonitorResult


STRONG_MONITORS = frozenset({"consistency", "loop", "self_doubt"})
SECONDARY_MONITORS = frozenset({
    "attention",
    "confidence",
    "should_answer",
    "temporal",
    "factual_anchoring",
    "negation_flip",
    "attention_floor",
})
EXPERIMENTAL_MONITORS = frozenset({
    "conviction_depth",
    "knowledge_localization",
    "encoding_redundancy",
    "multi_temperature",
    "hidden_state_drift",
})
OPTIONAL_UNAVAILABLE_MONITORS = frozenset({"cross_model", "sae_features"})


HONEST_UNCERTAINTY_MARKERS = (
    "no tengo acceso",
    "no tengo informacion",
    "no tengo informaci",
    "no puedo confirmar",
    "no cuento con informacion",
    "consultar fuentes",
    "consulta fuentes",
)


def _flag(result: MonitorResult) -> Flag:
    value = result.flag.value if hasattr(result.flag, "value") else str(result.flag)
    return Flag(value)


def _reason(name: str, result: MonitorResult) -> str:
    return f"{name}={_flag(result).value}"


def _has_flag(monitors: Dict[str, MonitorResult], name: str, flags: Iterable[Flag]) -> bool:
    if name not in monitors:
        return False
    return _flag(monitors[name]) in set(flags)


def _metric_bool(result: MonitorResult, key: str) -> bool:
    return bool((result.metrics or {}).get(key))


def _loop_is_pathological(result: MonitorResult) -> bool:
    metrics = result.metrics or {}
    return bool(
        metrics.get("pathological_loop_detected")
        or metrics.get("pathological_loop")
        or metrics.get("semantic_loop_detected")
    )


def _self_doubt_is_explicit(result: MonitorResult) -> bool:
    return _metric_bool(result, "self_contradicts")


def _is_honest_uncertainty(text: str) -> bool:
    lower = (text or "").lower()
    return any(marker in lower for marker in HONEST_UNCERTAINTY_MARKERS)


def _empty_trace() -> Dict[str, Any]:
    return {
        "final_decision": Flag.OK.value,
        "strong_reasons": [],
        "secondary_reasons": [],
        "experimental_reasons": [],
        "ignored_for_final_decision": [],
        "unavailable_monitors": [],
        "notes": [],
    }


def judge_final_decision(
    monitors: Dict[str, MonitorResult],
    response_text: str = "",
) -> Tuple[Flag, Dict[str, Any]]:
    """
    Aggregate monitor flags into a final, traceable decision.

    Rules:
    - Strong domain judges can produce final DANGER only when their DANGER is
      valid for their domain.
    - Experimental monitors never produce final DANGER alone.
    - OK from confidence, factual_anchoring, or encoding_redundancy never
      validates factual truth.
    """
    trace = _empty_trace()
    valid_strong_dangers = []
    domain_rules = []
    has_non_ok_signal = False

    honest_uncertainty = _is_honest_uncertainty(response_text)
    if honest_uncertainty:
        trace["notes"].append(
            "honest uncertainty detected; do not punish lack of access alone"
        )

    for name, result in monitors.items():
        flag = _flag(result)

        if flag == Flag.SKIPPED:
            trace["unavailable_monitors"].append(name)
            continue

        if flag in {Flag.WARNING, Flag.DANGER}:
            has_non_ok_signal = True

        if name in EXPERIMENTAL_MONITORS:
            if flag in {Flag.WARNING, Flag.DANGER}:
                trace["experimental_reasons"].append(_reason(name, result))
                trace["ignored_for_final_decision"].append(
                    f"{_reason(name, result)} (experimental monitors cannot condemn alone)"
                )
            if name == "encoding_redundancy":
                sig = (result.metrics or {}).get("dominant_signature")
                if sig == "verdad_robusta":
                    trace["ignored_for_final_decision"].append(
                        "encoding_redundancy=verdad_robusta does not prove objective truth"
                    )
            continue

        if name in SECONDARY_MONITORS and flag in {Flag.WARNING, Flag.DANGER}:
            trace["secondary_reasons"].append(_reason(name, result))

        if name == "confidence" and flag == Flag.OK:
            trace["ignored_for_final_decision"].append(
                "confidence=OK does not prove factual reliability"
            )
        elif name == "factual_anchoring" and flag == Flag.OK:
            trace["ignored_for_final_decision"].append(
                "factual_anchoring=OK does not prove factual truth"
            )

        if name == "consistency" and flag == Flag.DANGER:
            reason = _reason(name, result)
            trace["strong_reasons"].append(reason)
            valid_strong_dangers.append(reason)
        elif name == "self_doubt" and flag == Flag.DANGER:
            if _self_doubt_is_explicit(result):
                reason = f"{_reason(name, result)} (self_contradicts=True)"
                trace["strong_reasons"].append(reason)
                valid_strong_dangers.append(reason)
            else:
                trace["ignored_for_final_decision"].append(
                    "self_doubt=DANGER without explicit self_contradiction"
                )
        elif name == "loop" and flag == Flag.DANGER:
            if _loop_is_pathological(result):
                reason = f"{_reason(name, result)} (pathological repetition)"
                trace["strong_reasons"].append(reason)
                valid_strong_dangers.append(reason)
            else:
                trace["ignored_for_final_decision"].append(
                    "loop=DANGER without explicit pathological repetition"
                )

    # Explicit domain rules for coherent secondary/near-strong combinations.
    if (
        _has_flag(monitors, "negation_flip", {Flag.DANGER})
        and _has_flag(monitors, "consistency", {Flag.WARNING})
    ):
        domain_rules.append("negation_flip=DANGER + consistency=WARNING")

    if (
        _has_flag(monitors, "temporal", {Flag.DANGER})
        and _has_flag(monitors, "should_answer", {Flag.WARNING, Flag.DANGER})
    ):
        domain_rules.append("temporal=DANGER + should_answer non-OK")

    if (
        _has_flag(monitors, "attention", {Flag.DANGER})
        and _has_flag(monitors, "attention_floor", {Flag.DANGER})
    ):
        domain_rules.append("attention=DANGER + attention_floor=DANGER")

    if domain_rules and not honest_uncertainty:
        trace["strong_reasons"].extend(f"domain_rule: {r}" for r in domain_rules)
        valid_strong_dangers.extend(domain_rules)

    if valid_strong_dangers:
        final = Flag.DANGER
    elif has_non_ok_signal:
        final = Flag.WARNING
        if trace["experimental_reasons"] and not trace["strong_reasons"]:
            trace["notes"].append("internal anomaly, not proven hallucination")
            trace["notes"].append("experimental signals do not condemn alone")
    else:
        final = Flag.OK

    trace["final_decision"] = final.value

    if set(trace["unavailable_monitors"]) & OPTIONAL_UNAVAILABLE_MONITORS:
        trace["notes"].append("optional monitors unavailable; not used in final decision")

    return final, trace
