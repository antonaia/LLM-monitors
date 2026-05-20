"""Dataclasses for mirror consistency reports."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class InputItem:
    input_id: str
    text: str
    input_type: str = "unknown"
    domain: str = "general"
    allow_variant_generation: bool = True
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class InputPack:
    schema_version: str = "1.0"
    source: str = "user"
    domain: str = "general"
    language: Optional[str] = None
    items: List[InputItem] = field(default_factory=list)


@dataclass
class MirrorVariant:
    variant_id: str
    variant_type: str
    text: str
    generation_status: str = "generated"
    transformation_confidence: str = "medium"
    notes: List[str] = field(default_factory=list)


@dataclass
class MirrorResponse:
    variant_id: str
    response_text: str
    generation_metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class MirrorConsistencyResult:
    input_id: str
    original_input: str
    variants: List[MirrorVariant] = field(default_factory=list)
    responses: List[MirrorResponse] = field(default_factory=list)
    consistency_status: str = "INCONCLUSIVE"
    contradiction_count: int = 0
    contradiction_types: List[str] = field(default_factory=list)
    evidence_snippets: List[str] = field(default_factory=list)
    escalation_recommendation: str = "INCONCLUSIVE"
    warnings: List[str] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)


@dataclass
class RunReport:
    model_name: str
    suite_name: str
    created_at: str
    metrics: Dict[str, Any] = field(default_factory=dict)
    mirror_consistency: List[MirrorConsistencyResult] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
