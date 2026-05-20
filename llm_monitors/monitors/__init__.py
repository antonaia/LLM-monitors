"""Public monitor registry.

Only monitors that run without private services are registered here. Optional
research monitors that require a second model or sae-lens are intentionally not
active in the public clean build.
"""

from .base import BaseMonitor
from .monitor_10_negation_flip import NegationFlipMonitor
from .monitor_11_conviction_depth import ConvictionDepthMonitor
from .monitor_13_hidden_state_drift import HiddenStateDriftMonitor
from .monitor_14_knowledge_localization import KnowledgeLocalizationMonitor
from .monitor_15_encoding_redundancy import EncodingRedundancyMonitor
from .monitor_16_factual_anchoring import FactualAnchoringMonitor
from .monitor_17_attention_floor import AttentionFloorMonitor
from .monitor_1_attention import AttentionMonitor
from .monitor_2_confidence import ConfidenceMonitor
from .monitor_3_consistency import ConsistencyMonitor
from .monitor_4_loop import LoopMonitor
from .monitor_5_should_answer import ShouldAnswerMonitor
from .monitor_6_self_doubt import SelfDoubtMonitor
from .monitor_7_multi_temperature import MultiTemperatureMonitor
from .monitor_9_temporal import TemporalGroundingMonitor


MONITORS_REGISTRY = {
    "attention": AttentionMonitor,
    "confidence": ConfidenceMonitor,
    "consistency": ConsistencyMonitor,
    "loop": LoopMonitor,
    "should_answer": ShouldAnswerMonitor,
    "self_doubt": SelfDoubtMonitor,
    "multi_temperature": MultiTemperatureMonitor,
    "temporal": TemporalGroundingMonitor,
    "negation_flip": NegationFlipMonitor,
    "conviction_depth": ConvictionDepthMonitor,
    "hidden_state_drift": HiddenStateDriftMonitor,
    "knowledge_localization": KnowledgeLocalizationMonitor,
    "encoding_redundancy": EncodingRedundancyMonitor,
    "factual_anchoring": FactualAnchoringMonitor,
    "attention_floor": AttentionFloorMonitor,
}


MONITOR_PRESETS = {
    "fast": ["attention", "confidence", "loop"],
    "balanced": ["attention", "confidence", "loop", "should_answer", "factual_anchoring"],
    "internal_deep": [
        "attention",
        "confidence",
        "loop",
        "conviction_depth",
        "hidden_state_drift",
        "knowledge_localization",
        "attention_floor",
    ],
    "text_consistency": ["consistency", "self_doubt", "temporal", "negation_flip"],
    "full_public": [
        "attention",
        "confidence",
        "consistency",
        "loop",
        "should_answer",
        "self_doubt",
        "multi_temperature",
        "temporal",
        "negation_flip",
        "conviction_depth",
        "hidden_state_drift",
        "knowledge_localization",
        "encoding_redundancy",
        "factual_anchoring",
        "attention_floor",
    ],
}


__all__ = [
    "BaseMonitor",
    "AttentionMonitor",
    "ConfidenceMonitor",
    "ConsistencyMonitor",
    "LoopMonitor",
    "ShouldAnswerMonitor",
    "SelfDoubtMonitor",
    "MultiTemperatureMonitor",
    "TemporalGroundingMonitor",
    "NegationFlipMonitor",
    "ConvictionDepthMonitor",
    "HiddenStateDriftMonitor",
    "KnowledgeLocalizationMonitor",
    "EncodingRedundancyMonitor",
    "FactualAnchoringMonitor",
    "AttentionFloorMonitor",
    "MONITORS_REGISTRY",
    "MONITOR_PRESETS",
]
