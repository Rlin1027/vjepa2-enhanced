"""
VJEPA2 Enhanced - Architecture Analysis, Config Library & Performance Estimation

Enhanced version of V-JEPA 2 (self-supervised video learning from Meta)
Original: https://github.com/facebookresearch/vjepa2

Modules:
    - analysis: ViT architecture analysis, FLOPs estimation, token analysis
    - configs: Predefined ViT configs, video config builder, masking analysis
    - benchmark: Memory estimation, throughput prediction, video processing cost
"""

__version__ = "1.0.0"

from .analysis import (
    ViTConfig,
    ViTParameterCounter,
    ViTFLOPsEstimator,
    TokenAnalyzer,
    ArchitectureComparator,
)
from .configs import (
    ModelZoo,
    VideoConfigBuilder,
    MaskingConfigAnalyzer,
    ConfigComparator,
)
from .benchmark import (
    MemoryEstimator,
    ThroughputEstimator,
    VideoCostAnalyzer,
    ScalingAnalyzer,
)
