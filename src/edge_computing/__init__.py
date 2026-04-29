# 端边协同轻量化推理模块
# 包含模型轻量化、边缘推理、端云协同等功能

from .edge_manager import EdgeComputingManager
from .model_lightweight import ModelCompressor, KnowledgeDistillation
from .lightweight_inference import (
    Quantizer,
    QuantizedTensor,
    QuantizedModel,
    QuantizedInferenceEngine,
    LRUModelCache,
    LightweightInferenceFramework
)

ModelLightweight = ModelCompressor

__all__ = [
    'EdgeComputingManager',
    'ModelCompressor',
    'ModelLightweight',
    'KnowledgeDistillation',
    'Quantizer',
    'QuantizedTensor',
    'QuantizedModel',
    'QuantizedInferenceEngine',
    'LRUModelCache',
    'LightweightInferenceFramework'
]
