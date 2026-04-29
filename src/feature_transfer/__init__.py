# 特征自适应迁移与隐空间表征重构模块
# 包含特征迁移、领域适应、隐空间编码等功能

from .transfer_learning import FeatureTransfer
from .domain_adaptation import DomainAdapter
from .latent_encoder import LatentEncoder, VAEEncoder

TransferLearner = FeatureTransfer

__all__ = [
    'FeatureTransfer',
    'TransferLearner',
    'DomainAdapter',
    'LatentEncoder',
    'VAEEncoder'
]
