# 用户偏好小样本元学习推荐系统
# 版本: 1.0.0

__version__ = "1.0.0"
__author__ = "AI Assistant"

from .system_controller import (
    UserPreferenceModel,
    PersonalizedRecommendationSystem
)

from .meta_learning import (
    MetaLearner,
    MAML,
    PrototypicalNetwork
)

from .feature_transfer import (
    LatentEncoder,
    VAEEncoder,
    DomainAdapter,
    TransferLearner
)

from .recommendation import (
    HybridRecommender,
    HybridClustering,
    KMeansClustering,
    UserClustering,
    ContentClustering
)

from .content_modeling import (
    ContentEncoder,
    ContentTypeEncoder,
    CONTENT_TYPES
)

from .edge_computing import (
    EdgeComputingManager,
    ModelLightweight
)

from .privacy import (
    DifferentialPrivacy,
    PrivacyBudget,
    PrivateDataRelease,
    DataEncryption,
    LocalStorage
)

__all__ = [
    'UserPreferenceModel',
    'PersonalizedRecommendationSystem',
    'MetaLearner',
    'MAML',
    'PrototypicalNetwork',
    'LatentEncoder',
    'VAEEncoder',
    'DomainAdapter',
    'TransferLearner',
    'HybridRecommender',
    'HybridClustering',
    'KMeansClustering',
    'UserClustering',
    'ContentClustering',
    'ContentEncoder',
    'ContentTypeEncoder',
    'CONTENT_TYPES',
    'EdgeComputingManager',
    'ModelLightweight',
    'DifferentialPrivacy',
    'PrivacyBudget',
    'PrivateDataRelease',
    'DataEncryption',
    'LocalStorage'
]
