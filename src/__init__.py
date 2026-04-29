# 用户偏好小样本元学习推荐系统
# 版本: 2.0.0

__version__ = "2.0.0"
__author__ = "AI Assistant"

from .recommendation_system import IntegratedRecommendationSystem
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
    FeatureTransfer,
    TransferLearner
)

from .recommendation import (
    HybridRecommender,
    HybridClustering,
    KMeansClustering,
    UserClustering,
    ContentClustering,
    UserCF,
    ItemCF,
    MatrixFactorization
)

from .content_modeling import (
    ContentEncoder,
    ContentTypeEncoder,
    ContentTypeAttention,
    AdaptiveAttention,
    UnifiedFeatureSpace
)

from .edge_computing import (
    EdgeComputingManager,
    ModelCompressor,
    ModelLightweight,
    KnowledgeDistillation,
    Quantizer,
    QuantizedTensor,
    QuantizedModel,
    QuantizedInferenceEngine,
    LRUModelCache,
    LightweightInferenceFramework
)

from .privacy import (
    DifferentialPrivacy,
    PrivacyBudget,
    PrivateDataRelease,
    DataEncryptor,
    DataEncryption,
    SecureStorage,
    LocalDatabase,
    UserDataManager,
    LocalStorage
)

from .utils import (
    RecommendationLogger,
    get_logger,
    get_default_logger,
    init_default_logger,
    RecommendationSystemError,
    DataError,
    DataNotFoundError,
    DataValidationError,
    DataLoadingError,
    InsufficientDataError,
    ModelError,
    ModelNotInitializedError,
    ModelTrainingError,
    ModelInferenceError,
    ModelSaveError,
    ModelLoadError,
    ModelVersionError,
    RecommendationError,
    ColdStartError,
    NoCandidatesError,
    PrivacyError,
    PrivacyBudgetExhaustedError,
    EncryptionError,
    SecureStorageError,
    EdgeComputingError,
    ModelCompressionError,
    InferenceRouterError,
    CloudSyncError,
    ConfigError,
    ConfigNotFoundError,
    ConfigParseError,
    ConfigValidationError,
    handle_exception,
    StructuredDataGenerator,
    UserProfile,
    ContentItem,
    UserInteraction,
    generate_complete_dataset,
    CONTENT_TYPES_CONFIG,
    USER_PERSONA_TYPES
)

from .data import (
    StructuredDataGenerator as DataGenerator,
    UserProfile,
    ContentItem,
    UserInteraction,
    generate_complete_dataset
)

__all__ = [
    'IntegratedRecommendationSystem',
    'UserPreferenceModel',
    'PersonalizedRecommendationSystem',
    'MetaLearner',
    'MAML',
    'PrototypicalNetwork',
    'LatentEncoder',
    'VAEEncoder',
    'DomainAdapter',
    'FeatureTransfer',
    'TransferLearner',
    'HybridRecommender',
    'HybridClustering',
    'KMeansClustering',
    'UserClustering',
    'ContentClustering',
    'UserCF',
    'ItemCF',
    'MatrixFactorization',
    'ContentEncoder',
    'ContentTypeEncoder',
    'ContentTypeAttention',
    'AdaptiveAttention',
    'UnifiedFeatureSpace',
    'EdgeComputingManager',
    'ModelCompressor',
    'ModelLightweight',
    'KnowledgeDistillation',
    'Quantizer',
    'QuantizedTensor',
    'QuantizedModel',
    'QuantizedInferenceEngine',
    'LRUModelCache',
    'LightweightInferenceFramework',
    'DifferentialPrivacy',
    'PrivacyBudget',
    'PrivateDataRelease',
    'DataEncryptor',
    'DataEncryption',
    'SecureStorage',
    'LocalDatabase',
    'UserDataManager',
    'LocalStorage',
    'RecommendationLogger',
    'get_logger',
    'get_default_logger',
    'init_default_logger',
    'RecommendationSystemError',
    'DataError',
    'DataNotFoundError',
    'DataValidationError',
    'DataLoadingError',
    'InsufficientDataError',
    'ModelError',
    'ModelNotInitializedError',
    'ModelTrainingError',
    'ModelInferenceError',
    'ModelSaveError',
    'ModelLoadError',
    'ModelVersionError',
    'RecommendationError',
    'ColdStartError',
    'NoCandidatesError',
    'PrivacyError',
    'PrivacyBudgetExhaustedError',
    'EncryptionError',
    'SecureStorageError',
    'EdgeComputingError',
    'ModelCompressionError',
    'InferenceRouterError',
    'CloudSyncError',
    'ConfigError',
    'ConfigNotFoundError',
    'ConfigParseError',
    'ConfigValidationError',
    'handle_exception',
    'StructuredDataGenerator',
    'DataGenerator',
    'UserProfile',
    'ContentItem',
    'UserInteraction',
    'generate_complete_dataset',
    'CONTENT_TYPES_CONFIG',
    'USER_PERSONA_TYPES'
]
