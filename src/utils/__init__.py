# 工具模块
# 包含日志、异常处理、数据加载等功能

from .logger import (
    RecommendationLogger,
    get_logger,
    get_default_logger,
    init_default_logger
)

from .exceptions import (
    RecommendationSystemError,
    # 数据相关
    DataError,
    DataNotFoundError,
    DataValidationError,
    DataLoadingError,
    InsufficientDataError,
    # 模型相关
    ModelError,
    ModelNotInitializedError,
    ModelTrainingError,
    ModelInferenceError,
    ModelSaveError,
    ModelLoadError,
    ModelVersionError,
    # 推荐相关
    RecommendationError,
    ColdStartError,
    NoCandidatesError,
    # 隐私相关
    PrivacyError,
    PrivacyBudgetExhaustedError,
    EncryptionError,
    SecureStorageError,
    # 边缘计算相关
    EdgeComputingError,
    ModelCompressionError,
    InferenceRouterError,
    CloudSyncError,
    # 配置相关
    ConfigError,
    ConfigNotFoundError,
    ConfigParseError,
    ConfigValidationError,
    # 辅助函数
    handle_exception
)

from .data_generator import (
    StructuredDataGenerator,
    UserProfile,
    ContentItem,
    UserInteraction,
    generate_complete_dataset,
    CONTENT_TYPES_CONFIG,
    USER_PERSONA_TYPES
)

__all__ = [
    # 日志
    'RecommendationLogger',
    'get_logger',
    'get_default_logger',
    'init_default_logger',
    # 异常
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
    # 数据生成
    'StructuredDataGenerator',
    'UserProfile',
    'ContentItem',
    'UserInteraction',
    'generate_complete_dataset',
    'CONTENT_TYPES_CONFIG',
    'USER_PERSONA_TYPES'
]
