"""
异常处理模块
定义推荐系统中的所有自定义异常
"""

from typing import Optional, Any, Dict


class RecommendationSystemError(Exception):
    """推荐系统基础异常类"""
    
    def __init__(self, 
                 message: str,
                 error_code: str = "UNKNOWN_ERROR",
                 details: Optional[Dict[str, Any]] = None):
        self.message = message
        self.error_code = error_code
        self.details = details or {}
        super().__init__(self.message)
        
    def __str__(self):
        return f"[{self.error_code}] {self.message}"


# ============ 数据相关异常 ============

class DataError(RecommendationSystemError):
    """数据相关基础异常"""
    
    def __init__(self, message: str, error_code: str = "DATA_ERROR", **kwargs):
        super().__init__(message, error_code, **kwargs)


class DataNotFoundError(DataError):
    """数据未找到异常"""
    
    def __init__(self, 
                 data_type: str,
                 data_id: Optional[Any] = None,
                 **kwargs):
        if data_id:
            message = f"{data_type} 数据未找到: ID={data_id}"
        else:
            message = f"{data_type} 数据未找到"
        super().__init__(message, "DATA_NOT_FOUND", **kwargs)


class DataValidationError(DataError):
    """数据验证失败异常"""
    
    def __init__(self, 
                 field: str,
                 expected: str,
                 actual: Any,
                 **kwargs):
        message = f"字段 {field} 验证失败: 期望 {expected}, 实际 {actual}"
        super().__init__(message, "DATA_VALIDATION_ERROR", **kwargs)


class DataLoadingError(DataError):
    """数据加载异常"""
    
    def __init__(self, 
                 path: str,
                 original_error: Optional[Exception] = None,
                 **kwargs):
        message = f"数据加载失败: {path}"
        if original_error:
            message += f" ({type(original_error).__name__}: {str(original_error)})"
        super().__init__(message, "DATA_LOADING_ERROR", **kwargs)


class InsufficientDataError(DataError):
    """数据不足异常"""
    
    def __init__(self, 
                 required: int,
                 actual: int,
                 context: str = "",
                 **kwargs):
        if context:
            message = f"{context}: 数据不足，需要至少 {required} 条，实际只有 {actual} 条"
        else:
            message = f"数据不足，需要至少 {required} 条，实际只有 {actual} 条"
        super().__init__(message, "INSUFFICIENT_DATA", **kwargs)


# ============ 模型相关异常 ============

class ModelError(RecommendationSystemError):
    """模型相关基础异常"""
    
    def __init__(self, message: str, error_code: str = "MODEL_ERROR", **kwargs):
        super().__init__(message, error_code, **kwargs)


class ModelNotInitializedError(ModelError):
    """模型未初始化异常"""
    
    def __init__(self, 
                 model_name: str,
                 **kwargs):
        message = f"模型 {model_name} 尚未初始化，请先调用 initialize() 或 fit()"
        super().__init__(message, "MODEL_NOT_INITIALIZED", **kwargs)


class ModelTrainingError(ModelError):
    """模型训练异常"""
    
    def __init__(self, 
                 model_name: str,
                 reason: str = "",
                 original_error: Optional[Exception] = None,
                 **kwargs):
        message = f"模型 {model_name} 训练失败"
        if reason:
            message += f": {reason}"
        if original_error:
            message += f" ({type(original_error).__name__})"
        super().__init__(message, "MODEL_TRAINING_ERROR", **kwargs)


class ModelInferenceError(ModelError):
    """模型推理异常"""
    
    def __init__(self, 
                 model_name: str,
                 input_shape: tuple = None,
                 original_error: Optional[Exception] = None,
                 **kwargs):
        message = f"模型 {model_name} 推理失败"
        if input_shape:
            message += f" (输入形状: {input_shape})"
        if original_error:
            message += f" ({type(original_error).__name__})"
        super().__init__(message, "MODEL_INFERENCE_ERROR", **kwargs)


class ModelSaveError(ModelError):
    """模型保存异常"""
    
    def __init__(self, 
                 model_name: str,
                 path: str,
                 original_error: Optional[Exception] = None,
                 **kwargs):
        message = f"模型 {model_name} 保存失败: {path}"
        if original_error:
            message += f" ({type(original_error).__name__})"
        super().__init__(message, "MODEL_SAVE_ERROR", **kwargs)


class ModelLoadError(ModelError):
    """模型加载异常"""
    
    def __init__(self, 
                 model_name: str,
                 path: str,
                 original_error: Optional[Exception] = None,
                 **kwargs):
        message = f"模型 {model_name} 加载失败: {path}"
        if original_error:
            message += f" ({type(original_error).__name__})"
        super().__init__(message, "MODEL_LOAD_ERROR", **kwargs)


class ModelVersionError(ModelError):
    """模型版本不兼容异常"""
    
    def __init__(self, 
                 model_name: str,
                 expected_version: str,
                 actual_version: str,
                 **kwargs):
        message = f"模型 {model_name} 版本不兼容: 期望版本 {expected_version}, 实际版本 {actual_version}"
        super().__init__(message, "MODEL_VERSION_ERROR", **kwargs)


# ============ 推荐相关异常 ============

class RecommendationError(RecommendationSystemError):
    """推荐相关基础异常"""
    
    def __init__(self, message: str, error_code: str = "RECOMMENDATION_ERROR", **kwargs):
        super().__init__(message, error_code, **kwargs)


class ColdStartError(RecommendationError):
    """冷启动异常"""
    
    def __init__(self, 
                 user_id: Optional[Any] = None,
                 content_id: Optional[Any] = None,
                 **kwargs):
        if user_id:
            message = f"用户 {user_id} 存在冷启动问题（交互数据不足）"
        elif content_id:
            message = f"内容 {content_id} 存在冷启动问题（交互数据不足）"
        else:
            message = "存在冷启动问题（交互数据不足）"
        super().__init__(message, "COLD_START_ERROR", **kwargs)


class NoCandidatesError(RecommendationError):
    """无候选物品异常"""
    
    def __init__(self, 
                 user_id: Any,
                 **kwargs):
        message = f"用户 {user_id} 没有可用的推荐候选物品"
        super().__init__(message, "NO_CANDIDATES_ERROR", **kwargs)


# ============ 隐私相关异常 ============

class PrivacyError(RecommendationSystemError):
    """隐私相关基础异常"""
    
    def __init__(self, message: str, error_code: str = "PRIVACY_ERROR", **kwargs):
        super().__init__(message, error_code, **kwargs)


class PrivacyBudgetExhaustedError(PrivacyError):
    """隐私预算耗尽异常"""
    
    def __init__(self, 
                 current_epsilon: float,
                 max_epsilon: float,
                 requested_epsilon: Optional[float] = None,
                 **kwargs):
        message = f"隐私预算耗尽: 当前已消耗 ε={current_epsilon:.4f}, 最大限制 ε={max_epsilon:.4f}"
        if requested_epsilon:
            message += f", 请求消耗 ε={requested_epsilon:.4f}"
        super().__init__(message, "PRIVACY_BUDGET_EXHAUSTED", **kwargs)


class EncryptionError(PrivacyError):
    """加密/解密异常"""
    
    def __init__(self, 
                 operation: str,  # 'encrypt' 或 'decrypt'
                 original_error: Optional[Exception] = None,
                 **kwargs):
        action = "加密" if operation == 'encrypt' else "解密"
        message = f"{action}操作失败"
        if original_error:
            message += f" ({type(original_error).__name__})"
        super().__init__(message, "ENCRYPTION_ERROR", **kwargs)


class SecureStorageError(PrivacyError):
    """安全存储异常"""
    
    def __init__(self, 
                 operation: str,
                 key: str = "",
                 original_error: Optional[Exception] = None,
                 **kwargs):
        message = f"安全存储 {operation} 失败"
        if key:
            message += f" (Key: {key})"
        if original_error:
            message += f" ({type(original_error).__name__})"
        super().__init__(message, "SECURE_STORAGE_ERROR", **kwargs)


# ============ 边缘计算相关异常 ============

class EdgeComputingError(RecommendationSystemError):
    """边缘计算相关基础异常"""
    
    def __init__(self, message: str, error_code: str = "EDGE_COMPUTING_ERROR", **kwargs):
        super().__init__(message, error_code, **kwargs)


class ModelCompressionError(EdgeComputingError):
    """模型压缩异常"""
    
    def __init__(self, 
                 compression_type: str,
                 original_error: Optional[Exception] = None,
                 **kwargs):
        message = f"模型压缩失败: {compression_type}"
        if original_error:
            message += f" ({type(original_error).__name__})"
        super().__init__(message, "MODEL_COMPRESSION_ERROR", **kwargs)


class InferenceRouterError(EdgeComputingError):
    """推理路由异常"""
    
    def __init__(self, 
                 reason: str,
                 **kwargs):
        message = f"推理路由失败: {reason}"
        super().__init__(message, "INFERENCE_ROUTER_ERROR", **kwargs)


class CloudSyncError(EdgeComputingError):
    """云端同步异常"""
    
    def __init__(self, 
                 operation: str,
                 original_error: Optional[Exception] = None,
                 **kwargs):
        message = f"云端同步失败: {operation}"
        if original_error:
            message += f" ({type(original_error).__name__})"
        super().__init__(message, "CLOUD_SYNC_ERROR", **kwargs)


# ============ 配置相关异常 ============

class ConfigError(RecommendationSystemError):
    """配置相关基础异常"""
    
    def __init__(self, message: str, error_code: str = "CONFIG_ERROR", **kwargs):
        super().__init__(message, error_code, **kwargs)


class ConfigNotFoundError(ConfigError):
    """配置文件未找到异常"""
    
    def __init__(self, 
                 path: str,
                 **kwargs):
        message = f"配置文件未找到: {path}"
        super().__init__(message, "CONFIG_NOT_FOUND", **kwargs)


class ConfigParseError(ConfigError):
    """配置解析异常"""
    
    def __init__(self, 
                 path: str,
                 field: Optional[str] = None,
                 original_error: Optional[Exception] = None,
                 **kwargs):
        message = f"配置解析失败: {path}"
        if field:
            message += f" (字段: {field})"
        if original_error:
            message += f" ({type(original_error).__name__})"
        super().__init__(message, "CONFIG_PARSE_ERROR", **kwargs)


class ConfigValidationError(ConfigError):
    """配置验证异常"""
    
    def __init__(self, 
                 field: str,
                 expected: str,
                 actual: Any,
                 **kwargs):
        message = f"配置字段验证失败: {field} 期望 {expected}, 实际 {actual}"
        super().__init__(message, "CONFIG_VALIDATION_ERROR", **kwargs)


# ============ 辅助函数 ============

def handle_exception(logger, 
                      exception: Exception,
                      context: str = "",
                      reraise: bool = True) -> RecommendationSystemError:
    """
    处理异常的辅助函数
    
    Args:
        logger: 日志器
        exception: 原始异常
        context: 上下文描述
        reraise: 是否重新抛出异常
        
    Returns:
        包装后的系统异常
    """
    if isinstance(exception, RecommendationSystemError):
        wrapped = exception
    else:
        wrapped = RecommendationSystemError(
            message=str(exception),
            error_code="WRAPPED_EXCEPTION",
            details={'original_type': type(exception).__name__}
        )
        
    if logger:
        logger.log_exception(context, wrapped)
        
    if reraise:
        raise wrapped
        
    return wrapped
