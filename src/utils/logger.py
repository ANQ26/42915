"""
日志系统
提供统一的日志记录接口
"""

import logging
import sys
import os
from datetime import datetime
from typing import Optional, Dict, Any
from pathlib import Path


class LogFormatter(logging.Formatter):
    """自定义日志格式化器"""
    
    COLORS = {
        'DEBUG': '\033[94m',      # 蓝色
        'INFO': '\033[92m',       # 绿色
        'WARNING': '\033[93m',    # 黄色
        'ERROR': '\033[91m',      # 红色
        'CRITICAL': '\033[95m',   # 紫色
        'RESET': '\033[0m'
    }
    
    def __init__(self, use_colors: bool = True):
        super().__init__(
            '%(asctime)s | %(levelname)-8s | %(name)s | %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        self.use_colors = use_colors
        
    def format(self, record):
        formatted = super().format(record)
        
        if self.use_colors and sys.stdout.isatty():
            levelname = record.levelname
            if levelname in self.COLORS:
                color = self.COLORS[levelname]
                reset = self.COLORS['RESET']
                formatted = formatted.replace(
                    f'{levelname:<8s}',
                    f'{color}{levelname:<8s}{reset}'
                )
                
        return formatted


class RecommendationLogger:
    """
    推荐系统日志器
    提供统一的日志记录接口
    """
    
    _instances: Dict[str, 'RecommendationLogger'] = {}
    
    def __new__(cls, name: str = 'RecommendationSystem', **kwargs):
        """单例模式"""
        if name not in cls._instances:
            instance = super().__new__(cls)
            cls._instances[name] = instance
            instance._initialized = False
        return cls._instances[name]
    
    def __init__(self,
                 name: str = 'RecommendationSystem',
                 log_level: str = 'INFO',
                 log_dir: Optional[str] = None,
                 log_to_file: bool = True,
                 log_to_console: bool = True,
                 use_colors: bool = True):
        """
        初始化日志器
        
        Args:
            name: 日志器名称
            log_level: 日志级别
            log_dir: 日志目录（可选）
            log_to_file: 是否输出到文件
            log_to_console: 是否输出到控制台
            use_colors: 是否使用颜色
        """
        if self._initialized:
            return
            
        self.name = name
        self.log_level = self._parse_log_level(log_level)
        self.log_dir = log_dir
        self.log_to_file = log_to_file
        self.log_to_console = log_to_console
        
        self._logger = logging.getLogger(name)
        self._logger.setLevel(self.log_level)
        self._logger.handlers.clear()
        
        self._setup_handlers(use_colors)
        
        self._initialized = True
        
    def _parse_log_level(self, level_str: str) -> int:
        """解析日志级别字符串"""
        level_map = {
            'DEBUG': logging.DEBUG,
            'INFO': logging.INFO,
            'WARNING': logging.WARNING,
            'WARN': logging.WARNING,
            'ERROR': logging.ERROR,
            'CRITICAL': logging.CRITICAL
        }
        return level_map.get(level_str.upper(), logging.INFO)
    
    def _setup_handlers(self, use_colors: bool):
        """设置日志处理器"""
        formatter = LogFormatter(use_colors=use_colors)
        
        if self.log_to_console:
            console_handler = logging.StreamHandler(sys.stdout)
            console_handler.setLevel(self.log_level)
            console_handler.setFormatter(formatter)
            self._logger.addHandler(console_handler)
            
        if self.log_to_file and self.log_dir:
            self._setup_file_handler()
            
    def _setup_file_handler(self):
        """设置文件日志处理器"""
        try:
            log_path = Path(self.log_dir)
            log_path.mkdir(parents=True, exist_ok=True)
            
            timestamp = datetime.now().strftime('%Y%m%d')
            log_file = log_path / f'{self.name}_{timestamp}.log'
            
            file_handler = logging.FileHandler(log_file, encoding='utf-8')
            file_handler.setLevel(self.log_level)
            
            formatter = logging.Formatter(
                '%(asctime)s | %(levelname)-8s | %(name)s | %(message)s',
                datefmt='%Y-%m-%d %H:%M:%S'
            )
            file_handler.setFormatter(formatter)
            
            self._logger.addHandler(file_handler)
            
        except Exception as e:
            print(f"警告: 无法创建文件日志处理器: {e}")
    
    def debug(self, message: str, *args, **kwargs):
        """记录调试日志"""
        self._logger.debug(message, *args, **kwargs)
        
    def info(self, message: str, *args, **kwargs):
        """记录信息日志"""
        self._logger.info(message, *args, **kwargs)
        
    def warning(self, message: str, *args, **kwargs):
        """记录警告日志"""
        self._logger.warning(message, *args, **kwargs)
        
    def error(self, message: str, *args, exc_info: bool = False, **kwargs):
        """记录错误日志"""
        self._logger.error(message, *args, exc_info=exc_info, **kwargs)
        
    def critical(self, message: str, *args, exc_info: bool = True, **kwargs):
        """记录严重错误日志"""
        self._logger.critical(message, *args, exc_info=exc_info, **kwargs)
        
    def log_model_metrics(self, model_name: str, metrics: Dict[str, float]):
        """记录模型指标"""
        metrics_str = ', '.join([f'{k}={v:.4f}' for k, v in metrics.items()])
        self.info(f"[模型指标] {model_name}: {metrics_str}")
        
    def log_recommendation(self, user_id: str, n_recommendations: int, 
                           duration_ms: float):
        """记录推荐事件"""
        self.info(f"[推荐] 用户={user_id}, 推荐数={n_recommendations}, 耗时={duration_ms:.2f}ms")
        
    def log_interaction(self, user_id: str, content_id: str, 
                        interaction_type: str, rating: Optional[float] = None):
        """记录用户交互"""
        rating_str = f", 评分={rating:.3f}" if rating is not None else ""
        self.debug(f"[交互] 用户={user_id}, 内容={content_id}, 类型={interaction_type}{rating_str}")
        
    def log_exception(self, context: str, exception: Exception):
        """记录异常"""
        self.error(f"[异常] {context}: {type(exception).__name__}: {str(exception)}", 
                   exc_info=True)
        
    def log_model_save(self, model_name: str, path: str):
        """记录模型保存"""
        self.info(f"[模型保存] {model_name} -> {path}")
        
    def log_model_load(self, model_name: str, path: str):
        """记录模型加载"""
        self.info(f"[模型加载] {model_name} <- {path}")
        
    def log_privacy_event(self, event_type: str, details: str):
        """记录隐私事件"""
        self.debug(f"[隐私保护] {event_type}: {details}")
        
    def set_level(self, level: str):
        """设置日志级别"""
        self.log_level = self._parse_log_level(level)
        self._logger.setLevel(self.log_level)


def get_logger(name: str = 'RecommendationSystem', **kwargs) -> RecommendationLogger:
    """
    获取日志器实例
    
    Args:
        name: 日志器名称
        **kwargs: 其他参数
        
    Returns:
        日志器实例
    """
    return RecommendationLogger(name, **kwargs)


# 默认日志器
_default_logger: Optional[RecommendationLogger] = None


def init_default_logger(**kwargs):
    """初始化默认日志器"""
    global _default_logger
    _default_logger = get_logger(**kwargs)


def get_default_logger() -> RecommendationLogger:
    """获取默认日志器"""
    global _default_logger
    if _default_logger is None:
        _default_logger = get_logger()
    return _default_logger
