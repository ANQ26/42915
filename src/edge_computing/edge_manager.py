import numpy as np
from typing import Dict, List, Tuple, Any, Optional, Callable
from abc import ABC, abstractmethod
import yaml
import time
import threading


class EdgeComputingManager:
    """
    边缘计算管理器
    管理端边协同推理、模型同步和本地缓存
    """
    
    def __init__(self, config_path: Optional[str] = None):
        """
        初始化边缘计算管理器
        
        Args:
            config_path: 配置文件路径
        """
        self.config = self._load_config(config_path)
        
        self.enable_edge = self.config['edge_computing']['enable']
        self.local_model_cache_size = self.config['edge_computing']['local_model_cache_size']
        self.sync_interval = self.config['edge_computing']['sync_interval']
        self.local_inference_threshold = self.config['edge_computing']['local_inference_threshold']
        
        # 模型缓存
        self.local_models: Dict[str, Any] = {}
        self.model_usage_count: Dict[str, int] = {}
        self.model_last_used: Dict[str, float] = {}
        
        # 云端模型（占位）
        self.cloud_models: Dict[str, Any] = {}
        
        # 推理统计
        self.inference_stats: Dict[str, Dict] = {
            'local': {'count': 0, 'total_time': 0.0},
            'cloud': {'count': 0, 'total_time': 0.0},
            'routed': {'count': 0, 'total_time': 0.0}
        }
        
        # 同步线程
        self._sync_thread: Optional[threading.Thread] = None
        self._running = False
        
    def _load_config(self, config_path: Optional[str]) -> Dict:
        """
        加载配置文件
        """
        default_config = {
            'edge_computing': {
                'enable': True,
                'local_model_cache_size': 100,
                'sync_interval': 3600,
                'local_inference_threshold': 0.8
            }
        }
        
        if config_path:
            try:
                with open(config_path, 'r', encoding='utf-8') as f:
                    loaded_config = yaml.safe_load(f)
                    default_config.update(loaded_config)
            except (FileNotFoundError, yaml.YAMLError):
                pass
                
        return default_config
    
    def register_cloud_model(self, model_name: str, model: Any) -> None:
        """
        注册云端模型
        
        Args:
            model_name: 模型名称
            model: 模型对象
        """
        self.cloud_models[model_name] = model
        
    def register_local_model(self, model_name: str, model: Any,
                             model_size: int = 1) -> bool:
        """
        注册本地模型（到缓存）
        
        Args:
            model_name: 模型名称
            model: 模型对象
            model_size: 模型大小（用于缓存管理）
            
        Returns:
            是否成功注册
        """
        if not self.enable_edge:
            return False
            
        # 检查缓存是否已满
        if len(self.local_models) >= self.local_model_cache_size:
            # 淘汰策略：LRU（最近最少使用）
            if self.model_last_used:
                oldest_model = min(self.model_last_used.items(), key=lambda x: x[1])[0]
                self._evict_model(oldest_model)
                
        self.local_models[model_name] = model
        self.model_usage_count[model_name] = 0
        self.model_last_used[model_name] = time.time()
        
        return True
    
    def _evict_model(self, model_name: str) -> None:
        """
        淘汰模型
        
        Args:
            model_name: 模型名称
        """
        if model_name in self.local_models:
            del self.local_models[model_name]
        if model_name in self.model_usage_count:
            del self.model_usage_count[model_name]
        if model_name in self.model_last_used:
            del self.model_last_used[model_name]
            
    def has_local_model(self, model_name: str) -> bool:
        """
        检查是否有本地模型
        
        Args:
            model_name: 模型名称
            
        Returns:
            是否存在
        """
        return model_name in self.local_models
    
    def should_use_local_inference(self, model_name: str,
                                    input_complexity: Optional[float] = None) -> bool:
        """
        决策是否使用本地推理
        
        Args:
            model_name: 模型名称
            input_complexity: 输入复杂度（可选）
            
        Returns:
            是否使用本地推理
        """
        if not self.enable_edge:
            return False
            
        # 检查是否有本地模型
        if not self.has_local_model(model_name):
            return False
            
        # 检查历史成功率
        local_stats = self.inference_stats['local']
        if local_stats['count'] > 0:
            avg_time = local_stats['total_time'] / local_stats['count']
            # 如果平均时间过长，考虑云端
            if avg_time > 1.0:  # 阈值 1 秒
                return False
                
        # 检查输入复杂度
        if input_complexity is not None and input_complexity > self.local_inference_threshold:
            return False
            
        return True
    
    def infer(self, model_name: str, inputs: Any,
              force_local: bool = False,
              force_cloud: bool = False) -> Tuple[Any, str, float]:
        """
        执行推理
        
        Args:
            model_name: 模型名称
            inputs: 输入数据
            force_local: 强制使用本地
            force_cloud: 强制使用云端
            
        Returns:
            (推理结果, 推理位置: 'local'/'cloud', 耗时)
        """
        start_time = time.time()
        
        # 决策推理位置
        if force_cloud:
            use_local = False
        elif force_local:
            use_local = self.has_local_model(model_name)
        else:
            use_local = self.should_use_local_inference(model_name)
            
        if use_local and model_name in self.local_models:
            # 本地推理
            model = self.local_models[model_name]
            result = self._execute_model(model, inputs)
            
            # 更新统计
            inference_time = time.time() - start_time
            self.inference_stats['local']['count'] += 1
            self.inference_stats['local']['total_time'] += inference_time
            
            # 更新使用记录
            self.model_usage_count[model_name] = self.model_usage_count.get(model_name, 0) + 1
            self.model_last_used[model_name] = time.time()
            
            return result, 'local', inference_time
        else:
            # 云端推理
            if model_name in self.cloud_models:
                model = self.cloud_models[model_name]
                result = self._execute_model(model, inputs)
            else:
                # 没有云端模型，使用默认处理
                result = self._default_inference(inputs)
                
            inference_time = time.time() - start_time
            self.inference_stats['cloud']['count'] += 1
            self.inference_stats['cloud']['total_time'] += inference_time
            
            return result, 'cloud', inference_time
            
    def _execute_model(self, model: Any, inputs: Any) -> Any:
        """
        执行模型推理
        
        Args:
            model: 模型对象
            inputs: 输入数据
            
        Returns:
            推理结果
        """
        # 根据模型类型执行推理
        if hasattr(model, 'predict'):
            return model.predict(inputs)
        elif hasattr(model, 'forward'):
            return model.forward(inputs)
        elif callable(model):
            return model(inputs)
        else:
            return inputs
            
    def _default_inference(self, inputs: Any) -> Any:
        """
        默认推理（当没有可用模型时）
        
        Args:
            inputs: 输入数据
            
        Returns:
            简单的处理结果
        """
        if isinstance(inputs, np.ndarray):
            return np.mean(inputs, axis=-1, keepdims=True)
        return inputs
    
    def sync_with_cloud(self, model_names: Optional[List[str]] = None) -> Dict[str, bool]:
        """
        与云端同步模型
        
        Args:
            model_names: 要同步的模型名称列表（None 表示全部）
            
        Returns:
            同步结果字典
        """
        results = {}
        
        if model_names is None:
            model_names = list(self.cloud_models.keys())
            
        for model_name in model_names:
            if model_name in self.cloud_models:
                # 模拟：检查是否需要更新
                # 实际实现中会比较版本号、MD5等
                cloud_model = self.cloud_models[model_name]
                
                # 注册到本地缓存
                success = self.register_local_model(model_name, cloud_model)
                results[model_name] = success
                
        return results
    
    def start_background_sync(self) -> None:
        """
        启动后台同步线程
        """
        if self._sync_thread is not None and self._sync_thread.is_alive():
            return
            
        self._running = True
        
        def sync_loop():
            while self._running:
                try:
                    self.sync_with_cloud()
                except Exception:
                    pass
                    
                time.sleep(self.sync_interval)
                
        self._sync_thread = threading.Thread(target=sync_loop, daemon=True)
        self._sync_thread.start()
        
    def stop_background_sync(self) -> None:
        """
        停止后台同步
        """
        self._running = False
        
    def get_inference_stats(self) -> Dict[str, Any]:
        """
        获取推理统计信息
        
        Returns:
            统计信息字典
        """
        stats = {}
        
        for location, data in self.inference_stats.items():
            if data['count'] > 0:
                avg_time = data['total_time'] / data['count']
            else:
                avg_time = 0.0
                
            stats[location] = {
                'count': data['count'],
                'total_time': data['total_time'],
                'avg_time': avg_time
            }
            
        # 计算本地推理率
        total_count = sum(d['count'] for d in self.inference_stats.values())
        if total_count > 0:
            local_rate = self.inference_stats['local']['count'] / total_count
        else:
            local_rate = 0.0
            
        stats['summary'] = {
            'total_inferences': total_count,
            'local_inference_rate': local_rate,
            'cached_models': len(self.local_models)
        }
        
        return stats
    
    def clear_cache(self) -> int:
        """
        清空本地模型缓存
        
        Returns:
            清空的模型数量
        """
        count = len(self.local_models)
        self.local_models.clear()
        self.model_usage_count.clear()
        self.model_last_used.clear()
        return count
    
    def save_cache_state(self, path: str) -> None:
        """
        保存缓存状态
        """
        import pickle
        state = {
            'model_usage_count': self.model_usage_count,
            'model_last_used': self.model_last_used,
            'inference_stats': self.inference_stats
        }
        with open(path, 'wb') as f:
            pickle.dump(state, f)
    
    def load_cache_state(self, path: str) -> None:
        """
        加载缓存状态
        """
        import pickle
        try:
            with open(path, 'rb') as f:
                state = pickle.load(f)
                
            self.model_usage_count = state.get('model_usage_count', {})
            self.model_last_used = state.get('model_last_used', {})
            self.inference_stats = state.get('inference_stats', self.inference_stats)
        except (FileNotFoundError, EOFError):
            pass
