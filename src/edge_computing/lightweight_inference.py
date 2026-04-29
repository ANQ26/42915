"""
轻量化推理引擎
实现模型压缩、量化推理、本地缓存等功能
"""

import numpy as np
from typing import Dict, List, Tuple, Any, Optional, Callable
from dataclasses import dataclass, field
from datetime import datetime
import copy
import time
from collections import OrderedDict
import json
import os
import pickle


@dataclass
class QuantizedTensor:
    """量化张量"""
    quantized_data: np.ndarray
    scale: float
    zero_point: int
    original_dtype: Any
    original_shape: Tuple
    quantized_dtype: Any = np.int8
    
    def dequantize(self) -> np.ndarray:
        """反量化"""
        return (self.quantized_data.astype(np.float32) - self.zero_point) * self.scale


@dataclass
class QuantizedModel:
    """量化模型"""
    model_id: str
    original_model_name: str
    weights: Dict[str, QuantizedTensor]
    biases: Dict[str, np.ndarray]
    quantization_params: Dict[str, Dict]
    quantized_at: datetime = field(default_factory=datetime.now)
    is_compressed: bool = False
    compression_ratio: float = 1.0
    

class Quantizer:
    """
    模型量化器
    支持 INT8、FP16 量化
    """
    
    def __init__(self):
        """初始化量化器"""
        self.quantization_stats: Dict[str, Any] = {}
        
    def quantize_tensor_int8(self, 
                              tensor: np.ndarray,
                              method: str = 'symmetric') -> QuantizedTensor:
        """
        INT8 量化
        
        Args:
            tensor: 原始张量
            method: 量化方法 ('symmetric', 'asymmetric')
            
        Returns:
            量化后的张量
        """
        if method == 'symmetric':
            abs_max = np.max(np.abs(tensor))
            
            if abs_max == 0:
                scale = 1.0
                zero_point = 0
            else:
                scale = abs_max / 127.0
                zero_point = 0
                
        else:
            min_val = np.min(tensor)
            max_val = np.max(tensor)
            
            if max_val == min_val:
                scale = 1.0
                zero_point = 0
            else:
                scale = (max_val - min_val) / 255.0
                zero_point = int(round(-min_val / scale))
                zero_point = max(0, min(255, zero_point))
                
        quantized = np.round(tensor / scale + zero_point)
        quantized = np.clip(quantized, -128 if method == 'symmetric' else 0, 127)
        quantized = quantized.astype(np.int8)
        
        return QuantizedTensor(
            quantized_data=quantized,
            scale=scale,
            zero_point=zero_point,
            original_dtype=tensor.dtype,
            original_shape=tensor.shape,
            quantized_dtype=np.int8
        )
        
    def quantize_weights_int8(self, 
                                weights: Dict[str, np.ndarray],
                                biases: Optional[Dict[str, np.ndarray]] = None,
                                method: str = 'symmetric') -> Tuple[Dict[str, QuantizedTensor], Dict, Dict]:
        """
        量化所有权重
        
        Args:
            weights: 权重字典
            biases: 偏置字典
            method: 量化方法
            
        Returns:
            (量化权重, 量化参数, 统计信息)
        """
        quantized_weights = {}
        quantization_params = {}
        stats = {}
        
        original_params = 0
        quantized_params = 0
        
        for layer_name, weight_matrix in weights.items():
            quantized = self.quantize_tensor_int8(weight_matrix, method)
            quantized_weights[layer_name] = quantized
            
            quantization_params[layer_name] = {
                'scale': quantized.scale,
                'zero_point': quantized.zero_point,
                'method': method,
                'original_shape': weight_matrix.shape
            }
            
            original_params += weight_matrix.size * weight_matrix.itemsize
            quantized_params += quantized.quantized_data.size * quantized.quantized_data.itemsize
            
        compression_ratio = original_params / quantized_params if quantized_params > 0 else 1.0
        
        stats = {
            'original_bytes': original_params,
            'quantized_bytes': quantized_params,
            'compression_ratio': compression_ratio,
            'n_layers': len(quantized_weights)
        }
        
        return quantized_weights, quantization_params, stats
    
    def quantize_model(self,
                        model_weights: Dict[str, np.ndarray],
                        model_biases: Dict[str, np.ndarray],
                        model_id: str,
                        model_name: str = "Unknown",
                        method: str = 'symmetric') -> QuantizedModel:
        """
        量化整个模型
        
        Args:
            model_weights: 模型权重
            model_biases: 模型偏置
            model_id: 模型ID
            model_name: 模型名称
            method: 量化方法
            
        Returns:
            量化模型
        """
        quantized_weights, quant_params, stats = self.quantize_weights_int8(
            model_weights, model_biases, method
        )
        
        quantized_model = QuantizedModel(
            model_id=model_id,
            original_model_name=model_name,
            weights=quantized_weights,
            biases=model_biases.copy() if model_biases else {},
            quantization_params=quant_params,
            is_compressed=True,
            compression_ratio=stats['compression_ratio']
        )
        
        self.quantization_stats[model_id] = stats
        
        return quantized_model


class QuantizedInferenceEngine:
    """
    量化推理引擎
    高效执行量化模型的推理
    """
    
    def __init__(self):
        """初始化推理引擎"""
        self.loaded_models: Dict[str, QuantizedModel] = {}
        self.inference_stats: Dict[str, List[Dict]] = {}
        
    def load_model(self, quantized_model: QuantizedModel) -> None:
        """
        加载量化模型
        
        Args:
            quantized_model: 量化模型
        """
        self.loaded_models[quantized_model.model_id] = quantized_model
        
    def forward_int8(self,
                      model_id: str,
                      x: np.ndarray,
                      activation: str = 'sigmoid') -> np.ndarray:
        """
        INT8 推理
        
        Args:
            model_id: 模型ID
            x: 输入张量
            activation: 激活函数
            
        Returns:
            推理结果
        """
        if model_id not in self.loaded_models:
            raise ValueError(f"模型 {model_id} 未加载")
            
        model = self.loaded_models[model_id]
        
        result = x.astype(np.float32)
        
        layer_names = sorted(model.weights.keys())
        
        for i, layer_name in enumerate(layer_names):
            quantized_weight = model.weights[layer_name]
            
            weight_dequantized = quantized_weight.dequantize()
            
            bias = model.biases.get(layer_name, np.zeros((weight_dequantized.shape[1],)))
            
            result = np.dot(result, weight_dequantized) + bias
            
            if i < len(layer_names) - 1:
                if activation == 'relu':
                    result = np.maximum(result, 0)
                elif activation == 'leaky_relu':
                    result = np.maximum(result, 0.01 * result)
                    
        if activation == 'sigmoid':
            result = 1.0 / (1.0 + np.exp(-np.clip(result, -10, 10)))
        elif activation == 'tanh':
            result = np.tanh(result)
            
        return result
    
    def infer(self,
              model_id: str,
              x: np.ndarray,
              activation: str = 'sigmoid',
              profile: bool = True) -> Tuple[np.ndarray, Dict]:
        """
        执行推理
        
        Args:
            model_id: 模型ID
            x: 输入
            activation: 激活函数
            profile: 是否统计性能
            
        Returns:
            (推理结果, 性能统计)
        """
        start_time = time.perf_counter()
        
        result = self.forward_int8(model_id, x, activation)
        
        inference_time = time.perf_counter() - start_time
        
        stats = {
            'model_id': model_id,
            'inference_time_ms': inference_time * 1000,
            'input_shape': x.shape,
            'output_shape': result.shape,
            'timestamp': datetime.now().isoformat()
        }
        
        if model_id not in self.inference_stats:
            self.inference_stats[model_id] = []
        self.inference_stats[model_id].append(stats)
        
        return result, stats
    
    def get_model_stats(self, model_id: str) -> Dict:
        """
        获取模型推理统计
        
        Args:
            model_id: 模型ID
            
        Returns:
            统计信息
        """
        if model_id not in self.inference_stats:
            return {}
            
        stats_list = self.inference_stats[model_id]
        
        if not stats_list:
            return {}
            
        times = [s['inference_time_ms'] for s in stats_list]
        
        return {
            'n_inferences': len(stats_list),
            'avg_time_ms': np.mean(times),
            'min_time_ms': np.min(times),
            'max_time_ms': np.max(times),
            'std_time_ms': np.std(times),
            'model_info': {
                'id': model_id,
                'is_quantized': model_id in self.loaded_models
            }
        }


class LRUModelCache:
    """
    LRU 模型缓存
    管理本地模型缓存
    """
    
    def __init__(self, max_size: int = 10, max_memory_mb: float = 500.0):
        """
        初始化缓存
        
        Args:
            max_size: 最大缓存数量
            max_memory_mb: 最大内存占用 (MB)
        """
        self.max_size = max_size
        self.max_memory_mb = max_memory_mb
        
        self.cache: OrderedDict = OrderedDict()
        self.cache_metadata: Dict[str, Dict] = {}
        self.current_memory_mb = 0.0
        
    def _estimate_memory(self, model: Any) -> float:
        """
        估算模型内存占用
        
        Args:
            model: 模型对象
            
        Returns:
            估算的内存占用 (MB)
        """
        memory_mb = 0.0
        
        if isinstance(model, QuantizedModel):
            for layer_name, qt in model.weights.items():
                memory_mb += qt.quantized_data.nbytes / (1024 * 1024)
            for layer_name, bias in model.biases.items():
                memory_mb += bias.nbytes / (1024 * 1024)
                
        elif isinstance(model, dict):
            for key, value in model.items():
                if isinstance(value, np.ndarray):
                    memory_mb += value.nbytes / (1024 * 1024)
                    
        return max(0.1, memory_mb)
        
    def put(self, model_id: str, model: Any, metadata: Optional[Dict] = None) -> bool:
        """
        放入缓存
        
        Args:
            model_id: 模型ID
            model: 模型对象
            metadata: 元数据
            
        Returns:
            是否成功放入
        """
        model_memory = self._estimate_memory(model)
        
        if model_memory > self.max_memory_mb:
            return False
            
        if model_id in self.cache:
            del self.cache[model_id]
            self.current_memory_mb -= self._estimate_memory(self.cache_metadata[model_id]['model'])
            
        while (len(self.cache) >= self.max_size or 
               self.current_memory_mb + model_memory > self.max_memory_mb):
            if not self.cache:
                break
                
            evicted_id, evicted_model = self.cache.popitem(last=False)
            evicted_memory = self.cache_metadata[evicted_id]['memory_mb']
            self.current_memory_mb -= evicted_memory
            del self.cache_metadata[evicted_id]
            
        self.cache[model_id] = model
        self.cache.move_to_end(model_id)
        
        self.cache_metadata[model_id] = {
            'model_id': model_id,
            'model': model,
            'memory_mb': model_memory,
            'added_at': datetime.now().isoformat(),
            'access_count': 0,
            'custom_metadata': metadata or {}
        }
        
        self.current_memory_mb += model_memory
        
        return True
        
    def get(self, model_id: str) -> Optional[Any]:
        """
        从缓存获取模型
        
        Args:
            model_id: 模型ID
            
        Returns:
            模型对象或 None
        """
        if model_id not in self.cache:
            return None
            
        model = self.cache[model_id]
        self.cache.move_to_end(model_id)
        
        if model_id in self.cache_metadata:
            self.cache_metadata[model_id]['access_count'] += 1
            
        return model
        
    def remove(self, model_id: str) -> bool:
        """
        从缓存移除模型
        
        Args:
            model_id: 模型ID
            
        Returns:
            是否成功移除
        """
        if model_id not in self.cache:
            return False
            
        if model_id in self.cache_metadata:
            self.current_memory_mb -= self.cache_metadata[model_id]['memory_mb']
            del self.cache_metadata[model_id]
            
        del self.cache[model_id]
        
        return True
        
    def clear(self) -> None:
        """清空缓存"""
        self.cache.clear()
        self.cache_metadata.clear()
        self.current_memory_mb = 0.0
        
    def get_stats(self) -> Dict:
        """
        获取缓存统计
        
        Returns:
            统计信息
        """
        return {
            'max_size': self.max_size,
            'max_memory_mb': self.max_memory_mb,
            'current_size': len(self.cache),
            'current_memory_mb': self.current_memory_mb,
            'memory_utilization': self.current_memory_mb / self.max_memory_mb if self.max_memory_mb > 0 else 0,
            'cached_models': list(self.cache.keys()),
            'model_stats': {
                mid: {
                    'memory_mb': meta['memory_mb'],
                    'access_count': meta['access_count'],
                    'added_at': meta['added_at']
                }
                for mid, meta in self.cache_metadata.items()
            }
        }


class LightweightInferenceFramework:
    """
    轻量化推理框架
    整合量化、缓存、推理功能
    """
    
    def __init__(self,
                 cache_max_size: int = 10,
                 cache_max_memory_mb: float = 500.0):
        """
        初始化轻量化推理框架
        
        Args:
            cache_max_size: 缓存最大模型数
            cache_max_memory_mb: 缓存最大内存
        """
        self.quantizer = Quantizer()
        self.inference_engine = QuantizedInferenceEngine()
        self.model_cache = LRUModelCache(cache_max_size, cache_max_memory_mb)
        
        self.framework_stats: Dict[str, Any] = {
            'models_quantized': 0,
            'total_inferences': 0,
            'cache_hits': 0,
            'cache_misses': 0
        }
        
    def quantize_and_cache(self,
                            model_weights: Dict[str, np.ndarray],
                            model_biases: Dict[str, np.ndarray],
                            model_id: str,
                            model_name: str = "Model",
                            method: str = 'symmetric') -> QuantizedModel:
        """
        量化模型并缓存
        
        Args:
            model_weights: 模型权重
            model_biases: 模型偏置
            model_id: 模型ID
            model_name: 模型名称
            method: 量化方法
            
        Returns:
            量化模型
        """
        quantized_model = self.quantizer.quantize_model(
            model_weights, model_biases, model_id, model_name, method
        )
        
        self.model_cache.put(model_id, quantized_model)
        
        self.inference_engine.load_model(quantized_model)
        
        self.framework_stats['models_quantized'] += 1
        
        return quantized_model
        
    def infer_with_cache(self,
                          model_id: str,
                          x: np.ndarray,
                          activation: str = 'sigmoid',
                          load_from_cache: bool = True) -> Tuple[np.ndarray, Dict]:
        """
        带缓存的推理
        
        Args:
            model_id: 模型ID
            x: 输入
            activation: 激活函数
            load_from_cache: 是否从缓存加载
            
        Returns:
            (推理结果, 统计信息)
        """
        model = None
        
        if load_from_cache:
            model = self.model_cache.get(model_id)
            
        if model is None:
            self.framework_stats['cache_misses'] += 1
            raise ValueError(f"模型 {model_id} 不在缓存中，需要先量化并缓存")
        else:
            self.framework_stats['cache_hits'] += 1
            
        result, stats = self.inference_engine.infer(model_id, x, activation)
        
        self.framework_stats['total_inferences'] += 1
        
        return result, stats
    
    def get_framework_stats(self) -> Dict:
        """
        获取框架统计
        
        Returns:
            统计信息
        """
        cache_stats = self.model_cache.get_stats()
        
        inference_summary = {}
        for model_id in self.inference_engine.inference_stats:
            inference_summary[model_id] = self.inference_engine.get_model_stats(model_id)
            
        hit_rate = 0.0
        total_requests = self.framework_stats['cache_hits'] + self.framework_stats['cache_misses']
        if total_requests > 0:
            hit_rate = self.framework_stats['cache_hits'] / total_requests
            
        return {
            'quantization_stats': {
                'models_quantized': self.framework_stats['models_quantized']
            },
            'inference_stats': {
                'total_inferences': self.framework_stats['total_inferences'],
                'per_model': inference_summary
            },
            'cache_stats': {
                'hits': self.framework_stats['cache_hits'],
                'misses': self.framework_stats['cache_misses'],
                'hit_rate': hit_rate,
                'details': cache_stats
            }
        }
    
    def save_quantized_model(self, model_id: str, path: str) -> None:
        """
        保存量化模型
        
        Args:
            model_id: 模型ID
            path: 保存路径
        """
        model = self.model_cache.get(model_id)
        
        if model is None:
            raise ValueError(f"模型 {model_id} 不在缓存中")
            
        save_data = {
            'model_id': model.model_id,
            'original_model_name': model.original_model_name,
            'quantized_at': model.quantized_at.isoformat(),
            'is_compressed': model.is_compressed,
            'compression_ratio': model.compression_ratio,
            'quantization_params': model.quantization_params,
            'weights_data': {
                k: {
                    'quantized_data': v.quantized_data.tolist(),
                    'scale': v.scale,
                    'zero_point': v.zero_point,
                    'original_dtype': str(v.original_dtype),
                    'original_shape': list(v.original_shape),
                    'quantized_dtype': str(v.quantized_dtype)
                }
                for k, v in model.weights.items()
            },
            'biases_data': {
                k: v.tolist() for k, v in model.biases.items()
            }
        }
        
        os.makedirs(os.path.dirname(path), exist_ok=True)
        
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(save_data, f, ensure_ascii=False, indent=2)
            
    def load_quantized_model(self, path: str) -> str:
        """
        加载量化模型
        
        Args:
            path: 模型路径
            
        Returns:
            模型ID
        """
        with open(path, 'r', encoding='utf-8') as f:
            save_data = json.load(f)
            
        weights = {}
        for k, v in save_data['weights_data'].items():
            weights[k] = QuantizedTensor(
                quantized_data=np.array(v['quantized_data'], dtype=np.int8),
                scale=v['scale'],
                zero_point=v['zero_point'],
                original_dtype=np.dtype(v['original_dtype']),
                original_shape=tuple(v['original_shape']),
                quantized_dtype=np.dtype(v['quantized_dtype'])
            )
            
        biases = {
            k: np.array(v, dtype=np.float32)
            for k, v in save_data['biases_data'].items()
        }
        
        quantized_model = QuantizedModel(
            model_id=save_data['model_id'],
            original_model_name=save_data['original_model_name'],
            weights=weights,
            biases=biases,
            quantization_params=save_data['quantization_params'],
            is_compressed=save_data['is_compressed'],
            compression_ratio=save_data['compression_ratio']
        )
        
        self.model_cache.put(quantized_model.model_id, quantized_model)
        self.inference_engine.load_model(quantized_model)
        
        return quantized_model.model_id
