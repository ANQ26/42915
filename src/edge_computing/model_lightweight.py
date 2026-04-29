import numpy as np
from typing import Dict, List, Tuple, Any, Optional, Callable
from abc import ABC, abstractmethod
import copy


class ModelCompressor:
    """
    模型压缩器
    实现模型轻量化技术：剪枝、量化、知识蒸馏
    """
    
    def __init__(self):
        """
        初始化模型压缩器
        """
        self.compression_stats: Dict[str, Any] = {}
        
    def prune_weights(self, weights: Dict[str, np.ndarray],
                       pruning_ratio: float = 0.3,
                       method: str = 'magnitude') -> Dict[str, np.ndarray]:
        """
        权重剪枝
        
        Args:
            weights: 权重字典
            pruning_ratio: 剪枝比例
            method: 剪枝方法 ('magnitude', 'random')
            
        Returns:
            剪枝后的权重
        """
        pruned_weights = {}
        
        for layer_name, weight_matrix in weights.items():
            if method == 'magnitude':
                # 基于权重幅度剪枝
                abs_weights = np.abs(weight_matrix)
                
                # 计算阈值
                threshold = np.percentile(abs_weights, pruning_ratio * 100)
                
                # 置零小于阈值的权重
                pruned_matrix = np.where(abs_weights >= threshold, weight_matrix, 0.0)
                
            elif method == 'random':
                # 随机剪枝
                mask = np.random.rand(*weight_matrix.shape) > pruning_ratio
                pruned_matrix = weight_matrix * mask.astype(float)
                
            else:
                pruned_matrix = weight_matrix
                
            pruned_weights[layer_name] = pruned_matrix
            
            # 记录统计
            if layer_name not in self.compression_stats:
                self.compression_stats[layer_name] = {}
            self.compression_stats[layer_name]['pruning_ratio'] = pruning_ratio
            self.compression_stats[layer_name]['sparsity'] = np.mean(pruned_matrix == 0)
            
        return pruned_weights
    
    def quantize_weights(self, weights: Dict[str, np.ndarray],
                         bits: int = 8,
                         method: str = 'linear') -> Tuple[Dict[str, np.ndarray], Dict[str, Dict]]:
        """
        权重量化
        
        Args:
            weights: 权重字典
            bits: 量化位数
            method: 量化方法 ('linear', 'log')
            
        Returns:
            (量化后的权重, 量化参数)
        """
        quantized_weights = {}
        quantization_params = {}
        
        q_min = 0
        q_max = 2 ** bits - 1
        
        for layer_name, weight_matrix in weights.items():
            w_min = np.min(weight_matrix)
            w_max = np.max(weight_matrix)
            
            if method == 'linear':
                # 线性量化
                scale = (w_max - w_min) / (q_max - q_min)
                zero_point = q_min - w_min / scale
                
                # 量化
                quantized = np.round(weight_matrix / scale + zero_point)
                quantized = np.clip(quantized, q_min, q_max)
                
                # 反量化（用于验证）
                dequantized = (quantized - zero_point) * scale
                
            elif method == 'log':
                # 对数量化（适合非负权重）
                abs_weights = np.abs(weight_matrix)
                sign = np.sign(weight_matrix)
                
                log_weights = np.log1p(abs_weights)
                log_min = np.min(log_weights)
                log_max = np.max(log_weights)
                
                scale = (log_max - log_min) / (q_max - q_min)
                zero_point = q_min - log_min / scale
                
                quantized_log = np.round(log_weights / scale + zero_point)
                quantized_log = np.clip(quantized_log, q_min, q_max)
                
                dequantized_log = (quantized_log - zero_point) * scale
                dequantized = sign * np.expm1(dequantized_log)
                
                quantized = quantized_log
                
            else:
                quantized = weight_matrix
                dequantized = weight_matrix
                scale = 1.0
                zero_point = 0.0
                
            quantized_weights[layer_name] = quantized.astype(np.int32) if bits <= 16 else quantized
            
            quantization_params[layer_name] = {
                'bits': bits,
                'method': method,
                'scale': scale,
                'zero_point': zero_point,
                'w_min': w_min,
                'w_max': w_max
            }
            
            # 记录统计
            if layer_name not in self.compression_stats:
                self.compression_stats[layer_name] = {}
            self.compression_stats[layer_name]['quantization_bits'] = bits
            
        return quantized_weights, quantization_params
    
    def dequantize_weights(self, quantized_weights: Dict[str, np.ndarray],
                           quantization_params: Dict[str, Dict]) -> Dict[str, np.ndarray]:
        """
        反量化权重
        
        Args:
            quantized_weights: 量化后的权重
            quantization_params: 量化参数
            
        Returns:
            反量化后的权重
        """
        dequantized_weights = {}
        
        for layer_name, quantized in quantized_weights.items():
            if layer_name not in quantization_params:
                dequantized_weights[layer_name] = quantized.astype(float)
                continue
                
            params = quantization_params[layer_name]
            method = params.get('method', 'linear')
            
            if method == 'linear':
                scale = params['scale']
                zero_point = params['zero_point']
                dequantized = (quantized - zero_point) * scale
                
            else:
                dequantized = quantized.astype(float)
                
            dequantized_weights[layer_name] = dequantized
            
        return dequantized_weights
    
    def low_rank_approximation(self, weight_matrix: np.ndarray,
                                rank: int = 64) -> Tuple[np.ndarray, np.ndarray]:
        """
        低秩近似
        使用 SVD 进行矩阵分解
        
        Args:
            weight_matrix: 权重矩阵 (m, n)
            rank: 目标秩
            
        Returns:
            (U, V) 分解后的矩阵，使得 weight ≈ U @ V
        """
        # SVD 分解
        U, S, Vt = np.linalg.svd(weight_matrix, full_matrices=False)
        
        # 取前 rank 个奇异值
        U_truncated = U[:, :rank]
        S_truncated = np.diag(S[:rank])
        Vt_truncated = Vt[:rank, :]
        
        # 分解为 U 和 V
        U_approx = U_truncated @ np.sqrt(S_truncated)
        V_approx = np.sqrt(S_truncated) @ Vt_truncated
        
        # 记录统计
        original_params = weight_matrix.size
        compressed_params = U_approx.size + V_approx.size
        compression_ratio = original_params / compressed_params
        
        if 'low_rank' not in self.compression_stats:
            self.compression_stats['low_rank'] = {}
        self.compression_stats['low_rank']['original_params'] = original_params
        self.compression_stats['low_rank']['compressed_params'] = compressed_params
        self.compression_stats['low_rank']['compression_ratio'] = compression_ratio
        
        return U_approx, V_approx
    
    def compress_model(self, model_weights: Dict[str, np.ndarray],
                       model_biases: Dict[str, np.ndarray],
                       pruning_ratio: float = 0.3,
                       quantization_bits: int = 8,
                       use_low_rank: bool = False,
                       low_rank_threshold: int = 256) -> Tuple[Dict, Dict, Dict]:
        """
        综合压缩模型
        
        Args:
            model_weights: 模型权重
            model_biases: 模型偏置
            pruning_ratio: 剪枝比例
            quantization_bits: 量化位数
            use_low_rank: 是否使用低秩近似
            low_rank_threshold: 低秩近似的维度阈值
            
        Returns:
            (压缩后的权重, 压缩后的偏置, 压缩参数)
        """
        compressed_weights = copy.deepcopy(model_weights)
        compressed_biases = copy.deepcopy(model_biases)
        compression_params = {}
        
        # 1. 低秩近似（可选）
        if use_low_rank:
            low_rank_params = {}
            for layer_name, weight_matrix in list(compressed_weights.items()):
                # 只对大矩阵进行低秩近似
                if weight_matrix.ndim == 2 and min(weight_matrix.shape) >= low_rank_threshold:
                    rank = min(64, min(weight_matrix.shape) // 2)
                    U, V = self.low_rank_approximation(weight_matrix, rank)
                    
                    # 存储分解后的矩阵
                    compressed_weights[f'{layer_name}_U'] = U
                    compressed_weights[f'{layer_name}_V'] = V
                    
                    # 删除原始矩阵
                    del compressed_weights[layer_name]
                    
                    low_rank_params[layer_name] = {
                        'rank': rank,
                        'original_shape': weight_matrix.shape
                    }
                    
            compression_params['low_rank'] = low_rank_params
            
        # 2. 权重剪枝
        pruned_weights = self.prune_weights(compressed_weights, pruning_ratio)
        compression_params['pruning'] = {'ratio': pruning_ratio}
        
        # 3. 权重量化
        quantized_weights, quant_params = self.quantize_weights(
            pruned_weights, quantization_bits
        )
        compression_params['quantization'] = quant_params
        
        return quantized_weights, compressed_biases, compression_params
    
    def get_compression_stats(self) -> Dict[str, Any]:
        """
        获取压缩统计信息
        
        Returns:
            统计信息字典
        """
        return copy.deepcopy(self.compression_stats)


class KnowledgeDistillation:
    """
    知识蒸馏
    将教师模型的知识迁移到学生模型
    """
    
    def __init__(self, temperature: float = 3.0,
                 alpha: float = 0.5):
        """
        初始化知识蒸馏
        
        Args:
            temperature: 温度参数（软化概率分布）
            alpha: 软标签损失权重
        """
        self.temperature = temperature
        self.alpha = alpha
        
        self.teacher_model: Any = None
        self.student_model: Any = None
        
        self.distillation_history: List[Dict[str, float]] = []
        
    def set_models(self, teacher_model: Any, student_model: Any) -> None:
        """
        设置教师模型和学生模型
        
        Args:
            teacher_model: 教师模型（大模型）
            student_model: 学生模型（小模型）
        """
        self.teacher_model = teacher_model
        self.student_model = student_model
        
    def _softmax_with_temperature(self, logits: np.ndarray,
                                    temperature: float) -> np.ndarray:
        """
        带温度的 Softmax
        
        Args:
            logits: 输入 logits
            temperature: 温度参数
            
        Returns:
            软化的概率分布
        """
        # 应用温度
        scaled_logits = logits / temperature
        
        # 数值稳定的 Softmax
        exp_logits = np.exp(scaled_logits - np.max(scaled_logits, axis=1, keepdims=True))
        return exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
    
    def compute_distillation_loss(self, teacher_logits: np.ndarray,
                                   student_logits: np.ndarray,
                                   hard_labels: Optional[np.ndarray] = None) -> Tuple[float, float, float]:
        """
        计算蒸馏损失
        
        Args:
            teacher_logits: 教师模型的 logits
            student_logits: 学生模型的 logits
            hard_labels: 真实标签（可选）
            
        Returns:
            (总损失, 软损失, 硬损失)
        """
        # 软标签损失（使用温度）
        soft_teacher = self._softmax_with_temperature(teacher_logits, self.temperature)
        soft_student = self._softmax_with_temperature(student_logits, self.temperature)
        
        # KL 散度损失
        eps = 1e-10
        soft_loss = -np.mean(np.sum(soft_teacher * np.log(soft_student + eps), axis=1))
        
        # 乘以温度平方的缩放因子
        soft_loss = soft_loss * (self.temperature ** 2)
        
        # 硬标签损失（如果提供）
        hard_loss = 0.0
        if hard_labels is not None:
            # 标准交叉熵
            hard_student = self._softmax_with_temperature(student_logits, 1.0)
            
            # 转换为 one-hot
            if hard_labels.ndim == 1:
                n_classes = hard_student.shape[1]
                one_hot = np.zeros((len(hard_labels), n_classes))
                one_hot[np.arange(len(hard_labels)), hard_labels.astype(int)] = 1
            else:
                one_hot = hard_labels
                
            hard_loss = -np.mean(np.sum(one_hot * np.log(hard_student + eps), axis=1))
            
        # 总损失
        total_loss = self.alpha * soft_loss + (1 - self.alpha) * hard_loss
        
        return total_loss, soft_loss, hard_loss
    
    def distill(self, train_data: np.ndarray,
                train_labels: Optional[np.ndarray] = None,
                n_epochs: int = 100,
                learning_rate: float = 0.001) -> Any:
        """
        执行知识蒸馏
        
        Args:
            train_data: 训练数据
            train_labels: 训练标签（可选）
            n_epochs: 训练轮数
            learning_rate: 学习率
            
        Returns:
            蒸馏后的学生模型
        """
        if self.teacher_model is None or self.student_model is None:
            raise ValueError("需要先设置教师模型和学生模型")
            
        from tqdm import tqdm
        
        n_samples = train_data.shape[0]
        
        for epoch in tqdm(range(n_epochs), desc="知识蒸馏"):
            # 教师模型推理
            if hasattr(self.teacher_model, 'predict'):
                teacher_outputs = self.teacher_model.predict(train_data)
            elif hasattr(self.teacher_model, 'forward'):
                teacher_outputs = self.teacher_model.forward(train_data)
            else:
                teacher_outputs = np.zeros((n_samples, 1))
                
            # 学生模型推理（简化实现）
            # 实际实现中需要梯度下降更新学生模型
            if hasattr(self.student_model, 'predict'):
                student_outputs = self.student_model.predict(train_data)
            elif hasattr(self.student_model, 'forward'):
                student_outputs = self.student_model.forward(train_data)
            else:
                student_outputs = np.zeros((n_samples, 1))
                
            # 计算损失
            total_loss, soft_loss, hard_loss = self.compute_distillation_loss(
                teacher_outputs, student_outputs, train_labels
            )
            
            # 记录历史
            self.distillation_history.append({
                'epoch': epoch,
                'total_loss': total_loss,
                'soft_loss': soft_loss,
                'hard_loss': hard_loss
            })
            
            # 这里简化了：实际实现中需要通过反向传播更新学生模型
            # 这里只记录损失
            
        return self.student_model
    
    def get_distillation_history(self) -> List[Dict[str, float]]:
        """
        获取蒸馏训练历史
        
        Returns:
            训练历史列表
        """
        return self.distillation_history.copy()
