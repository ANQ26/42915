import numpy as np
from typing import Dict, List, Tuple, Any, Optional
from .base import MetaLearner


class MAML(MetaLearner):
    """
    Model-Agnostic Meta-Learning (MAML) 实现
    用于小样本用户偏好建模
    """
    
    def __init__(self, config_path: Optional[str] = None):
        """
        初始化MAML模型
        
        Args:
            config_path: 配置文件路径
        """
        super().__init__(config_path)
        
        # 神经网络结构配置
        self.hidden_dims = [256, 128]
        self.input_dim = None
        self.output_dim = None
        
    def initialize_weights(self, input_dim: int, output_dim: int = 1) -> None:
        """
        初始化模型权重
        
        Args:
            input_dim: 输入特征维度
            output_dim: 输出维度（默认为1，表示偏好分数）
        """
        self.input_dim = input_dim
        self.output_dim = output_dim
        
        # He 初始化
        prev_dim = input_dim
        for i, hidden_dim in enumerate(self.hidden_dims):
            self.weights[f'layer_{i}'] = np.random.randn(prev_dim, hidden_dim) * np.sqrt(2.0 / prev_dim)
            self.biases[f'layer_{i}'] = np.zeros((1, hidden_dim))
            prev_dim = hidden_dim
            
        # 输出层
        self.weights[f'layer_{len(self.hidden_dims)}'] = np.random.randn(prev_dim, output_dim) * np.sqrt(2.0 / prev_dim)
        self.biases[f'layer_{len(self.hidden_dims)}'] = np.zeros((1, output_dim))
        
    def forward(self, x: np.ndarray, weights: Optional[Dict[str, np.ndarray]] = None,
                biases: Optional[Dict[str, np.ndarray]] = None) -> np.ndarray:
        """
        前向传播
        
        Args:
            x: 输入特征 (batch_size, input_dim)
            weights: 可选的权重参数（用于内循环更新）
            biases: 可选的偏置参数
            
        Returns:
            模型输出 (batch_size, output_dim)
        """
        if weights is None:
            weights = self.weights
        if biases is None:
            biases = self.biases
            
        a = x
        num_layers = len(self.hidden_dims) + 1
        
        for i in range(num_layers):
            w = weights[f'layer_{i}']
            b = biases[f'layer_{i}']
            
            z = np.dot(a, w) + b
            
            if i < num_layers - 1:
                # ReLU 激活
                a = np.maximum(z, 0)
            else:
                # 输出层使用 sigmoid 激活（偏好分数 0-1）
                a = 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))
                
        return a
    
    def compute_gradients(self, x: np.ndarray, y: np.ndarray, 
                          weights: Dict[str, np.ndarray],
                          biases: Dict[str, np.ndarray]) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
        """
        计算梯度（反向传播）
        
        Args:
            x: 输入特征
            y: 目标值
            weights: 权重参数
            biases: 偏置参数
            
        Returns:
            权重梯度和偏置梯度
        """
        batch_size = x.shape[0]
        num_layers = len(self.hidden_dims) + 1
        
        # 前向传播，记录各层激活值
        activations = [x]
        z_values = []
        
        a = x
        for i in range(num_layers):
            w = weights[f'layer_{i}']
            b = biases[f'layer_{i}']
            
            z = np.dot(a, w) + b
            z_values.append(z)
            
            if i < num_layers - 1:
                a = np.maximum(z, 0)
            else:
                a = 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))
            activations.append(a)
            
        # 反向传播
        weight_grads = {}
        bias_grads = {}
        
        # 输出层梯度
        y_pred = activations[-1]
        delta = (y_pred - y.reshape(-1, self.output_dim)) * y_pred * (1 - y_pred)
        
        for i in reversed(range(num_layers)):
            a_prev = activations[i]
            
            weight_grads[f'layer_{i}'] = np.dot(a_prev.T, delta) / batch_size
            bias_grads[f'layer_{i}'] = np.mean(delta, axis=0, keepdims=True)
            
            if i > 0:
                w = weights[f'layer_{i}']
                delta = np.dot(delta, w.T) * (z_values[i-1] > 0).astype(float)
                
        return weight_grads, bias_grads
    
    def inner_loop(self, support_x: np.ndarray, support_y: np.ndarray) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
        """
        内循环：在支持集上进行快速适应
        
        Args:
            support_x: 支持集特征
            support_y: 支持集标签
            
        Returns:
            更新后的权重和偏置
        """
        # 复制当前权重
        adapted_weights = {k: v.copy() for k, v in self.weights.items()}
        adapted_biases = {k: v.copy() for k, v in self.biases.items()}
        
        # 多次梯度更新
        for _ in range(self.num_inner_steps):
            weight_grads, bias_grads = self.compute_gradients(
                support_x, support_y, adapted_weights, adapted_biases
            )
            
            # SGD 更新
            for key in adapted_weights:
                adapted_weights[key] -= self.inner_lr * weight_grads[key]
                adapted_biases[key] -= self.inner_lr * bias_grads[key]
                
        return adapted_weights, adapted_biases
    
    def outer_loop(self, tasks: List[Dict[str, Any]]) -> float:
        """
        外循环：在多个任务上进行元更新
        
        Args:
            tasks: 任务列表，每个任务包含 support_x, support_y, query_x, query_y
            
        Returns:
            平均元损失
        """
        meta_weight_grads = {k: np.zeros_like(v) for k, v in self.weights.items()}
        meta_bias_grads = {k: np.zeros_like(v) for k, v in self.biases.items()}
        
        total_loss = 0.0
        
        for task in tasks:
            support_x = task['support_x']
            support_y = task['support_y']
            query_x = task['query_x']
            query_y = task['query_y']
            
            # 内循环快速适应
            adapted_weights, adapted_biases = self.inner_loop(support_x, support_y)
            
            # 在查询集上计算损失和梯度
            query_pred = self.forward(query_x, adapted_weights, adapted_biases)
            task_loss = self.compute_loss(query_pred, query_y)
            total_loss += task_loss
            
            # 计算关于元参数的梯度（一阶 MAML）
            weight_grads, bias_grads = self.compute_gradients(
                query_x, query_y, adapted_weights, adapted_biases
            )
            
            # 累积梯度
            for key in meta_weight_grads:
                meta_weight_grads[key] += weight_grads[key]
                meta_bias_grads[key] += bias_grads[key]
                
        # 平均梯度
        num_tasks = len(tasks)
        for key in meta_weight_grads:
            meta_weight_grads[key] /= num_tasks
            meta_bias_grads[key] /= num_tasks
            
        # 元更新
        for key in self.weights:
            self.weights[key] -= self.outer_lr * meta_weight_grads[key]
            self.biases[key] -= self.outer_lr * meta_bias_grads[key]
            
        return total_loss / num_tasks
    
    def fit(self, tasks: List[Dict[str, Any]], validation_tasks: Optional[List[Dict]] = None) -> 'MAML':
        """
        训练MAML模型
        
        Args:
            tasks: 训练任务列表
            validation_tasks: 验证任务列表
            
        Returns:
            训练后的模型
        """
        from tqdm import tqdm
        
        # 检查输入维度
        sample_task = tasks[0]
        input_dim = sample_task['support_x'].shape[1]
        output_dim = 1 if len(sample_task['support_y'].shape) == 1 else sample_task['support_y'].shape[1]
        
        if self.input_dim is None:
            self.initialize_weights(input_dim, output_dim)
            
        # 元训练循环
        for episode in tqdm(range(self.num_episodes), desc="元训练"):
            # 采样任务 batch
            # 这里简化：每个 episode 使用所有任务
            # 实际应用中可以随机采样
            
            # 执行元更新
            episode_loss = self.outer_loop(tasks)
            
            # 记录训练历史
            history = {'episode': episode, 'train_loss': episode_loss}
            
            # 验证
            if validation_tasks and (episode + 1) % 50 == 0:
                val_loss = self.evaluate(validation_tasks)
                history['val_loss'] = val_loss
                
            self.training_history.append(history)
            
        self.is_trained = True
        return self
    
    def evaluate(self, tasks: List[Dict[str, Any]]) -> float:
        """
        评估模型性能
        
        Args:
            tasks: 评估任务列表
            
        Returns:
            平均损失
        """
        total_loss = 0.0
        
        for task in tasks:
            support_x = task['support_x']
            support_y = task['support_y']
            query_x = task['query_x']
            query_y = task['query_y']
            
            # 快速适应
            adapted_weights, adapted_biases = self.inner_loop(support_x, support_y)
            
            # 预测
            predictions = self.forward(query_x, adapted_weights, adapted_biases)
            loss = self.compute_loss(predictions, query_y)
            total_loss += loss
            
        return total_loss / len(tasks)
    
    def predict(self, x: np.ndarray, support_x: Optional[np.ndarray] = None,
                support_y: Optional[np.ndarray] = None) -> np.ndarray:
        """
        预测用户偏好
        
        Args:
            x: 待预测样本特征
            support_x: 支持集特征（小样本适应用）
            support_y: 支持集标签（小样本适应用）
            
        Returns:
            预测的偏好分数
        """
        if not self.is_trained:
            raise ValueError("模型尚未训练")
            
        # 如果提供了支持集，进行快速适应
        if support_x is not None and support_y is not None:
            adapted_weights, adapted_biases = self.inner_loop(support_x, support_y)
            predictions = self.forward(x, adapted_weights, adapted_biases)
        else:
            # 直接使用元参数预测
            predictions = self.forward(x)
            
        return predictions.flatten()
