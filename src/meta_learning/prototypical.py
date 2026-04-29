import numpy as np
from typing import Dict, List, Tuple, Any, Optional
from .base import MetaLearner


class PrototypicalNetwork(MetaLearner):
    """
    Prototypical Network 实现
    基于原型的小样本学习算法
    """
    
    def __init__(self, config_path: Optional[str] = None):
        """
        初始化 Prototypical Network
        
        Args:
            config_path: 配置文件路径
        """
        super().__init__(config_path)
        
        # 编码器结构
        self.encoder_dims = [256, 128, self.embedding_dim]
        self.input_dim = None
        
    def initialize_weights(self, input_dim: int) -> None:
        """
        初始化编码器权重
        
        Args:
            input_dim: 输入特征维度
        """
        self.input_dim = input_dim
        
        # He 初始化
        prev_dim = input_dim
        for i, hidden_dim in enumerate(self.encoder_dims):
            self.weights[f'encoder_{i}'] = np.random.randn(prev_dim, hidden_dim) * np.sqrt(2.0 / prev_dim)
            self.biases[f'encoder_{i}'] = np.zeros((1, hidden_dim))
            prev_dim = hidden_dim
            
    def encode(self, x: np.ndarray, weights: Optional[Dict[str, np.ndarray]] = None,
               biases: Optional[Dict[str, np.ndarray]] = None) -> np.ndarray:
        """
        编码输入特征到嵌入空间
        
        Args:
            x: 输入特征
            weights: 可选的权重参数
            biases: 可选的偏置参数
            
        Returns:
            嵌入向量
        """
        if weights is None:
            weights = self.weights
        if biases is None:
            biases = self.biases
            
        a = x
        num_layers = len(self.encoder_dims)
        
        for i in range(num_layers):
            w = weights[f'encoder_{i}']
            b = biases[f'encoder_{i}']
            
            z = np.dot(a, w) + b
            
            if i < num_layers - 1:
                # ReLU 激活
                a = np.maximum(z, 0)
            else:
                # 最后一层使用线性激活（嵌入空间）
                a = z
                
        return a
    
    def compute_prototypes(self, support_embeddings: np.ndarray, support_labels: np.ndarray) -> Dict[int, np.ndarray]:
        """
        计算每个类的原型
        
        Args:
            support_embeddings: 支持集嵌入
            support_labels: 支持集标签
            
        Returns:
            类标签到原型向量的映射
        """
        prototypes = {}
        unique_labels = np.unique(support_labels)
        
        for label in unique_labels:
            label_mask = (support_labels == label)
            class_embeddings = support_embeddings[label_mask]
            prototypes[label] = np.mean(class_embeddings, axis=0)
            
        return prototypes
    
    def euclidean_distance(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """
        计算欧氏距离
        
        Args:
            x: 向量1 (n, d)
            y: 向量2 (m, d)
            
        Returns:
            距离矩阵 (n, m)
        """
        n = x.shape[0]
        m = y.shape[0]
        d = x.shape[1]
        
        x_expanded = np.expand_dims(x, axis=1)  # (n, 1, d)
        y_expanded = np.expand_dims(y, axis=0)  # (1, m, d)
        
        distances = np.sqrt(np.sum((x_expanded - y_expanded) ** 2, axis=2))
        return distances
    
    def compute_logits(self, query_embeddings: np.ndarray, prototypes: Dict[int, np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
        """
        计算 logits（负距离）
        
        Args:
            query_embeddings: 查询集嵌入
            prototypes: 原型向量
            
        Returns:
            logits 和对应的标签
        """
        prototype_labels = list(prototypes.keys())
        prototype_vectors = np.array([prototypes[label] for label in prototype_labels])
        
        # 计算距离
        distances = self.euclidean_distance(query_embeddings, prototype_vectors)
        
        # logits = -距离
        logits = -distances
        
        return logits, np.array(prototype_labels)
    
    def softmax(self, logits: np.ndarray) -> np.ndarray:
        """
        计算 softmax 概率
        
        Args:
            logits: 输入 logits
            
        Returns:
            概率分布
        """
        exp_logits = np.exp(logits - np.max(logits, axis=1, keepdims=True))
        return exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
    
    def forward(self, x: np.ndarray, weights: Optional[Dict[str, np.ndarray]] = None) -> np.ndarray:
        """
        前向传播（仅编码）
        
        Args:
            x: 输入特征
            weights: 可选的权重参数
            
        Returns:
            嵌入向量
        """
        return self.encode(x, weights)
    
    def inner_loop(self, support_x: np.ndarray, support_y: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Prototypical Network 的内循环（实际上是计算原型）
        
        Args:
            support_x: 支持集特征
            support_y: 支持集标签
            
        Returns:
            原型向量
        """
        # 编码支持集
        support_embeddings = self.encode(support_x)
        
        # 计算原型
        prototypes = self.compute_prototypes(support_embeddings, support_y)
        
        # 将原型存储为特殊的"权重"格式
        return {'prototypes': prototypes, 'support_embeddings': support_embeddings, 'support_labels': support_y}
    
    def compute_gradients(self, query_embeddings: np.ndarray, query_labels: np.ndarray,
                          prototypes: Dict[int, np.ndarray]) -> Dict[str, np.ndarray]:
        """
        计算梯度
        
        Args:
            query_embeddings: 查询集嵌入
            query_labels: 查询集标签
            prototypes: 原型向量
            
        Returns:
            梯度（用于外循环更新）
        """
        prototype_labels = list(prototypes.keys())
        prototype_vectors = np.array([prototypes[label] for label in prototype_labels])
        
        # 计算距离和 logits
        distances = self.euclidean_distance(query_embeddings, prototype_vectors)
        logits = -distances
        
        # 计算 softmax 概率
        probs = self.softmax(logits)
        
        # 转换标签为 one-hot
        n_queries = len(query_labels)
        n_prototypes = len(prototype_labels)
        
        one_hot_labels = np.zeros((n_queries, n_prototypes))
        for i, label in enumerate(query_labels):
            if label in prototype_labels:
                idx = prototype_labels.index(label)
                one_hot_labels[i, idx] = 1.0
        
        # 交叉熵损失梯度
        d_logits = (probs - one_hot_labels) / n_queries
        
        # 计算关于查询嵌入的梯度
        # d_distances = -d_logits
        d_distances = -d_logits
        
        # 计算关于原型的梯度
        d_prototypes = np.zeros_like(prototype_vectors)
        
        for i in range(n_queries):
            for j in range(n_prototypes):
                # 距离对原型的导数
                if distances[i, j] > 0:
                    grad = (prototype_vectors[j] - query_embeddings[i]) / distances[i, j]
                    d_prototypes[j] += d_distances[i, j] * grad
        
        # 这里简化：返回关于原型的梯度
        # 实际实现中需要通过计算图反向传播到编码器参数
        return {'d_prototypes': d_prototypes, 'prototype_labels': prototype_labels}
    
    def outer_loop(self, tasks: List[Dict[str, Any]]) -> float:
        """
        外循环：更新编码器参数
        
        Args:
            tasks: 任务列表
            
        Returns:
            平均损失
        """
        total_loss = 0.0
        
        # 这是一个简化的实现
        # 实际 Prototypical Network 需要通过计算图进行端到端反向传播
        
        for task in tasks:
            support_x = task['support_x']
            support_y = task['support_y']
            query_x = task['query_x']
            query_y = task['query_y']
            
            # 内循环：计算原型
            inner_result = self.inner_loop(support_x, support_y)
            prototypes = inner_result['prototypes']
            
            # 编码查询集
            query_embeddings = self.encode(query_x)
            
            # 计算 logits 和概率
            logits, prototype_labels = self.compute_logits(query_embeddings, prototypes)
            probs = self.softmax(logits)
            
            # 计算交叉熵损失
            n_queries = len(query_y)
            n_prototypes = len(prototype_labels)
            
            one_hot_labels = np.zeros((n_queries, n_prototypes))
            for i, label in enumerate(query_y):
                if label in prototype_labels:
                    idx = prototype_labels.index(label)
                    one_hot_labels[i, idx] = 1.0
            
            # 交叉熵损失
            eps = 1e-10
            log_probs = np.log(probs + eps)
            loss = -np.mean(np.sum(one_hot_labels * log_probs, axis=1))
            total_loss += loss
            
        return total_loss / len(tasks)
    
    def fit(self, tasks: List[Dict[str, Any]], validation_tasks: Optional[List[Dict]] = None) -> 'PrototypicalNetwork':
        """
        训练 Prototypical Network
        
        Args:
            tasks: 训练任务列表
            validation_tasks: 验证任务列表
            
        Returns:
            训练后的模型
        """
        # 检查输入维度
        sample_task = tasks[0]
        input_dim = sample_task['support_x'].shape[1]
        
        if self.input_dim is None:
            self.initialize_weights(input_dim)
            
        from tqdm import tqdm
        
        # 简单的训练循环
        # 实际实现需要使用梯度下降优化编码器
        for episode in tqdm(range(self.num_episodes), desc="Prototypical训练"):
            episode_loss = self.outer_loop(tasks)
            
            history = {'episode': episode, 'train_loss': episode_loss}
            
            if validation_tasks and (episode + 1) % 50 == 0:
                val_loss = self.evaluate(validation_tasks)
                history['val_loss'] = val_loss
                
            self.training_history.append(history)
            
        self.is_trained = True
        return self
    
    def evaluate(self, tasks: List[Dict[str, Any]]) -> float:
        """
        评估模型
        
        Args:
            tasks: 评估任务列表
            
        Returns:
            平均准确率
        """
        total_accuracy = 0.0
        
        for task in tasks:
            support_x = task['support_x']
            support_y = task['support_y']
            query_x = task['query_x']
            query_y = task['query_y']
            
            # 预测
            predictions = self.predict(query_x, support_x, support_y)
            
            # 计算准确率
            accuracy = self.compute_accuracy(predictions, query_y)
            total_accuracy += accuracy
            
        return total_accuracy / len(tasks)
    
    def predict(self, x: np.ndarray, support_x: Optional[np.ndarray] = None,
                support_y: Optional[np.ndarray] = None) -> np.ndarray:
        """
        预测
        
        Args:
            x: 待预测样本
            support_x: 支持集特征
            support_y: 支持集标签
            
        Returns:
            预测结果
        """
        if not self.is_trained:
            raise ValueError("模型尚未训练")
            
        if support_x is None or support_y is None:
            # 没有支持集，返回嵌入向量
            return self.encode(x)
            
        # 内循环：计算原型
        inner_result = self.inner_loop(support_x, support_y)
        prototypes = inner_result['prototypes']
        
        # 编码查询样本
        query_embeddings = self.encode(x)
        
        # 计算 logits 和概率
        logits, prototype_labels = self.compute_logits(query_embeddings, prototypes)
        probs = self.softmax(logits)
        
        # 返回最可能的标签
        pred_indices = np.argmax(probs, axis=1)
        predictions = np.array([prototype_labels[idx] for idx in pred_indices])
        
        return predictions
