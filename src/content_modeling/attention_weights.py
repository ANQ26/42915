import numpy as np
from typing import Dict, List, Tuple, Any, Optional


class ContentTypeAttention:
    """
    内容类型注意力机制
    为不同内容类型学习特定的注意力权重
    """
    
    def __init__(self, n_content_types: int = 4,
                 embedding_dim: int = 128):
        """
        初始化内容类型注意力
        
        Args:
            n_content_types: 内容类型数量
            embedding_dim: 嵌入维度
        """
        self.n_content_types = n_content_types
        self.embedding_dim = embedding_dim
        
        # 类型嵌入
        self.type_embeddings = np.random.randn(n_content_types, embedding_dim) * 0.1
        
        # 注意力查询、键、值投影
        self.W_q = np.random.randn(embedding_dim, embedding_dim) * np.sqrt(2.0 / embedding_dim)
        self.W_k = np.random.randn(embedding_dim, embedding_dim) * np.sqrt(2.0 / embedding_dim)
        self.W_v = np.random.randn(embedding_dim, embedding_dim) * np.sqrt(2.0 / embedding_dim)
        
        # 输出投影
        self.W_o = np.random.randn(embedding_dim, embedding_dim) * np.sqrt(2.0 / embedding_dim)
        
        # 类型映射
        self.type_to_idx: Dict[str, int] = {
            'cultural_creative': 0,
            'learning_resource': 1,
            'short_video': 2,
            'interest_expansion': 3
        }
        self.idx_to_type: Dict[int, str] = {v: k for k, v in self.type_to_idx.items()}
        
        # 类型特定权重
        self.type_weights: Dict[str, float] = {
            'cultural_creative': 0.25,
            'learning_resource': 0.30,
            'short_video': 0.25,
            'interest_expansion': 0.20
        }
        
    def get_type_index(self, content_type: str) -> int:
        """
        获取内容类型的索引
        
        Args:
            content_type: 内容类型名称
            
        Returns:
            类型索引
        """
        return self.type_to_idx.get(content_type, 0)
    
    def compute_attention_weights(self, query: np.ndarray,
                                   content_types: List[str]) -> np.ndarray:
        """
        计算注意力权重
        
        Args:
            query: 查询向量 (batch_size, embedding_dim)
            content_types: 内容类型列表
            
        Returns:
            注意力权重矩阵 (batch_size, n_types)
        """
        batch_size = query.shape[0]
        
        # 获取类型嵌入
        type_indices = [self.get_type_index(ct) for ct in content_types]
        type_embeds = self.type_embeddings[type_indices]  # (batch_size, embedding_dim)
        
        # 计算查询、键
        Q = np.dot(query, self.W_q)  # (batch_size, embedding_dim)
        K = np.dot(type_embeds, self.W_k)  # (batch_size, embedding_dim)
        
        # 计算注意力分数
        # 使用点积注意力
        attention_scores = np.sum(Q * K, axis=1) / np.sqrt(self.embedding_dim)  # (batch_size,)
        
        # Softmax（跨类型）
        # 这里简化：返回每个样本的注意力分数
        return attention_scores
    
    def compute_cross_attention(self, user_embedding: np.ndarray,
                                 content_embeddings: np.ndarray,
                                 content_types: Optional[List[str]] = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        计算用户-内容交叉注意力
        
        Args:
            user_embedding: 用户嵌入 (1, embedding_dim)
            content_embeddings: 内容嵌入 (n_contents, embedding_dim)
            content_types: 内容类型列表（可选）
            
        Returns:
            (注意力权重, 加权内容嵌入)
        """
        n_contents = content_embeddings.shape[0]
        
        # 计算查询（用户）和键（内容）
        Q = np.dot(user_embedding, self.W_q)  # (1, embedding_dim)
        K = np.dot(content_embeddings, self.W_k)  # (n_contents, embedding_dim)
        V = np.dot(content_embeddings, self.W_v)  # (n_contents, embedding_dim)
        
        # 计算注意力分数
        attention_scores = np.dot(Q, K.T) / np.sqrt(self.embedding_dim)  # (1, n_contents)
        
        # 如果有类型信息，应用类型权重
        if content_types:
            for i, ctype in enumerate(content_types):
                type_weight = self.type_weights.get(ctype, 0.25)
                attention_scores[0, i] *= type_weight
                
        # Softmax
        attention_weights = self._softmax(attention_scores)  # (1, n_contents)
        
        # 加权求和
        weighted_content = np.dot(attention_weights, V)  # (1, embedding_dim)
        
        # 输出投影
        output = np.dot(weighted_content, self.W_o)  # (1, embedding_dim)
        
        return attention_weights.flatten(), output.flatten()
    
    def _softmax(self, x: np.ndarray) -> np.ndarray:
        """
        计算 Softmax
        
        Args:
            x: 输入数组
            
        Returns:
            Softmax 结果
        """
        exp_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
        return exp_x / np.sum(exp_x, axis=-1, keepdims=True)
    
    def update_type_weights(self, user_interactions: Dict[str, List[str]],
                            content_types: Dict[str, str],
                            learning_rate: float = 0.01) -> None:
        """
        根据用户交互更新类型权重
        
        Args:
            user_interactions: 用户ID到内容ID列表的映射
            content_types: 内容ID到类型的映射
            learning_rate: 学习率
        """
        # 统计各类型的交互次数
        type_counts: Dict[str, int] = {
            'cultural_creative': 0,
            'learning_resource': 0,
            'short_video': 0,
            'interest_expansion': 0
        }
        
        total_interactions = 0
        
        for user_id, contents in user_interactions.items():
            for content_id in contents:
                if content_id in content_types:
                    ctype = content_types[content_id]
                    if ctype in type_counts:
                        type_counts[ctype] += 1
                        total_interactions += 1
                        
        # 更新权重
        if total_interactions > 0:
            for ctype in type_counts:
                # 平滑更新
                new_weight = type_counts[ctype] / total_interactions
                self.type_weights[ctype] = (
                    (1 - learning_rate) * self.type_weights[ctype] +
                    learning_rate * new_weight
                )
                
            # 归一化
            total_weight = sum(self.type_weights.values())
            if total_weight > 0:
                self.type_weights = {
                    k: v / total_weight for k, v in self.type_weights.items()
                }
                
    def get_type_weights(self) -> Dict[str, float]:
        """
        获取当前类型权重
        
        Returns:
            类型权重字典
        """
        return self.type_weights.copy()
    
    def set_type_weights(self, weights: Dict[str, float]) -> None:
        """
        设置类型权重
        
        Args:
            weights: 类型权重字典
        """
        # 归一化
        total = sum(weights.values())
        if total > 0:
            self.type_weights = {k: v / total for k, v in weights.items()}


class AdaptiveAttention(ContentTypeAttention):
    """
    自适应注意力
    根据用户特征动态调整注意力权重
    """
    
    def __init__(self, n_content_types: int = 4,
                 embedding_dim: int = 128,
                 user_feature_dim: int = 256):
        """
        初始化自适应注意力
        
        Args:
            n_content_types: 内容类型数量
            embedding_dim: 嵌入维度
            user_feature_dim: 用户特征维度
        """
        super().__init__(n_content_types, embedding_dim)
        
        # 用户偏好预测网络
        self.user_preference_W1 = np.random.randn(user_feature_dim, 128) * np.sqrt(2.0 / user_feature_dim)
        self.user_preference_b1 = np.zeros((1, 128))
        
        self.user_preference_W2 = np.random.randn(128, n_content_types) * np.sqrt(2.0 / 128)
        self.user_preference_b2 = np.zeros((1, n_content_types))
        
    def predict_user_preferences(self, user_features: np.ndarray) -> np.ndarray:
        """
        预测用户对各类型的偏好
        
        Args:
            user_features: 用户特征 (batch_size, user_feature_dim)
            
        Returns:
            类型偏好分数 (batch_size, n_content_types)
        """
        # 两层 MLP
        hidden = np.maximum(
            np.dot(user_features, self.user_preference_W1) + self.user_preference_b1,
            0
        )
        
        logits = np.dot(hidden, self.user_preference_W2) + self.user_preference_b2
        
        # Softmax
        preferences = self._softmax(logits)
        
        return preferences
    
    def compute_adaptive_attention(self, user_features: np.ndarray,
                                    content_embeddings: np.ndarray,
                                    content_types_list: List[str]) -> Tuple[np.ndarray, np.ndarray]:
        """
        计算自适应注意力
        
        Args:
            user_features: 用户特征
            content_embeddings: 内容嵌入
            content_types_list: 内容类型列表
            
        Returns:
            (注意力权重, 加权内容嵌入)
        """
        # 预测用户类型偏好
        if user_features.ndim == 1:
            user_features = user_features.reshape(1, -1)
            
        user_preferences = self.predict_user_preferences(user_features)[0]  # (n_types,)
        
        # 为每个内容计算类型权重
        type_weights = []
        for ctype in content_types_list:
            type_idx = self.get_type_index(ctype)
            # 结合学习到的用户偏好和全局类型权重
            weight = (
                0.7 * user_preferences[type_idx] +
                0.3 * self.type_weights.get(ctype, 0.25)
            )
            type_weights.append(weight)
            
        type_weights = np.array(type_weights)
        
        # 归一化
        if np.sum(type_weights) > 0:
            type_weights = type_weights / np.sum(type_weights)
            
        # 计算基础注意力
        n_contents = content_embeddings.shape[0]
        
        Q = np.dot(user_features[:, :self.embedding_dim] if user_features.shape[1] >= self.embedding_dim else user_features, 
                   self.W_q)
        K = np.dot(content_embeddings, self.W_k)
        V = np.dot(content_embeddings, self.W_v)
        
        attention_scores = np.dot(Q, K.T) / np.sqrt(self.embedding_dim)  # (1, n_contents)
        
        # 应用类型权重
        attention_scores = attention_scores * type_weights.reshape(1, -1)
        
        # Softmax
        attention_weights = self._softmax(attention_scores)
        
        # 加权求和
        weighted_content = np.dot(attention_weights, V)
        output = np.dot(weighted_content, self.W_o)
        
        return attention_weights.flatten(), output.flatten()
    
    def update_from_feedback(self, user_features: np.ndarray,
                             content_id: str,
                             content_type: str,
                             feedback: float,
                             learning_rate: float = 0.001) -> None:
        """
        根据用户反馈更新模型
        
        Args:
            user_features: 用户特征
            content_id: 内容ID
            content_type: 内容类型
            feedback: 反馈分数 (>0.5 正反馈, <0.5 负反馈)
            learning_rate: 学习率
        """
        # 简化实现：更新类型权重
        type_idx = self.get_type_index(content_type)
        
        # 调整用户偏好预测的梯度（简化）
        # 实际实现中需要完整的反向传播
        if feedback > 0.5:
            # 正反馈：增加该类型权重
            self.type_weights[content_type] += learning_rate * (feedback - 0.5)
        else:
            # 负反馈：减少该类型权重
            self.type_weights[content_type] -= learning_rate * (0.5 - feedback)
            
        # 确保非负
        self.type_weights[content_type] = max(0.01, self.type_weights[content_type])
        
        # 重新归一化
        total = sum(self.type_weights.values())
        if total > 0:
            self.type_weights = {k: v / total for k, v in self.type_weights.items()}
