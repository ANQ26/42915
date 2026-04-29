import numpy as np
from typing import Dict, List, Tuple, Any, Optional
from abc import ABC, abstractmethod
import yaml


class CollaborativeFiltering(ABC):
    """
    协同过滤基类
    """
    
    def __init__(self, config_path: Optional[str] = None):
        """
        初始化协同过滤
        
        Args:
            config_path: 配置文件路径
        """
        self.config = self._load_config(config_path)
        
        # 用户和物品映射
        self.user_id_map: Dict[Any, int] = {}
        self.item_id_map: Dict[Any, int] = {}
        self.reverse_user_map: Dict[int, Any] = {}
        self.reverse_item_map: Dict[int, Any] = {}
        
        # 交互矩阵
        self.user_item_matrix: Optional[np.ndarray] = None
        
        # 训练状态
        self.is_trained = False
        
    def _load_config(self, config_path: Optional[str]) -> Dict:
        """
        加载配置文件
        """
        default_config = {
            'recommendation': {
                'top_k': 10,
                'diversity_weight': 0.3,
                'novelty_weight': 0.2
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
    
    def build_mappings(self, user_ids: List[Any], item_ids: List[Any]) -> None:
        """
        建立ID到索引的映射
        
        Args:
            user_ids: 用户ID列表
            item_ids: 物品ID列表
        """
        unique_users = list(set(user_ids))
        unique_items = list(set(item_ids))
        
        self.user_id_map = {uid: i for i, uid in enumerate(unique_users)}
        self.item_id_map = {iid: i for i, iid in enumerate(unique_items)}
        
        self.reverse_user_map = {i: uid for uid, i in self.user_id_map.items()}
        self.reverse_item_map = {i: iid for iid, i in self.item_id_map.items()}
        
    def build_interaction_matrix(self, interactions: List[Tuple[Any, Any, float]]) -> np.ndarray:
        """
        构建用户-物品交互矩阵
        
        Args:
            interactions: (用户ID, 物品ID, 评分) 列表
            
        Returns:
            用户-物品矩阵
        """
        n_users = len(self.user_id_map)
        n_items = len(self.item_id_map)
        
        # 初始化矩阵（0表示未交互）
        matrix = np.zeros((n_users, n_items))
        
        for user_id, item_id, rating in interactions:
            if user_id in self.user_id_map and item_id in self.item_id_map:
                u_idx = self.user_id_map[user_id]
                i_idx = self.item_id_map[item_id]
                matrix[u_idx, i_idx] = rating
                
        self.user_item_matrix = matrix
        return matrix
    
    @abstractmethod
    def fit(self, interactions: List[Tuple[Any, Any, float]],
            user_ids: Optional[List[Any]] = None,
            item_ids: Optional[List[Any]] = None) -> 'CollaborativeFiltering':
        """
        训练协同过滤模型
        
        Args:
            interactions: 交互记录
            user_ids: 用户ID列表（可选）
            item_ids: 物品ID列表（可选）
            
        Returns:
            自身
        """
        pass
    
    @abstractmethod
    def predict(self, user_id: Any, item_id: Any) -> float:
        """
        预测用户对物品的评分
        
        Args:
            user_id: 用户ID
            item_id: 物品ID
            
        Returns:
            预测评分
        """
        pass
    
    @abstractmethod
    def recommend(self, user_id: Any, top_k: int = 10,
                  exclude_interacted: bool = True) -> List[Tuple[Any, float]]:
        """
        为用户推荐物品
        
        Args:
            user_id: 用户ID
            top_k: 推荐数量
            exclude_interacted: 是否排除已交互物品
            
        Returns:
            (物品ID, 预测评分) 列表
        """
        pass


class UserCF(CollaborativeFiltering):
    """
    基于用户的协同过滤
    """
    
    def __init__(self, n_neighbors: int = 20, similarity_metric: str = 'cosine',
                 config_path: Optional[str] = None):
        """
        初始化 UserCF
        
        Args:
            n_neighbors: 邻居数量
            similarity_metric: 相似度度量 ('cosine', 'pearson')
            config_path: 配置文件路径
        """
        super().__init__(config_path)
        
        self.n_neighbors = n_neighbors
        self.similarity_metric = similarity_metric
        
        # 用户相似度矩阵
        self.user_similarity: Optional[np.ndarray] = None
        
    def compute_user_similarity(self) -> np.ndarray:
        """
        计算用户相似度矩阵
        
        Returns:
            用户相似度矩阵
        """
        if self.user_item_matrix is None:
            raise ValueError("交互矩阵尚未构建")
            
        n_users = self.user_item_matrix.shape[0]
        similarity = np.zeros((n_users, n_users))
        
        for i in range(n_users):
            for j in range(i, n_users):
                if i == j:
                    similarity[i, j] = 1.0
                    continue
                    
                if self.similarity_metric == 'cosine':
                    # 余弦相似度
                    vec_i = self.user_item_matrix[i]
                    vec_j = self.user_item_matrix[j]
                    
                    # 只考虑都有评分的物品
                    mask = (vec_i != 0) & (vec_j != 0)
                    
                    if np.sum(mask) == 0:
                        sim = 0.0
                    else:
                        dot = np.dot(vec_i[mask], vec_j[mask])
                        norm_i = np.linalg.norm(vec_i[mask])
                        norm_j = np.linalg.norm(vec_j[mask])
                        sim = dot / (norm_i * norm_j + 1e-10)
                        
                elif self.similarity_metric == 'pearson':
                    # 皮尔逊相关系数
                    vec_i = self.user_item_matrix[i]
                    vec_j = self.user_item_matrix[j]
                    
                    mask = (vec_i != 0) & (vec_j != 0)
                    
                    if np.sum(mask) < 2:
                        sim = 0.0
                    else:
                        ratings_i = vec_i[mask]
                        ratings_j = vec_j[mask]
                        
                        mean_i = np.mean(ratings_i)
                        mean_j = np.mean(ratings_j)
                        
                        centered_i = ratings_i - mean_i
                        centered_j = ratings_j - mean_j
                        
                        numerator = np.sum(centered_i * centered_j)
                        denominator = np.sqrt(np.sum(centered_i ** 2) * np.sum(centered_j ** 2))
                        
                        sim = numerator / (denominator + 1e-10)
                        
                else:
                    sim = 0.0
                    
                similarity[i, j] = sim
                similarity[j, i] = sim
                
        self.user_similarity = similarity
        return similarity
    
    def fit(self, interactions: List[Tuple[Any, Any, float]],
            user_ids: Optional[List[Any]] = None,
            item_ids: Optional[List[Any]] = None) -> 'UserCF':
        """
        训练 UserCF 模型
        
        Args:
            interactions: 交互记录
            user_ids: 用户ID列表
            item_ids: 物品ID列表
            
        Returns:
            自身
        """
        # 提取所有用户和物品
        if user_ids is None:
            user_ids = [inter[0] for inter in interactions]
        if item_ids is None:
            item_ids = [inter[1] for inter in interactions]
            
        # 构建映射
        self.build_mappings(user_ids, item_ids)
        
        # 构建交互矩阵
        self.build_interaction_matrix(interactions)
        
        # 计算用户相似度
        self.compute_user_similarity()
        
        self.is_trained = True
        return self
    
    def predict(self, user_id: Any, item_id: Any) -> float:
        """
        预测评分
        
        Args:
            user_id: 用户ID
            item_id: 物品ID
            
        Returns:
            预测评分
        """
        if not self.is_trained:
            raise ValueError("模型尚未训练")
            
        if user_id not in self.user_id_map or item_id not in self.item_id_map:
            # 冷启动：返回平均评分
            if self.user_item_matrix is not None:
                return np.mean(self.user_item_matrix[self.user_item_matrix != 0])
            return 0.5
            
        u_idx = self.user_id_map[user_id]
        i_idx = self.item_id_map[item_id]
        
        # 找到对该物品有评分的用户
        users_with_rating = np.where(self.user_item_matrix[:, i_idx] != 0)[0]
        
        if len(users_with_rating) == 0:
            # 没有相似用户，返回用户平均评分
            user_ratings = self.user_item_matrix[u_idx]
            if np.sum(user_ratings != 0) > 0:
                return np.mean(user_ratings[user_ratings != 0])
            return 0.5
            
        # 计算这些用户与目标用户的相似度
        similarities = self.user_similarity[u_idx, users_with_rating]
        
        # 取最相似的 K 个用户
        top_k = min(self.n_neighbors, len(similarities))
        top_indices = np.argsort(similarities)[::-1][:top_k]
        
        # 加权平均
        weights = similarities[top_indices]
        weights = weights / (np.sum(weights) + 1e-10)
        
        neighbor_ratings = self.user_item_matrix[users_with_rating[top_indices], i_idx]
        
        # 用户评分偏差调整
        user_mean = np.mean(self.user_item_matrix[u_idx][self.user_item_matrix[u_idx] != 0])
        
        neighbor_means = []
        for idx in users_with_rating[top_indices]:
            neighbor_ratings_all = self.user_item_matrix[idx]
            neighbor_mean = np.mean(neighbor_ratings_all[neighbor_ratings_all != 0])
            neighbor_means.append(neighbor_mean)
            
        # 带偏差的预测
        prediction = user_mean + np.sum(weights * (neighbor_ratings - np.array(neighbor_means)))
        
        return np.clip(prediction, 0, 1)  # 限制在 0-1 范围内
    
    def recommend(self, user_id: Any, top_k: int = 10,
                  exclude_interacted: bool = True) -> List[Tuple[Any, float]]:
        """
        推荐物品
        
        Args:
            user_id: 用户ID
            top_k: 推荐数量
            exclude_interacted: 是否排除已交互物品
            
        Returns:
            (物品ID, 预测评分) 列表
        """
        if not self.is_trained:
            raise ValueError("模型尚未训练")
            
        if user_id not in self.user_id_map:
            return []  # 冷启动用户
            
        u_idx = self.user_id_map[user_id]
        
        # 获取所有未交互的物品
        if exclude_interacted:
            interacted_items = np.where(self.user_item_matrix[u_idx] != 0)[0]
            candidate_items = [
                i_idx for i_idx in range(len(self.item_id_map))
                if i_idx not in interacted_items
            ]
        else:
            candidate_items = list(range(len(self.item_id_map)))
            
        # 预测评分
        predictions = []
        for i_idx in candidate_items:
            item_id = self.reverse_item_map[i_idx]
            score = self.predict(user_id, item_id)
            predictions.append((item_id, score))
            
        # 排序
        predictions.sort(key=lambda x: x[1], reverse=True)
        
        return predictions[:top_k]


class ItemCF(CollaborativeFiltering):
    """
    基于物品的协同过滤
    """
    
    def __init__(self, n_neighbors: int = 20, similarity_metric: str = 'cosine',
                 config_path: Optional[str] = None):
        """
        初始化 ItemCF
        
        Args:
            n_neighbors: 邻居数量
            similarity_metric: 相似度度量
            config_path: 配置文件路径
        """
        super().__init__(config_path)
        
        self.n_neighbors = n_neighbors
        self.similarity_metric = similarity_metric
        
        # 物品相似度矩阵
        self.item_similarity: Optional[np.ndarray] = None
        
    def compute_item_similarity(self) -> np.ndarray:
        """
        计算物品相似度矩阵
        
        Returns:
            物品相似度矩阵
        """
        if self.user_item_matrix is None:
            raise ValueError("交互矩阵尚未构建")
            
        n_items = self.user_item_matrix.shape[1]
        similarity = np.zeros((n_items, n_items))
        
        # 转置矩阵（物品-用户矩阵）
        item_user_matrix = self.user_item_matrix.T
        
        for i in range(n_items):
            for j in range(i, n_items):
                if i == j:
                    similarity[i, j] = 1.0
                    continue
                    
                if self.similarity_metric == 'cosine':
                    vec_i = item_user_matrix[i]
                    vec_j = item_user_matrix[j]
                    
                    # 修正余弦相似度（考虑用户评分偏差）
                    # 这里使用简单的余弦相似度
                    mask = (vec_i != 0) & (vec_j != 0)
                    
                    if np.sum(mask) == 0:
                        sim = 0.0
                    else:
                        dot = np.dot(vec_i[mask], vec_j[mask])
                        norm_i = np.linalg.norm(vec_i[mask])
                        norm_j = np.linalg.norm(vec_j[mask])
                        sim = dot / (norm_i * norm_j + 1e-10)
                        
                else:
                    sim = 0.0
                    
                similarity[i, j] = sim
                similarity[j, i] = sim
                
        self.item_similarity = similarity
        return similarity
    
    def fit(self, interactions: List[Tuple[Any, Any, float]],
            user_ids: Optional[List[Any]] = None,
            item_ids: Optional[List[Any]] = None) -> 'ItemCF':
        """
        训练 ItemCF 模型
        """
        if user_ids is None:
            user_ids = [inter[0] for inter in interactions]
        if item_ids is None:
            item_ids = [inter[1] for inter in interactions]
            
        self.build_mappings(user_ids, item_ids)
        self.build_interaction_matrix(interactions)
        self.compute_item_similarity()
        
        self.is_trained = True
        return self
    
    def predict(self, user_id: Any, item_id: Any) -> float:
        """
        预测评分
        """
        if not self.is_trained:
            raise ValueError("模型尚未训练")
            
        if user_id not in self.user_id_map or item_id not in self.item_id_map:
            if self.user_item_matrix is not None:
                return np.mean(self.user_item_matrix[self.user_item_matrix != 0])
            return 0.5
            
        u_idx = self.user_id_map[user_id]
        i_idx = self.item_id_map[item_id]
        
        # 找到用户已交互的物品
        user_interacted = np.where(self.user_item_matrix[u_idx] != 0)[0]
        
        if len(user_interacted) == 0:
            # 用户没有任何交互
            return 0.5
            
        # 计算这些物品与目标物品的相似度
        similarities = self.item_similarity[i_idx, user_interacted]
        
        # 取最相似的 K 个物品
        top_k = min(self.n_neighbors, len(similarities))
        top_indices = np.argsort(similarities)[::-1][:top_k]
        
        # 加权平均
        weights = similarities[top_indices]
        weights = weights / (np.sum(weights) + 1e-10)
        
        user_ratings = self.user_item_matrix[u_idx, user_interacted[top_indices]]
        
        prediction = np.sum(weights * user_ratings)
        
        return np.clip(prediction, 0, 1)
    
    def recommend(self, user_id: Any, top_k: int = 10,
                  exclude_interacted: bool = True) -> List[Tuple[Any, float]]:
        """
        推荐物品
        """
        if not self.is_trained:
            raise ValueError("模型尚未训练")
            
        if user_id not in self.user_id_map:
            return []
            
        u_idx = self.user_id_map[user_id]
        
        if exclude_interacted:
            interacted_items = np.where(self.user_item_matrix[u_idx] != 0)[0]
            candidate_items = [
                i_idx for i_idx in range(len(self.item_id_map))
                if i_idx not in interacted_items
            ]
        else:
            candidate_items = list(range(len(self.item_id_map)))
            
        predictions = []
        for i_idx in candidate_items:
            item_id = self.reverse_item_map[i_idx]
            score = self.predict(user_id, item_id)
            predictions.append((item_id, score))
            
        predictions.sort(key=lambda x: x[1], reverse=True)
        
        return predictions[:top_k]


class MatrixFactorization(CollaborativeFiltering):
    """
    矩阵分解协同过滤
    使用 SVD 或 ALS 进行矩阵分解
    """
    
    def __init__(self, latent_dim: int = 64, learning_rate: float = 0.001,
                 n_epochs: int = 100, lambda_reg: float = 0.01,
                 config_path: Optional[str] = None):
        """
        初始化矩阵分解
        
        Args:
            latent_dim: 隐空间维度
            learning_rate: 学习率
            n_epochs: 训练轮数
            lambda_reg: 正则化系数
            config_path: 配置文件路径
        """
        super().__init__(config_path)
        
        self.latent_dim = latent_dim
        self.learning_rate = learning_rate
        self.n_epochs = n_epochs
        self.lambda_reg = lambda_reg
        
        # 用户和物品隐向量
        self.user_factors: Optional[np.ndarray] = None
        self.item_factors: Optional[np.ndarray] = None
        
        # 偏置项
        self.global_bias: float = 0.0
        self.user_bias: Optional[np.ndarray] = None
        self.item_bias: Optional[np.ndarray] = None
        
    def initialize_factors(self, n_users: int, n_items: int) -> None:
        """
        初始化隐向量和偏置
        
        Args:
            n_users: 用户数量
            n_items: 物品数量
        """
        # 小随机初始化
        self.user_factors = np.random.randn(n_users, self.latent_dim) * 0.1
        self.item_factors = np.random.randn(n_items, self.latent_dim) * 0.1
        
        self.user_bias = np.zeros(n_users)
        self.item_bias = np.zeros(n_items)
        
    def fit(self, interactions: List[Tuple[Any, Any, float]],
            user_ids: Optional[List[Any]] = None,
            item_ids: Optional[List[Any]] = None) -> 'MatrixFactorization':
        """
        训练矩阵分解模型
        
        Args:
            interactions: 交互记录
            user_ids: 用户ID列表
            item_ids: 物品ID列表
            
        Returns:
            自身
        """
        if user_ids is None:
            user_ids = [inter[0] for inter in interactions]
        if item_ids is None:
            item_ids = [inter[1] for inter in interactions]
            
        self.build_mappings(user_ids, item_ids)
        self.build_interaction_matrix(interactions)
        
        n_users = len(self.user_id_map)
        n_items = len(self.item_id_map)
        
        # 初始化
        self.initialize_factors(n_users, n_items)
        
        # 计算全局平均
        non_zero_mask = self.user_item_matrix != 0
        if np.sum(non_zero_mask) > 0:
            self.global_bias = np.mean(self.user_item_matrix[non_zero_mask])
        else:
            self.global_bias = 0.5
            
        # 训练（使用 SGD）
        from tqdm import tqdm
        
        # 提取有评分的样本
        user_indices, item_indices = np.where(non_zero_mask)
        ratings = self.user_item_matrix[user_indices, item_indices]
        
        n_samples = len(ratings)
        
        for epoch in tqdm(range(self.n_epochs), desc="矩阵分解训练"):
            # 随机打乱
            indices = np.random.permutation(n_samples)
            
            for idx in indices:
                u = user_indices[idx]
                i = item_indices[idx]
                r = ratings[idx]
                
                # 预测
                prediction = (self.global_bias +
                             self.user_bias[u] +
                             self.item_bias[i] +
                             np.dot(self.user_factors[u], self.item_factors[i]))
                
                # 误差
                error = r - prediction
                
                # 更新偏置
                self.user_bias[u] += self.learning_rate * (error - self.lambda_reg * self.user_bias[u])
                self.item_bias[i] += self.learning_rate * (error - self.lambda_reg * self.item_bias[i])
                
                # 更新隐向量
                user_factor_old = self.user_factors[u].copy()
                self.user_factors[u] += self.learning_rate * (
                    error * self.item_factors[i] - self.lambda_reg * self.user_factors[u]
                )
                self.item_factors[i] += self.learning_rate * (
                    error * user_factor_old - self.lambda_reg * self.item_factors[i]
                )
                
        self.is_trained = True
        return self
    
    def predict(self, user_id: Any, item_id: Any) -> float:
        """
        预测评分
        """
        if not self.is_trained:
            raise ValueError("模型尚未训练")
            
        if user_id not in self.user_id_map or item_id not in self.item_id_map:
            return self.global_bias
            
        u_idx = self.user_id_map[user_id]
        i_idx = self.item_id_map[item_id]
        
        prediction = (self.global_bias +
                     self.user_bias[u_idx] +
                     self.item_bias[i_idx] +
                     np.dot(self.user_factors[u_idx], self.item_factors[i_idx]))
        
        return np.clip(prediction, 0, 1)
    
    def recommend(self, user_id: Any, top_k: int = 10,
                  exclude_interacted: bool = True) -> List[Tuple[Any, float]]:
        """
        推荐物品
        """
        if not self.is_trained:
            raise ValueError("模型尚未训练")
            
        if user_id not in self.user_id_map:
            return []
            
        u_idx = self.user_id_map[user_id]
        
        # 向量化计算所有物品的预测评分
        predictions = (self.global_bias +
                      self.user_bias[u_idx] +
                      self.item_bias +
                      np.dot(self.item_factors, self.user_factors[u_idx]))
        
        predictions = np.clip(predictions, 0, 1)
        
        if exclude_interacted:
            interacted_items = np.where(self.user_item_matrix[u_idx] != 0)[0]
            predictions[interacted_items] = -1.0  # 设为最低分
            
        # 排序
        top_indices = np.argsort(predictions)[::-1][:top_k]
        
        results = []
        for i_idx in top_indices:
            if predictions[i_idx] >= 0:  # 排除已交互的
                item_id = self.reverse_item_map[i_idx]
                results.append((item_id, predictions[i_idx]))
                
        return results
