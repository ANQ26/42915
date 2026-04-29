import numpy as np
from typing import Dict, List, Tuple, Any, Optional, Callable
from abc import ABC, abstractmethod
import yaml


class BaseClustering(ABC):
    """
    聚类算法基类
    """
    
    def __init__(self, config_path: Optional[str] = None):
        """
        初始化聚类器
        
        Args:
            config_path: 配置文件路径
        """
        self.config = self._load_config(config_path)
        
        self.algorithm = self.config['clustering']['algorithm']
        self.n_clusters = self.config['clustering']['n_clusters']
        self.max_iter = self.config['clustering']['max_iter']
        self.random_state = self.config['clustering']['random_state']
        
        # 聚类结果
        self.labels_: Optional[np.ndarray] = None
        self.cluster_centers_: Optional[np.ndarray] = None
        self.is_fitted = False
        
    def _load_config(self, config_path: Optional[str]) -> Dict:
        """
        加载配置文件
        """
        default_config = {
            'clustering': {
                'algorithm': 'kmeans',
                'n_clusters': 20,
                'max_iter': 300,
                'random_state': 42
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
    
    @abstractmethod
    def fit(self, X: np.ndarray) -> 'BaseClustering':
        """
        训练聚类模型
        
        Args:
            X: 特征矩阵
            
        Returns:
            自身
        """
        pass
    
    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        预测样本所属簇
        
        Args:
            X: 特征矩阵
            
        Returns:
            簇标签
        """
        pass
    
    def fit_predict(self, X: np.ndarray) -> np.ndarray:
        """
        训练并预测
        
        Args:
            X: 特征矩阵
            
        Returns:
            簇标签
        """
        self.fit(X)
        return self.predict(X)
    
    def get_cluster_info(self) -> Dict[int, Dict[str, Any]]:
        """
        获取每个簇的统计信息
        
        Returns:
            簇信息字典
        """
        if not self.is_fitted:
            raise ValueError("模型尚未训练")
            
        cluster_info = {}
        unique_labels = np.unique(self.labels_)
        
        for label in unique_labels:
            if label == -1:  # DBSCAN 噪声点
                continue
                
            mask = (self.labels_ == label)
            count = np.sum(mask)
            
            cluster_info[label] = {
                'size': count,
                'center': self.cluster_centers_[label] if self.cluster_centers_ is not None else None
            }
            
        return cluster_info
    
    def compute_silhouette_score(self, X: np.ndarray) -> float:
        """
        计算轮廓系数
        
        Args:
            X: 特征矩阵
            
        Returns:
            轮廓系数
        """
        from sklearn.metrics import silhouette_score
        return silhouette_score(X, self.labels_)
    
    def save_model(self, path: str) -> None:
        """
        保存聚类模型
        """
        import pickle
        data = {
            'labels_': self.labels_,
            'cluster_centers_': self.cluster_centers_,
            'config': self.config,
            'is_fitted': self.is_fitted
        }
        with open(path, 'wb') as f:
            pickle.dump(data, f)
    
    def load_model(self, path: str) -> None:
        """
        加载聚类模型
        """
        import pickle
        with open(path, 'rb') as f:
            data = pickle.load(f)
            
        self.labels_ = data.get('labels_')
        self.cluster_centers_ = data.get('cluster_centers_')
        self.config = data.get('config', self.config)
        self.is_fitted = data.get('is_fitted', False)


class KMeansClustering(BaseClustering):
    """
    K-Means 聚类
    """
    
    def __init__(self, n_clusters: int = 20, max_iter: int = 300,
                 random_state: int = 42, config_path: Optional[str] = None):
        """
        初始化 K-Means
        
        Args:
            n_clusters: 聚类数量
            max_iter: 最大迭代次数
            random_state: 随机种子
            config_path: 配置文件路径
        """
        super().__init__(config_path)
        
        if n_clusters != 20:
            self.n_clusters = n_clusters
        if max_iter != 300:
            self.max_iter = max_iter
        if random_state != 42:
            self.random_state = random_state
            
    def fit(self, X: np.ndarray) -> 'KMeansClustering':
        """
        训练 K-Means
        
        Args:
            X: 特征矩阵 (n_samples, n_features)
            
        Returns:
            自身
        """
        np.random.seed(self.random_state)
        
        n_samples, n_features = X.shape
        
        # 随机初始化簇中心
        indices = np.random.choice(n_samples, self.n_clusters, replace=False)
        self.cluster_centers_ = X[indices].copy()
        
        for iteration in range(self.max_iter):
            # 计算每个样本到簇中心的距离
            distances = self._compute_distances(X, self.cluster_centers_)
            
            # 分配到最近的簇
            new_labels = np.argmin(distances, axis=1)
            
            # 更新簇中心
            new_centers = np.zeros_like(self.cluster_centers_)
            for i in range(self.n_clusters):
                mask = (new_labels == i)
                if np.sum(mask) > 0:
                    new_centers[i] = np.mean(X[mask], axis=0)
                else:
                    # 空簇，随机重新初始化
                    new_centers[i] = X[np.random.choice(n_samples)]
                    
            # 检查收敛
            if np.allclose(self.cluster_centers_, new_centers):
                break
                
            self.cluster_centers_ = new_centers
            self.labels_ = new_labels
            
        self.is_fitted = True
        return self
    
    def _compute_distances(self, X: np.ndarray, centers: np.ndarray) -> np.ndarray:
        """
        计算样本到簇中心的欧氏距离
        
        Args:
            X: 样本矩阵
            centers: 簇中心矩阵
            
        Returns:
            距离矩阵 (n_samples, n_clusters)
        """
        n_samples = X.shape[0]
        n_clusters = centers.shape[0]
        
        # 向量化计算
        X_expanded = np.expand_dims(X, axis=1)  # (n, 1, d)
        centers_expanded = np.expand_dims(centers, axis=0)  # (1, k, d)
        
        distances = np.sqrt(np.sum((X_expanded - centers_expanded) ** 2, axis=2))
        return distances
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        预测样本所属簇
        
        Args:
            X: 特征矩阵
            
        Returns:
            簇标签
        """
        if not self.is_fitted:
            raise ValueError("模型尚未训练")
            
        distances = self._compute_distances(X, self.cluster_centers_)
        return np.argmin(distances, axis=1)
    
    def compute_inertia(self, X: np.ndarray) -> float:
        """
        计算惯性（簇内平方和）
        
        Args:
            X: 特征矩阵
            
        Returns:
            惯性值
        """
        if not self.is_fitted:
            raise ValueError("模型尚未训练")
            
        distances = self._compute_distances(X, self.cluster_centers_)
        min_distances = np.min(distances, axis=1)
        return np.sum(min_distances ** 2)


class UserClustering(KMeansClustering):
    """
    用户聚类
    基于用户偏好特征进行聚类
    """
    
    def __init__(self, n_clusters: int = 20, config_path: Optional[str] = None):
        """
        初始化用户聚类器
        
        Args:
            n_clusters: 聚类数量
            config_path: 配置文件路径
        """
        super().__init__(n_clusters=n_clusters, config_path=config_path)
        
        # 用户到簇的映射
        self.user_cluster_map: Dict[Any, int] = {}
        
    def fit_users(self, user_features: Dict[Any, np.ndarray]) -> 'UserClustering':
        """
        训练用户聚类
        
        Args:
            user_features: 用户ID到特征向量的映射
            
        Returns:
            自身
        """
        user_ids = list(user_features.keys())
        X = np.array([user_features[uid] for uid in user_ids])
        
        # 训练
        self.fit(X)
        
        # 建立用户到簇的映射
        for i, uid in enumerate(user_ids):
            self.user_cluster_map[uid] = self.labels_[i]
            
        return self
    
    def get_similar_users(self, user_id: Any, user_features: Dict[Any, np.ndarray],
                          top_k: int = 10) -> List[Tuple[Any, float]]:
        """
        获取相似用户
        
        Args:
            user_id: 目标用户ID
            user_features: 用户特征字典
            top_k: 返回前 K 个相似用户
            
        Returns:
            (用户ID, 相似度) 列表
        """
        if user_id not in self.user_cluster_map:
            # 预测新用户的簇
            if user_id in user_features:
                feature = user_features[user_id].reshape(1, -1)
                cluster = self.predict(feature)[0]
            else:
                return []
        else:
            cluster = self.user_cluster_map[user_id]
            
        # 找到同一簇的所有用户
        cluster_users = [uid for uid, c in self.user_cluster_map.items() if c == cluster and uid != user_id]
        
        if not cluster_users:
            return []
            
        # 计算相似度
        target_feature = user_features[user_id]
        similarities = []
        
        for uid in cluster_users:
            feature = user_features[uid]
            # 余弦相似度
            sim = np.dot(target_feature, feature) / (
                np.linalg.norm(target_feature) * np.linalg.norm(feature) + 1e-10
            )
            similarities.append((uid, sim))
            
        # 排序
        similarities.sort(key=lambda x: x[1], reverse=True)
        return similarities[:top_k]
    
    def get_cluster_preferences(self, user_features: Dict[Any, np.ndarray],
                                user_interactions: Dict[Any, List[Any]]) -> Dict[int, np.ndarray]:
        """
        计算每个簇的偏好模式
        
        Args:
            user_features: 用户特征
            user_interactions: 用户交互记录
            
        Returns:
            簇偏好模式
        """
        cluster_preferences = {}
        
        for cluster in range(self.n_clusters):
            cluster_users = [uid for uid, c in self.user_cluster_map.items() if c == cluster]
            
            if not cluster_users:
                continue
                
            # 聚合簇内用户的交互
            all_interactions = []
            for uid in cluster_users:
                if uid in user_interactions:
                    all_interactions.extend(user_interactions[uid])
                    
            # 聚合特征
            cluster_features = np.array([user_features[uid] for uid in cluster_users])
            cluster_preferences[cluster] = np.mean(cluster_features, axis=0)
            
        return cluster_preferences


class ContentClustering(KMeansClustering):
    """
    内容聚类
    基于内容特征进行聚类
    """
    
    def __init__(self, n_clusters: int = 50, config_path: Optional[str] = None):
        """
        初始化内容聚类器
        
        Args:
            n_clusters: 聚类数量
            config_path: 配置文件路径
        """
        super().__init__(n_clusters=n_clusters, config_path=config_path)
        
        # 内容到簇的映射
        self.content_cluster_map: Dict[Any, int] = {}
        
        # 内容类型分组
        self.content_type_clusters: Dict[str, List[int]] = {}
        
    def fit_contents(self, content_features: Dict[Any, np.ndarray],
                     content_types: Optional[Dict[Any, str]] = None) -> 'ContentClustering':
        """
        训练内容聚类
        
        Args:
            content_features: 内容ID到特征向量的映射
            content_types: 内容ID到类型的映射（可选）
            
        Returns:
            自身
        """
        content_ids = list(content_features.keys())
        X = np.array([content_features[cid] for cid in content_ids])
        
        # 训练
        self.fit(X)
        
        # 建立内容到簇的映射
        for i, cid in enumerate(content_ids):
            self.content_cluster_map[cid] = self.labels_[i]
            
        # 如果有类型信息，按类型分组
        if content_types:
            for cid, ctype in content_types.items():
                if ctype not in self.content_type_clusters:
                    self.content_type_clusters[ctype] = []
                    
                if cid in self.content_cluster_map:
                    cluster = self.content_cluster_map[cid]
                    if cluster not in self.content_type_clusters[ctype]:
                        self.content_type_clusters[ctype].append(cluster)
                        
        return self
    
    def get_similar_contents(self, content_id: Any, content_features: Dict[Any, np.ndarray],
                             top_k: int = 10, content_type: Optional[str] = None) -> List[Tuple[Any, float]]:
        """
        获取相似内容
        
        Args:
            content_id: 目标内容ID
            content_features: 内容特征字典
            top_k: 返回前 K 个相似内容
            content_type: 限制内容类型（可选）
            
        Returns:
            (内容ID, 相似度) 列表
        """
        if content_id not in self.content_cluster_map:
            return []
            
        cluster = self.content_cluster_map[content_id]
        
        # 找到同一簇的所有内容
        cluster_contents = [
            cid for cid, c in self.content_cluster_map.items()
            if c == cluster and cid != content_id
        ]
        
        if content_type:
            # 过滤类型
            cluster_contents = [
                cid for cid in cluster_contents
                if cid in self.content_cluster_map  # 简单过滤
            ]
            
        if not cluster_contents:
            return []
            
        # 计算相似度
        target_feature = content_features[content_id]
        similarities = []
        
        for cid in cluster_contents:
            feature = content_features[cid]
            # 余弦相似度
            sim = np.dot(target_feature, feature) / (
                np.linalg.norm(target_feature) * np.linalg.norm(feature) + 1e-10
            )
            similarities.append((cid, sim))
            
        # 排序
        similarities.sort(key=lambda x: x[1], reverse=True)
        return similarities[:top_k]
    
    def get_cluster_contents(self, cluster: int) -> List[Any]:
        """
        获取指定簇的所有内容
        
        Args:
            cluster: 簇索引
            
        Returns:
            内容ID列表
        """
        return [cid for cid, c in self.content_cluster_map.items() if c == cluster]


class HybridClustering:
    """
    混合聚类
    结合用户聚类和内容聚类
    """
    
    def __init__(self, n_user_clusters: int = 20, n_content_clusters: int = 50,
                 config_path: Optional[str] = None):
        """
        初始化混合聚类器
        
        Args:
            n_user_clusters: 用户聚类数量
            n_content_clusters: 内容聚类数量
            config_path: 配置文件路径
        """
        self.user_clustering = UserClustering(n_clusters=n_user_clusters, config_path=config_path)
        self.content_clustering = ContentClustering(n_clusters=n_content_clusters, config_path=config_path)
        
        # 用户簇-内容簇偏好矩阵
        self.user_content_preference: Dict[int, Dict[int, float]] = {}
        
    def fit(self, user_features: Dict[Any, np.ndarray],
            content_features: Dict[Any, np.ndarray],
            user_interactions: Dict[Any, List[Any]],
            content_types: Optional[Dict[Any, str]] = None) -> 'HybridClustering':
        """
        训练混合聚类
        
        Args:
            user_features: 用户特征
            content_features: 内容特征
            user_interactions: 用户交互记录
            content_types: 内容类型
            
        Returns:
            自身
        """
        # 训练用户聚类
        self.user_clustering.fit_users(user_features)
        
        # 训练内容聚类
        self.content_clustering.fit_contents(content_features, content_types)
        
        # 计算用户簇-内容簇偏好矩阵
        self._compute_preference_matrix(user_interactions)
        
        return self
    
    def _compute_preference_matrix(self, user_interactions: Dict[Any, List[Any]]) -> None:
        """
        计算用户簇-内容簇偏好矩阵
        
        Args:
            user_interactions: 用户交互记录
        """
        # 统计每个用户簇对每个内容簇的交互次数
        cluster_interactions: Dict[int, Dict[int, int]] = {}
        
        for user_id, contents in user_interactions.items():
            if user_id not in self.user_clustering.user_cluster_map:
                continue
                
            user_cluster = self.user_clustering.user_cluster_map[user_id]
            
            if user_cluster not in cluster_interactions:
                cluster_interactions[user_cluster] = {}
                
            for content_id in contents:
                if content_id not in self.content_clustering.content_cluster_map:
                    continue
                    
                content_cluster = self.content_clustering.content_cluster_map[content_id]
                cluster_interactions[user_cluster][content_cluster] = \
                    cluster_interactions[user_cluster].get(content_cluster, 0) + 1
                    
        # 转换为偏好分数（归一化）
        for user_cluster, content_counts in cluster_interactions.items():
            total = sum(content_counts.values())
            if total > 0:
                self.user_content_preference[user_cluster] = {
                    content_cluster: count / total
                    for content_cluster, count in content_counts.items()
                }
                
    def get_recommended_clusters(self, user_id: Any, top_k: int = 5) -> List[Tuple[int, float]]:
        """
        获取推荐的内容簇
        
        Args:
            user_id: 用户ID
            top_k: 返回前 K 个簇
            
        Returns:
            (内容簇, 偏好分数) 列表
        """
        if user_id not in self.user_clustering.user_cluster_map:
            return []
            
        user_cluster = self.user_clustering.user_cluster_map[user_id]
        
        if user_cluster not in self.user_content_preference:
            return []
            
        preferences = self.user_content_preference[user_cluster]
        sorted_prefs = sorted(preferences.items(), key=lambda x: x[1], reverse=True)
        
        return sorted_prefs[:top_k]
