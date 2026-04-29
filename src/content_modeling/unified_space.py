import numpy as np
from typing import Dict, List, Tuple, Any, Optional, Union


class UnifiedFeatureSpace:
    """
    统一特征空间
    管理不同类型内容的特征对齐和融合
    """
    
    def __init__(self, embedding_dim: int = 128,
                 n_content_types: int = 4):
        """
        初始化统一特征空间
        
        Args:
            embedding_dim: 嵌入维度
            n_content_types: 内容类型数量
        """
        self.embedding_dim = embedding_dim
        self.n_content_types = n_content_types
        
        # 类型特定投影矩阵（将各类型特征投影到统一空间）
        self.type_projections: Dict[str, np.ndarray] = {}
        self.type_biases: Dict[str, np.ndarray] = {}
        
        # 类型到索引的映射
        self.type_to_idx: Dict[str, int] = {
            'cultural_creative': 0,
            'learning_resource': 1,
            'short_video': 2,
            'interest_expansion': 3
        }
        
        # 内容特征存储
        self.content_features: Dict[str, Tuple[np.ndarray, np.ndarray, str]] = {}
        
        # 相似度计算缓存
        self._similarity_cache: Dict[str, np.ndarray] = {}
        
    def initialize_projections(self, type_input_dims: Dict[str, int]) -> None:
        """
        初始化各类型的投影矩阵
        
        Args:
            type_input_dims: 各类型的输入维度字典
        """
        for content_type, input_dim in type_input_dims.items():
            # He 初始化
            self.type_projections[content_type] = np.random.randn(input_dim, self.embedding_dim) * np.sqrt(2.0 / input_dim)
            self.type_biases[content_type] = np.zeros((1, self.embedding_dim))
            
    def project_to_unified(self, type_specific_features: np.ndarray,
                           content_type: str) -> np.ndarray:
        """
        将类型特定特征投影到统一空间
        
        Args:
            type_specific_features: 类型特定特征
            content_type: 内容类型
            
        Returns:
            统一空间特征
        """
        if content_type not in self.type_projections:
            # 动态初始化
            input_dim = type_specific_features.shape[0] if type_specific_features.ndim == 1 else type_specific_features.shape[1]
            self.type_projections[content_type] = np.random.randn(input_dim, self.embedding_dim) * np.sqrt(2.0 / input_dim)
            self.type_biases[content_type] = np.zeros((1, self.embedding_dim))
            
        # 投影
        if type_specific_features.ndim == 1:
            type_specific_features = type_specific_features.reshape(1, -1)
            
        unified = np.dot(type_specific_features, self.type_projections[content_type]) + self.type_biases[content_type]
        
        return unified.flatten() if unified.shape[0] == 1 else unified
    
    def register_content(self, content_id: str,
                         type_specific_features: np.ndarray,
                         content_type: str,
                         unified_features: Optional[np.ndarray] = None) -> None:
        """
        注册内容到统一空间
        
        Args:
            content_id: 内容ID
            type_specific_features: 类型特定特征
            content_type: 内容类型
            unified_features: 统一空间特征（可选，不提供则自动投影）
        """
        if unified_features is None:
            unified_features = self.project_to_unified(type_specific_features, content_type)
            
        self.content_features[content_id] = (type_specific_features, unified_features, content_type)
        
        # 清除缓存
        self._similarity_cache.clear()
        
    def batch_register(self, contents: List[Dict[str, Any]],
                       id_key: str = 'id',
                       features_key: str = 'features',
                       type_key: str = 'type') -> None:
        """
        批量注册内容
        
        Args:
            contents: 内容数据列表
            id_key: ID 字段名
            features_key: 特征字段名
            type_key: 类型字段名
        """
        for content in contents:
            content_id = content[id_key]
            features = content[features_key]
            ctype = content[type_key]
            self.register_content(content_id, features, ctype)
            
    def get_content_features(self, content_id: str) -> Optional[Tuple[np.ndarray, np.ndarray, str]]:
        """
        获取内容特征
        
        Args:
            content_id: 内容ID
            
        Returns:
            (类型特定特征, 统一特征, 类型) 或 None
        """
        return self.content_features.get(content_id)
    
    def get_unified_features(self, content_ids: List[str]) -> np.ndarray:
        """
        批量获取统一特征
        
        Args:
            content_ids: 内容ID列表
            
        Returns:
            统一特征矩阵
        """
        features = []
        for cid in content_ids:
            if cid in self.content_features:
                _, unified, _ = self.content_features[cid]
                features.append(unified)
            else:
                features.append(np.zeros(self.embedding_dim))
                
        return np.array(features)
    
    def compute_similarity(self, content_id1: str, content_id2: str,
                           metric: str = 'cosine') -> float:
        """
        计算两个内容的相似度
        
        Args:
            content_id1: 内容ID1
            content_id2: 内容ID2
            metric: 相似度度量 ('cosine', 'euclidean')
            
        Returns:
            相似度分数
        """
        if content_id1 not in self.content_features or content_id2 not in self.content_features:
            return 0.0
            
        _, u1, _ = self.content_features[content_id1]
        _, u2, _ = self.content_features[content_id2]
        
        if metric == 'cosine':
            norm1 = np.linalg.norm(u1)
            norm2 = np.linalg.norm(u2)
            if norm1 == 0 or norm2 == 0:
                return 0.0
            return np.dot(u1, u2) / (norm1 * norm2)
        else:  # euclidean
            distance = np.linalg.norm(u1 - u2)
            return 1.0 / (1.0 + distance)
        
    def find_similar_contents(self, query_content_id: str,
                              top_k: int = 10,
                              content_types: Optional[List[str]] = None,
                              metric: str = 'cosine') -> List[Tuple[str, float]]:
        """
        查找相似内容
        
        Args:
            query_content_id: 查询内容ID
            top_k: 返回数量
            content_types: 限制内容类型（可选）
            metric: 相似度度量
            
        Returns:
            (内容ID, 相似度) 列表
        """
        if query_content_id not in self.content_features:
            return []
            
        _, query_unified, _ = self.content_features[query_content_id]
        
        similarities = []
        
        for cid, (_, unified, ctype) in self.content_features.items():
            if cid == query_content_id:
                continue
                
            # 类型过滤
            if content_types and ctype not in content_types:
                continue
                
            # 计算相似度
            if metric == 'cosine':
                norm_q = np.linalg.norm(query_unified)
                norm_c = np.linalg.norm(unified)
                if norm_q == 0 or norm_c == 0:
                    sim = 0.0
                else:
                    sim = np.dot(query_unified, unified) / (norm_q * norm_c)
            else:
                distance = np.linalg.norm(query_unified - unified)
                sim = 1.0 / (1.0 + distance)
                
            similarities.append((cid, sim))
            
        # 排序
        similarities.sort(key=lambda x: x[1], reverse=True)
        
        return similarities[:top_k]
    
    def get_contents_by_type(self, content_type: str) -> List[str]:
        """
        获取指定类型的所有内容ID
        
        Args:
            content_type: 内容类型
            
        Returns:
            内容ID列表
        """
        return [
            cid for cid, (_, _, ctype) in self.content_features.items()
            if ctype == content_type
        ]
    
    def compute_content_centers(self) -> Dict[str, np.ndarray]:
        """
        计算各类型内容的中心向量
        
        Returns:
            类型到中心向量的映射
        """
        centers: Dict[str, np.ndarray] = {}
        counts: Dict[str, int] = {}
        
        for cid, (_, unified, ctype) in self.content_features.items():
            if ctype not in centers:
                centers[ctype] = np.zeros(self.embedding_dim)
                counts[ctype] = 0
                
            centers[ctype] += unified
            counts[ctype] += 1
            
        # 平均
        for ctype in centers:
            centers[ctype] /= counts[ctype]
            
        return centers
    
    def fuse_features(self, content_ids: List[str],
                      weights: Optional[List[float]] = None) -> np.ndarray:
        """
        融合多个内容的特征
        
        Args:
            content_ids: 内容ID列表
            weights: 权重列表（可选）
            
        Returns:
            融合后的特征向量
        """
        if not content_ids:
            return np.zeros(self.embedding_dim)
            
        if weights is None:
            weights = [1.0] * len(content_ids)
            
        # 归一化权重
        weights = np.array(weights)
        weights = weights / np.sum(weights)
        
        # 加权平均
        fused = np.zeros(self.embedding_dim)
        for cid, w in zip(content_ids, weights):
            if cid in self.content_features:
                _, unified, _ = self.content_features[cid]
                fused += w * unified
                
        return fused
    
    def save_space(self, path: str) -> None:
        """
        保存统一特征空间
        """
        import pickle
        data = {
            'embedding_dim': self.embedding_dim,
            'type_projections': self.type_projections,
            'type_biases': self.type_biases,
            'content_features': self.content_features
        }
        with open(path, 'wb') as f:
            pickle.dump(data, f)
            
    def load_space(self, path: str) -> None:
        """
        加载统一特征空间
        """
        import pickle
        with open(path, 'rb') as f:
            data = pickle.load(f)
            
        self.embedding_dim = data.get('embedding_dim', self.embedding_dim)
        self.type_projections = data.get('type_projections', {})
        self.type_biases = data.get('type_biases', {})
        self.content_features = data.get('content_features', {})
