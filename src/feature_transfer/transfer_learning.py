import numpy as np
from typing import Dict, List, Tuple, Any, Optional, Callable
from abc import ABC, abstractmethod
import yaml


class FeatureTransfer:
    """
    特征自适应迁移模块
    实现跨用户、跨领域的特征迁移学习
    """
    
    def __init__(self, config_path: Optional[str] = None):
        """
        初始化特征迁移模块
        
        Args:
            config_path: 配置文件路径
        """
        self.config = self._load_config(config_path)
        
        self.adaptation_lr = self.config['feature_transfer']['adaptation_lr']
        self.num_adaptation_steps = self.config['feature_transfer']['num_adaptation_steps']
        self.lambda_reg = self.config['feature_transfer']['lambda_reg']
        
        # 源域和目标域统计量
        self.source_stats: Dict[str, Any] = {}
        self.target_stats: Dict[str, Any] = {}
        
        # 迁移矩阵
        self.transfer_matrix: Optional[np.ndarray] = None
        
        # 特征对齐参数
        self.alignment_params: Dict[str, Any] = {}
        
    def _load_config(self, config_path: Optional[str]) -> Dict:
        """
        加载配置文件
        """
        default_config = {
            'feature_transfer': {
                'adaptation_lr': 0.005,
                'num_adaptation_steps': 10,
                'lambda_reg': 0.01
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
    
    def compute_source_statistics(self, source_features: np.ndarray,
                                   source_labels: Optional[np.ndarray] = None) -> Dict[str, Any]:
        """
        计算源域统计量
        
        Args:
            source_features: 源域特征
            source_labels: 源域标签
            
        Returns:
            统计量字典
        """
        stats = {
            'mean': np.mean(source_features, axis=0),
            'std': np.std(source_features, axis=0),
            'cov': np.cov(source_features.T),
            'n_samples': source_features.shape[0],
            'n_features': source_features.shape[1]
        }
        
        if source_labels is not None:
            unique_labels = np.unique(source_labels)
            class_stats = {}
            for label in unique_labels:
                mask = (source_labels == label)
                class_features = source_features[mask]
                class_stats[label] = {
                    'mean': np.mean(class_features, axis=0),
                    'std': np.std(class_features, axis=0),
                    'count': len(class_features)
                }
            stats['class_stats'] = class_stats
            
        self.source_stats = stats
        return stats
    
    def compute_target_statistics(self, target_features: np.ndarray,
                                   target_labels: Optional[np.ndarray] = None) -> Dict[str, Any]:
        """
        计算目标域统计量
        
        Args:
            target_features: 目标域特征
            target_labels: 目标域标签
            
        Returns:
            统计量字典
        """
        stats = {
            'mean': np.mean(target_features, axis=0),
            'std': np.std(target_features, axis=0),
            'cov': np.cov(target_features.T),
            'n_samples': target_features.shape[0],
            'n_features': target_features.shape[1]
        }
        
        if target_labels is not None:
            unique_labels = np.unique(target_labels)
            class_stats = {}
            for label in unique_labels:
                mask = (target_labels == label)
                class_features = target_features[mask]
                class_stats[label] = {
                    'mean': np.mean(class_features, axis=0),
                    'std': np.std(class_features, axis=0),
                    'count': len(class_features)
                }
            stats['class_stats'] = class_stats
            
        self.target_stats = stats
        return stats
    
    def z_score_normalize(self, features: np.ndarray, mean: Optional[np.ndarray] = None,
                       std: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Z-score 标准化
        
        Args:
            features: 输入特征
            mean: 均值（可选）
            std: 标准差（可选）
            
        Returns:
            标准化后的特征
        """
        if mean is None:
            mean = np.mean(features, axis=0)
        if std is None:
            std = np.std(features, axis=0)
            
        # 避免除以零
        std = np.where(std == 0, 1.0, std)
        
        return (features - mean) / std
    
    def instance_weighting(self, source_features: np.ndarray, target_features: np.ndarray,
                       kernel_width: float = 1.0) -> np.ndarray:
        """
        实例重要性加权
        使用核密度估计计算源域样本权重
        
        Args:
            source_features: 源域特征
            target_features: 目标域特征
            kernel_width: 核宽度
            
        Returns:
            源域样本权重
        """
        n_source = source_features.shape[0]
        n_target = target_features.shape[0]
        
        # 计算源域和目标域之间的距离
        from scipy.spatial.distance import cdist
        distances = cdist(source_features, target_features, metric='euclidean')
        
        # 高斯核密度估计
        kernel_matrix = np.exp(-distances ** 2 / (2 * kernel_width ** 2))
        
        # 计算权重：源域样本与目标域的相似度
        weights = np.mean(kernel_matrix, axis=1)
        weights = weights / np.sum(weights) * n_source
        
        return weights
    
    def transfer_component_analysis(self, source_features: np.ndarray,
                                    target_features: np.ndarray,
                                    n_components: int = 50,
                                    lambda_param: float = 1.0) -> Tuple[np.ndarray, np.ndarray]:
        """
        迁移成分分析 (TCA)
        通过核方法最小化源域和目标域的分布差异
        
        Args:
            source_features: 源域特征
            target_features: 目标域特征
            n_components: 投影维度
            lambda_param: 正则化参数
            
        Returns:
            投影后的源域特征和目标域特征
        """
        from scipy.linalg import eigh
        from scipy.spatial.distance import cdist
        
        n_source = source_features.shape[0]
        n_target = target_features.shape[0]
        n_total = n_source + n_target
        
        # 合并数据
        all_features = np.vstack([source_features, target_features])
        
        # 计算 RBF 核矩阵
        sigma = np.median(cdist(all_features, all_features))
        K = np.exp(-cdist(all_features, all_features) ** 2 / (2 * sigma ** 2))
        
        # 构造 MMD 矩阵 L
        L = np.zeros((n_total, n_total))
        L[:n_source, :n_source] = 1.0 / (n_source ** 2)
        L[:n_source, n_source:] = -1.0 / (n_source * n_target)
        L[n_source:, :n_source] = -1.0 / (n_source * n_target)
        L[n_source:, n_source:] = 1.0 / (n_target ** 2)
        
        # 中心化矩阵 H
        H = np.eye(n_total) - 1.0 / n_total * np.ones((n_total, n_total))
        
        # 求解广义特征值问题
        # max trace(W^T K L K W) / trace(W^T K H K W + lambda * I)
        
        # 简化实现：使用线性核
        X = all_features
        
        # 构造目标矩阵
        M = np.dot(np.dot(X.T, L), X)
        N = np.dot(np.dot(X.T, H), X) + lambda_param * np.eye(X.shape[1])
        
        # 求解广义特征值
        eigenvalues, eigenvectors = eigh(M, N)
        
        # 取最大的 n_components 个特征向量
        idx = np.argsort(eigenvalues)[::-1][:n_components]
        W = eigenvectors[:, idx]
        
        # 投影
        source_projected = np.dot(source_features, W)
        target_projected = np.dot(target_features, W)
        
        return source_projected, target_projected
    
    def correlation_alignment(self, source_features: np.ndarray,
                               target_features: np.ndarray,
                               epsilon: float = 1e-5) -> np.ndarray:
        """
        关联对齐 (CORAL)
        对齐源域和目标域的二阶统计量
        
        Args:
            source_features: 源域特征
            target_features: 目标域特征
            epsilon: 正则化参数
            
        Returns:
            对齐后的源域特征
        """
        # 计算协方差矩阵
        source_cov = np.cov(source_features.T) + epsilon * np.eye(source_features.shape[1])
        target_cov = np.cov(target_features.T) + epsilon * np.eye(target_features.shape[1])
        
        # 计算源域协方差的逆平方根
        from scipy.linalg import sqrtm, inv
        
        source_cov_sqrt = sqrtm(source_cov).real
        source_cov_inv_sqrt = inv(source_cov_sqrt)
        
        # 计算目标域协方差的平方根
        target_cov_sqrt = sqrtm(target_cov).real
        
        # 计算变换矩阵
        A = np.dot(np.dot(source_cov_inv_sqrt, target_cov_sqrt), source_cov_inv_sqrt)
        
        # 应用变换
        source_aligned = np.dot(source_features, A)
        
        self.transfer_matrix = A
        
        return source_aligned
    
    def domain_adaptive_feature_transfer(self, source_features: np.ndarray,
                               source_labels: np.ndarray,
                               target_features: np.ndarray,
                               method: str = 'coral',
                               use_instance_weighting: bool = True) -> Tuple[np.ndarray, np.ndarray]:
        """
        域自适应特征迁移
        
        Args:
            source_features: 源域特征
            source_labels: 源域标签
            target_features: 目标域特征
            method: 迁移方法 ('coral', 'tca', 'z_score')
            use_instance_weighting: 是否使用实例加权
            
        Returns:
            迁移后的源域特征和目标域特征
        """
        # 首先进行标准化
        source_normalized = self.z_score_normalize(source_features)
        target_normalized = self.z_score_normalize(target_features)
        
        if use_instance_weighting:
            # 计算实例权重
            weights = self.instance_weighting(source_normalized, target_normalized)
            # 应用权重
            source_weighted = source_normalized * weights.reshape(-1, 1)
        else:
            source_weighted = source_normalized
            
        if method == 'coral':
            source_transferred = self.correlation_alignment(source_weighted, target_normalized)
            target_transferred = target_normalized
        elif method == 'tca':
            source_transferred, target_transferred = self.transfer_component_analysis(
                source_weighted, target_normalized
            )
        elif method == 'z_score':
            # 简单的 Z-score 对齐
            target_mean = np.mean(target_normalized, axis=0)
            target_std = np.std(target_normalized, axis=0)
            
            source_transferred = (source_weighted - np.mean(source_weighted, axis=0)) / np.std(source_weighted, axis=0)
            source_transferred = source_transferred * target_std + target_mean
            target_transferred = target_normalized
        else:
            raise ValueError(f"未知的迁移方法: {method}")
            
        return source_transferred, target_transferred
    
    def adapt_to_new_user(self, source_user_features: np.ndarray,
                           target_user_features: np.ndarray,
                           source_user_preferences: Optional[np.ndarray] = None,
                           n_adaptation_steps: Optional[int] = None) -> np.ndarray:
        """
        针对新用户的特征自适应
        
        Args:
            source_user_features: 源用户特征（有丰富数据的用户）
            target_user_features: 目标用户特征（新用户/数据稀缺）
            source_user_preferences: 源用户偏好（可选）
            n_adaptation_steps: 适应步数
            
        Returns:
            目标用户的适应后偏好
        """
        if n_adaptation_steps is None:
            n_adaptation_steps = self.num_adaptation_steps
            
        # 计算用户相似度
        from sklearn.metrics.pairwise import cosine_similarity
        
        # 如果有偏好信息，结合特征和偏好
        if source_user_preferences is not None and len(source_user_features) > 0:
            # 简单实现：使用余弦相似度选择相似用户
            if len(target_user_features.shape) == 1:
                target_user_features = target_user_features.reshape(1, -1)
                
            similarities = cosine_similarity(target_user_features, source_user_features)[0]
            
            # 选择最相似的用户
            top_k = min(5, len(similarities))
            top_indices = np.argsort(similarities)[::-1][:top_k]
            
            # 加权平均偏好
            weights = similarities[top_indices]
            weights = weights / np.sum(weights)
            
            source_user_preferences = np.array(source_user_preferences)
            adapted_preferences = np.average(
                source_user_preferences[top_indices],
                weights=weights,
                axis=0
            )
        else:
            # 没有偏好信息，使用特征迁移
            source_transferred, target_transferred = self.domain_adaptive_feature_transfer(
                source_user_features, 
                np.zeros(source_user_features.shape[0]),  # 占位标签
                target_user_features.reshape(1, -1) if len(target_user_features.shape) == 1 else target_user_features,
                method='coral'
            )
            adapted_preferences = np.mean(target_transferred, axis=0)
            
        return adapted_preferences
    
    def save_transfer_params(self, path: str) -> None:
        """
        保存迁移参数
        """
        import pickle
        params = {
            'transfer_matrix': self.transfer_matrix,
            'source_stats': self.source_stats,
            'target_stats': self.target_stats,
            'alignment_params': self.alignment_params
        }
        with open(path, 'wb') as f:
            pickle.dump(params, f)
    
    def load_transfer_params(self, path: str) -> None:
        """
        加载迁移参数
        """
        import pickle
        with open(path, 'rb') as f:
            params = pickle.load(f)
            
        self.transfer_matrix = params.get('transfer_matrix')
        self.source_stats = params.get('source_stats', {})
        self.target_stats = params.get('target_stats', {})
        self.alignment_params = params.get('alignment_params', {})
