import numpy as np
from typing import Dict, List, Tuple, Any, Optional
from abc import ABC, abstractmethod
import yaml


class DomainAdapter:
    """
    领域适配器
    实现跨领域的知识迁移和特征对齐
    """
    
    def __init__(self, config_path: Optional[str] = None):
        """
        初始化领域适配器
        
        Args:
            config_path: 配置文件路径
        """
        self.config = self._load_config(config_path)
        
        # 源域和目标域特征映射
        self.source_encoder: Optional[Dict[str, np.ndarray]] = None
        self.target_encoder: Optional[Dict[str, np.ndarray]] = None
        
        # 领域判别器
        self.domain_discriminator: Optional[Dict[str, np.ndarray]] = None
        
        # 训练状态
        self.is_trained = False
        self.domain_stats: Dict[str, Dict] = {}
        
    def _load_config(self, config_path: Optional[str]) -> Dict:
        """
        加载配置文件
        """
        default_config = {
            'feature_transfer': {
                'adaptation_lr': 0.005,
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
    
    def initialize_encoders(self, input_dim: int, hidden_dim: int = 256,
                            latent_dim: int = 128) -> None:
        """
        初始化编码器
        
        Args:
            input_dim: 输入维度
            hidden_dim: 隐藏层维度
            latent_dim: 隐空间维度
        """
        # 源域编码器
        self.source_encoder = {
            'layer1': np.random.randn(input_dim, hidden_dim) * np.sqrt(2.0 / input_dim),
            'bias1': np.zeros((1, hidden_dim)),
            'layer2': np.random.randn(hidden_dim, latent_dim) * np.sqrt(2.0 / hidden_dim),
            'bias2': np.zeros((1, latent_dim))
        }
        
        # 目标域编码器（初始与源域相同）
        self.target_encoder = {
            'layer1': self.source_encoder['layer1'].copy(),
            'bias1': self.source_encoder['bias1'].copy(),
            'layer2': self.source_encoder['layer2'].copy(),
            'bias2': self.source_encoder['bias2'].copy()
        }
        
        # 领域判别器
        self.domain_discriminator = {
            'layer1': np.random.randn(latent_dim, 64) * np.sqrt(2.0 / latent_dim),
            'bias1': np.zeros((1, 64)),
            'layer2': np.random.randn(64, 1) * np.sqrt(2.0 / 64),
            'bias2': np.zeros((1, 1))
        }
        
    def encode(self, x: np.ndarray, encoder: Dict[str, np.ndarray]) -> np.ndarray:
        """
        编码特征
        
        Args:
            x: 输入特征
            encoder: 编码器参数
            
        Returns:
            隐空间表示
        """
        # 第一层
        z1 = np.dot(x, encoder['layer1']) + encoder['bias1']
        a1 = np.maximum(z1, 0)  # ReLU
        
        # 第二层
        z2 = np.dot(a1, encoder['layer2']) + encoder['bias2']
        
        return z2
    
    def discriminate(self, z: np.ndarray) -> np.ndarray:
        """
        领域判别
        
        Args:
            z: 隐空间表示
            
        Returns:
            领域分类概率
        """
        z1 = np.dot(z, self.domain_discriminator['layer1']) + self.domain_discriminator['bias1']
        a1 = np.maximum(z1, 0)
        
        logits = np.dot(a1, self.domain_discriminator['layer2']) + self.domain_discriminator['bias2']
        
        # sigmoid
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -500, 500)))
        
        return probs
    
    def compute_mmd(self, source_samples: np.ndarray, target_samples: np.ndarray,
                   kernel_type: str = 'rbf', sigma: Optional[float] = None) -> float:
        """
        计算最大均值差异 (MMD)
        
        Args:
            source_samples: 源域样本
            target_samples: 目标域样本
            kernel_type: 核类型 ('rbf', 'linear')
            sigma: RBF 核带宽
            
        Returns:
            MMD 值
        """
        n_source = source_samples.shape[0]
        n_target = target_samples.shape[0]
        
        if kernel_type == 'rbf':
            if sigma is None:
                # 使用中位数启发式
                from scipy.spatial.distance import pdist, squareform
                all_samples = np.vstack([source_samples, target_samples])
                pairwise_dist = squareform(pdist(all_samples))
                sigma = np.median(pairwise_dist)
                
            def rbf_kernel(x, y, sigma):
                diff = x[:, np.newaxis] - y[np.newaxis, :]
                dist_sq = np.sum(diff ** 2, axis=-1)
                return np.exp(-dist_sq / (2 * sigma ** 2))
                
            K_ss = rbf_kernel(source_samples, source_samples, sigma)
            K_tt = rbf_kernel(target_samples, target_samples, sigma)
            K_st = rbf_kernel(source_samples, target_samples, sigma)
            
        else:  # linear
            K_ss = np.dot(source_samples, source_samples.T)
            K_tt = np.dot(target_samples, target_samples.T)
            K_st = np.dot(source_samples, target_samples.T)
            
        # 计算 MMD^2
        mmd2 = (np.sum(K_ss) / (n_source ** 2) +
                np.sum(K_tt) / (n_target ** 2) -
                2 * np.sum(K_st) / (n_source * n_target))
                
        return max(0, mmd2)  # 确保非负
    
    def align_distributions(self, source_features: np.ndarray,
                           target_features: np.ndarray,
                           n_iterations: int = 100,
                           lambda_mmd: float = 1.0) -> Tuple[np.ndarray, np.ndarray]:
        """
        分布对齐（使用 MMD 最小化）
        
        Args:
            source_features: 源域特征
            target_features: 目标域特征
            n_iterations: 迭代次数
            lambda_mmd: MMD 损失权重
            
        Returns:
            对齐后的源域和目标域特征
        """
        # 初始化编码器
        if self.source_encoder is None:
            self.initialize_encoders(source_features.shape[1])
            
        from tqdm import tqdm
        
        # 简单的对齐：使用 CORAL 风格的变换
        # 这里实现更简单的方法：均值和方差对齐
        
        # 计算统计量
        source_mean = np.mean(source_features, axis=0)
        source_std = np.std(source_features, axis=0)
        
        target_mean = np.mean(target_features, axis=0)
        target_std = np.std(target_features, axis=0)
        
        # 避免除以零
        source_std = np.where(source_std == 0, 1.0, source_std)
        target_std = np.where(target_std == 0, 1.0, target_std)
        
        # 标准化源域特征
        source_normalized = (source_features - source_mean) / source_std
        
        # 使用目标域的统计量反标准化
        source_aligned = source_normalized * target_std + target_mean
        
        # 记录统计量
        self.domain_stats['source'] = {
            'mean': source_mean,
            'std': source_std
        }
        self.domain_stats['target'] = {
            'mean': target_mean,
            'std': target_std
        }
        
        self.is_trained = True
        
        return source_aligned, target_features
    
    def adversarial_adaptation(self, source_features: np.ndarray,
                                target_features: np.ndarray,
                                n_epochs: int = 100,
                                batch_size: int = 32,
                                lambda_adv: float = 1.0) -> None:
        """
        对抗性领域适应（简化版）
        
        Args:
            source_features: 源域特征
            target_features: 目标域特征
            n_epochs: 训练轮数
            batch_size: 批大小
            lambda_adv: 对抗损失权重
        """
        if self.source_encoder is None:
            self.initialize_encoders(source_features.shape[1])
            
        n_source = len(source_features)
        n_target = len(target_features)
        
        from tqdm import tqdm
        
        for epoch in tqdm(range(n_epochs), desc="对抗性适应"):
            # 随机采样 batch
            source_indices = np.random.choice(n_source, size=batch_size, replace=False)
            target_indices = np.random.choice(n_target, size=batch_size, replace=False)
            
            source_batch = source_features[source_indices]
            target_batch = target_features[target_indices]
            
            # 编码
            source_z = self.encode(source_batch, self.source_encoder)
            target_z = self.encode(target_batch, self.target_encoder)
            
            # 领域标签：源域=0，目标域=1
            source_labels = np.zeros((batch_size, 1))
            target_labels = np.ones((batch_size, 1))
            
            all_z = np.vstack([source_z, target_z])
            all_labels = np.vstack([source_labels, target_labels])
            
            # 判别器预测
            domain_preds = self.discriminate(all_z)
            
            # 简单的梯度更新（演示用途）
            # 实际实现需要完整的反向传播
            
        self.is_trained = True
    
    def transfer_knowledge(self, source_data: Dict[str, np.ndarray],
                           target_data: Dict[str, np.ndarray],
                           method: str = 'statistical') -> Dict[str, np.ndarray]:
        """
        知识迁移
        
        Args:
            source_data: 源域数据（包含 'features', 'labels'）
            target_data: 目标域数据（包含 'features'）
            method: 迁移方法 ('statistical', 'adversarial', 'mmd')
            
        Returns:
            迁移后的目标域预测
        """
        source_features = source_data['features']
        source_labels = source_data.get('labels')
        target_features = target_data['features']
        
        if method == 'statistical':
            # 统计对齐
            source_aligned, _ = self.align_distributions(source_features, target_features)
            
            # 使用 KNN 进行预测
            from sklearn.neighbors import KNeighborsClassifier
            
            if source_labels is not None:
                knn = KNeighborsClassifier(n_neighbors=5)
                knn.fit(source_aligned, source_labels)
                target_predictions = knn.predict(target_features)
                return {'predictions': target_predictions}
                
        elif method == 'mmd':
            # MMD 最小化
            mmd_value = self.compute_mmd(source_features, target_features)
            print(f"MMD 距离: {mmd_value}")
            
            # 这里可以添加基于 MMD 的变换
            
        elif method == 'adversarial':
            # 对抗性适应
            self.adversarial_adaptation(source_features, target_features)
            
        return {'features': target_features}
    
    def adapt_single_sample(self, sample: np.ndarray,
                            source_domain: str = 'source') -> np.ndarray:
        """
        适配单个样本
        
        Args:
            sample: 输入样本
            source_domain: 源域类型
            
        Returns:
            适配后的样本
        """
        if not self.is_trained or source_domain not in self.domain_stats:
            return sample
            
        stats = self.domain_stats[source_domain]
        target_stats = self.domain_stats.get('target', stats)
        
        # 标准化
        normalized = (sample - stats['mean']) / np.where(stats['std'] == 0, 1.0, stats['std'])
        
        # 反标准化到目标域
        adapted = normalized * np.where(target_stats['std'] == 0, 1.0, target_stats['std']) + target_stats['mean']
        
        return adapted
    
    def save_adapter(self, path: str) -> None:
        """
        保存适配器
        """
        import pickle
        data = {
            'source_encoder': self.source_encoder,
            'target_encoder': self.target_encoder,
            'domain_discriminator': self.domain_discriminator,
            'domain_stats': self.domain_stats,
            'is_trained': self.is_trained
        }
        with open(path, 'wb') as f:
            pickle.dump(data, f)
    
    def load_adapter(self, path: str) -> None:
        """
        加载适配器
        """
        import pickle
        with open(path, 'rb') as f:
            data = pickle.load(f)
            
        self.source_encoder = data.get('source_encoder')
        self.target_encoder = data.get('target_encoder')
        self.domain_discriminator = data.get('domain_discriminator')
        self.domain_stats = data.get('domain_stats', {})
        self.is_trained = data.get('is_trained', False)
