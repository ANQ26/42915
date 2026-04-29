import numpy as np
from typing import Dict, List, Tuple, Any, Optional
from abc import ABC, abstractmethod
import yaml


class LatentEncoder:
    """
    隐空间编码器
    将高维特征映射到低维隐空间
    """
    
    def __init__(self, config_path: Optional[str] = None):
        """
        初始化隐空间编码器
        
        Args:
            config_path: 配置文件路径
        """
        self.config = self._load_config(config_path)
        
        self.latent_dim = self.config['latent_space']['latent_dim']
        self.num_layers = self.config['latent_space']['num_layers']
        self.dropout_rate = self.config['latent_space']['dropout_rate']
        
        # 编码器和解码器参数
        self.encoder_weights: Dict[str, np.ndarray] = {}
        self.encoder_biases: Dict[str, np.ndarray] = {}
        self.decoder_weights: Dict[str, np.ndarray] = {}
        self.decoder_biases: Dict[str, np.ndarray] = {}
        
        # 训练状态
        self.is_trained = False
        self.input_dim: Optional[int] = None
        
    def _load_config(self, config_path: Optional[str]) -> Dict:
        """
        加载配置文件
        """
        default_config = {
            'latent_space': {
                'latent_dim': 64,
                'num_layers': 2,
                'dropout_rate': 0.2,
                'reconstruction_weight': 0.5,
                'kl_weight': 0.01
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
    
    def initialize_network(self, input_dim: int, hidden_dims: Optional[List[int]] = None) -> None:
        """
        初始化编码器和解码器网络
        
        Args:
            input_dim: 输入维度
            hidden_dims: 隐藏层维度列表
        """
        self.input_dim = input_dim
        
        if hidden_dims is None:
            # 默认隐藏层配置
            hidden_dims = [256, 128]
            
        # 编码器
        prev_dim = input_dim
        for i, hidden_dim in enumerate(hidden_dims):
            self.encoder_weights[f'layer_{i}'] = np.random.randn(prev_dim, hidden_dim) * np.sqrt(2.0 / prev_dim)
            self.encoder_biases[f'layer_{i}'] = np.zeros((1, hidden_dim))
            prev_dim = hidden_dim
            
        # 隐空间层
        self.encoder_weights['latent'] = np.random.randn(prev_dim, self.latent_dim) * np.sqrt(2.0 / prev_dim)
        self.encoder_biases['latent'] = np.zeros((1, self.latent_dim))
        
        # 解码器（反向结构）
        prev_dim = self.latent_dim
        for i, hidden_dim in enumerate(reversed(hidden_dims)):
            self.decoder_weights[f'layer_{i}'] = np.random.randn(prev_dim, hidden_dim) * np.sqrt(2.0 / prev_dim)
            self.decoder_biases[f'layer_{i}'] = np.zeros((1, hidden_dim))
            prev_dim = hidden_dim
            
        # 输出层
        self.decoder_weights['output'] = np.random.randn(prev_dim, input_dim) * np.sqrt(2.0 / prev_dim)
        self.decoder_biases['output'] = np.zeros((1, input_dim))
        
    def encode(self, x: np.ndarray, training: bool = False) -> np.ndarray:
        """
        编码到隐空间
        
        Args:
            x: 输入特征
            training: 是否训练模式（用于 Dropout）
            
        Returns:
            隐空间表示
        """
        a = x
        
        # 编码器隐藏层
        for i in range(len(self.encoder_weights) - 1):  # -1 是因为 latent 层
            key = f'layer_{i}'
            if key not in self.encoder_weights:
                break
                
            w = self.encoder_weights[key]
            b = self.encoder_biases[key]
            
            z = np.dot(a, w) + b
            a = np.maximum(z, 0)  # ReLU
            
            # Dropout（训练模式）
            if training and self.dropout_rate > 0:
                mask = (np.random.rand(*a.shape) > self.dropout_rate).astype(float)
                a = a * mask / (1 - self.dropout_rate)
                
        # 隐空间层
        w_latent = self.encoder_weights['latent']
        b_latent = self.encoder_biases['latent']
        z_latent = np.dot(a, w_latent) + b_latent
        
        return z_latent
    
    def decode(self, z: np.ndarray) -> np.ndarray:
        """
        从隐空间解码
        
        Args:
            z: 隐空间表示
            
        Returns:
            重构的输入
        """
        a = z
        
        # 解码器隐藏层
        for i in range(len(self.decoder_weights) - 1):  # -1 是因为 output 层
            key = f'layer_{i}'
            if key not in self.decoder_weights:
                break
                
            w = self.decoder_weights[key]
            b = self.decoder_biases[key]
            
            z_val = np.dot(a, w) + b
            a = np.maximum(z_val, 0)  # ReLU
            
        # 输出层
        w_output = self.decoder_weights['output']
        b_output = self.decoder_biases['output']
        output = np.dot(a, w_output) + b_output
        
        return output
    
    def reconstruct(self, x: np.ndarray) -> np.ndarray:
        """
        重构输入
        
        Args:
            x: 输入特征
            
        Returns:
            重构的特征
        """
        z = self.encode(x)
        x_recon = self.decode(z)
        return x_recon
    
    def compute_reconstruction_loss(self, x: np.ndarray, x_recon: np.ndarray) -> float:
        """
        计算重构损失
        
        Args:
            x: 原始输入
            x_recon: 重构输入
            
        Returns:
            MSE 损失
        """
        return np.mean((x - x_recon) ** 2)
    
    def fit(self, x: np.ndarray, n_epochs: int = 100, batch_size: int = 32,
            learning_rate: float = 0.001, validation_data: Optional[np.ndarray] = None) -> 'LatentEncoder':
        """
        训练自编码器
        
        Args:
            x: 训练数据
            n_epochs: 训练轮数
            batch_size: 批大小
            learning_rate: 学习率
            validation_data: 验证数据
            
        Returns:
            训练后的编码器
        """
        if self.input_dim is None:
            self.initialize_network(x.shape[1])
            
        n_samples = x.shape[0]
        n_batches = n_samples // batch_size
        
        from tqdm import tqdm
        
        for epoch in tqdm(range(n_epochs), desc="训练自编码器"):
            # 随机打乱
            indices = np.random.permutation(n_samples)
            
            epoch_loss = 0.0
            
            for batch_idx in range(n_batches):
                start_idx = batch_idx * batch_size
                end_idx = start_idx + batch_size
                batch_indices = indices[start_idx:end_idx]
                
                x_batch = x[batch_indices]
                
                # 前向传播
                z = self.encode(x_batch, training=True)
                x_recon = self.decode(z)
                
                # 计算损失
                loss = self.compute_reconstruction_loss(x_batch, x_recon)
                epoch_loss += loss
                
                # 简单的梯度更新（演示用途）
                # 实际实现需要完整的反向传播
                
            # 验证
            if validation_data is not None:
                z_val = self.encode(validation_data)
                x_recon_val = self.decode(z_val)
                val_loss = self.compute_reconstruction_loss(validation_data, x_recon_val)
                
        self.is_trained = True
        return self
    
    def compute_similarity(self, z1: np.ndarray, z2: np.ndarray,
                           metric: str = 'cosine') -> np.ndarray:
        """
        计算隐空间相似度
        
        Args:
            z1: 第一组隐空间表示
            z2: 第二组隐空间表示
            metric: 相似度度量 ('cosine', 'euclidean')
            
        Returns:
            相似度矩阵
        """
        if metric == 'cosine':
            # 归一化
            z1_norm = z1 / np.linalg.norm(z1, axis=1, keepdims=True)
            z2_norm = z2 / np.linalg.norm(z2, axis=1, keepdims=True)
            similarity = np.dot(z1_norm, z2_norm.T)
        else:  # euclidean
            from scipy.spatial.distance import cdist
            distances = cdist(z1, z2, metric='euclidean')
            similarity = 1.0 / (1.0 + distances)
            
        return similarity
    
    def interpolate(self, z1: np.ndarray, z2: np.ndarray, n_steps: int = 10) -> List[np.ndarray]:
        """
        隐空间插值
        
        Args:
            z1: 起始隐向量
            z2: 目标隐向量
            n_steps: 插值步数
            
        Returns:
            插值后的隐向量列表
        """
        interpolations = []
        for alpha in np.linspace(0, 1, n_steps):
            z_interp = (1 - alpha) * z1 + alpha * z2
            interpolations.append(z_interp)
            
        return interpolations
    
    def save_encoder(self, path: str) -> None:
        """
        保存编码器
        """
        import pickle
        data = {
            'encoder_weights': self.encoder_weights,
            'encoder_biases': self.encoder_biases,
            'decoder_weights': self.decoder_weights,
            'decoder_biases': self.decoder_biases,
            'input_dim': self.input_dim,
            'latent_dim': self.latent_dim,
            'is_trained': self.is_trained
        }
        with open(path, 'wb') as f:
            pickle.dump(data, f)
    
    def load_encoder(self, path: str) -> None:
        """
        加载编码器
        """
        import pickle
        with open(path, 'rb') as f:
            data = pickle.load(f)
            
        self.encoder_weights = data.get('encoder_weights', {})
        self.encoder_biases = data.get('encoder_biases', {})
        self.decoder_weights = data.get('decoder_weights', {})
        self.decoder_biases = data.get('decoder_biases', {})
        self.input_dim = data.get('input_dim')
        self.latent_dim = data.get('latent_dim', self.latent_dim)
        self.is_trained = data.get('is_trained', False)


class VAEEncoder(LatentEncoder):
    """
    变分自编码器 (VAE)
    学习概率性的隐空间表示
    """
    
    def __init__(self, config_path: Optional[str] = None):
        """
        初始化 VAE 编码器
        """
        super().__init__(config_path)
        
        # VAE 特定参数
        self.reconstruction_weight = self.config['latent_space']['reconstruction_weight']
        self.kl_weight = self.config['latent_space']['kl_weight']
        
        # 均值和对数方差的权重
        self.encoder_mu_weights: Dict[str, np.ndarray] = {}
        self.encoder_mu_biases: Dict[str, np.ndarray] = {}
        self.encoder_logvar_weights: Dict[str, np.ndarray] = {}
        self.encoder_logvar_biases: Dict[str, np.ndarray] = {}
        
    def initialize_network(self, input_dim: int, hidden_dims: Optional[List[int]] = None) -> None:
        """
        初始化 VAE 网络
        """
        super().initialize_network(input_dim, hidden_dims)
        
        # 重新初始化隐空间层为两个输出：mu 和 logvar
        prev_dim = 128  # 假设最后一个隐藏层是 128
        if hidden_dims:
            prev_dim = hidden_dims[-1]
            
        self.encoder_mu_weights['latent'] = np.random.randn(prev_dim, self.latent_dim) * np.sqrt(2.0 / prev_dim)
        self.encoder_mu_biases['latent'] = np.zeros((1, self.latent_dim))
        
        self.encoder_logvar_weights['latent'] = np.random.randn(prev_dim, self.latent_dim) * np.sqrt(2.0 / prev_dim)
        self.encoder_logvar_biases['latent'] = np.zeros((1, self.latent_dim))
        
    def encode(self, x: np.ndarray, training: bool = False) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        VAE 编码
        
        Args:
            x: 输入特征
            training: 是否训练模式
            
        Returns:
            (z, mu, logvar) - 采样的隐向量、均值、对数方差
        """
        a = x
        
        # 编码器隐藏层
        for i in range(self.num_layers):
            key = f'layer_{i}'
            if key in self.encoder_weights:
                w = self.encoder_weights[key]
                b = self.encoder_biases[key]
                
                z = np.dot(a, w) + b
                a = np.maximum(z, 0)
                
                if training and self.dropout_rate > 0:
                    mask = (np.random.rand(*a.shape) > self.dropout_rate).astype(float)
                    a = a * mask / (1 - self.dropout_rate)
                    
        # 计算 mu 和 logvar
        mu = np.dot(a, self.encoder_mu_weights['latent']) + self.encoder_mu_biases['latent']
        logvar = np.dot(a, self.encoder_logvar_weights['latent']) + self.encoder_logvar_biases['latent']
        
        # 重参数化技巧
        if training:
            std = np.exp(0.5 * logvar)
            eps = np.random.randn(*mu.shape)
            z = mu + eps * std
        else:
            z = mu
            
        return z, mu, logvar
    
    def compute_kl_divergence(self, mu: np.ndarray, logvar: np.ndarray) -> float:
        """
        计算 KL 散度
        
        Args:
            mu: 均值
            logvar: 对数方差
            
        Returns:
            KL 散度（相对于标准正态分布）
        """
        # KL(N(mu, sigma^2) || N(0, 1))
        kl = -0.5 * np.sum(1 + logvar - mu**2 - np.exp(logvar), axis=1)
        return np.mean(kl)
    
    def compute_vae_loss(self, x: np.ndarray, x_recon: np.ndarray,
                         mu: np.ndarray, logvar: np.ndarray) -> Tuple[float, float, float]:
        """
        计算 VAE 总损失
        
        Args:
            x: 原始输入
            x_recon: 重构输入
            mu: 均值
            logvar: 对数方差
            
        Returns:
            (总损失, 重构损失, KL 损失)
        """
        recon_loss = self.compute_reconstruction_loss(x, x_recon)
        kl_loss = self.compute_kl_divergence(mu, logvar)
        
        total_loss = (self.reconstruction_weight * recon_loss + 
                     self.kl_weight * kl_loss)
                     
        return total_loss, recon_loss, kl_loss
    
    def sample(self, n_samples: int) -> np.ndarray:
        """
        从隐空间采样并生成新样本
        
        Args:
            n_samples: 采样数量
            
        Returns:
            生成的样本
        """
        # 从标准正态分布采样
        z = np.random.randn(n_samples, self.latent_dim)
        
        # 解码
        samples = self.decode(z)
        
        return samples
    
    def reconstruct(self, x: np.ndarray) -> np.ndarray:
        """
        重构输入（VAE 版本）
        """
        z, _, _ = self.encode(x, training=False)
        x_recon = self.decode(z)
        return x_recon
