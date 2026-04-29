import numpy as np
from abc import ABC, abstractmethod
from typing import Dict, List, Tuple, Any, Optional
import yaml

class MetaLearner(ABC):
    """
    元学习器基类
    所有小样本学习算法的基类
    """
    
    def __init__(self, config_path: Optional[str] = None):
        """
        初始化元学习器
        
        Args:
            config_path: 配置文件路径
        """
        self.config = self._load_config(config_path)
        self.embedding_dim = self.config['meta_learning']['embedding_dim']
        self.support_set_size = self.config['meta_learning']['support_set_size']
        self.query_set_size = self.config['meta_learning']['query_set_size']
        self.inner_lr = self.config['meta_learning']['inner_lr']
        self.outer_lr = self.config['meta_learning']['outer_lr']
        self.num_inner_steps = self.config['meta_learning']['num_inner_steps']
        self.num_episodes = self.config['meta_learning']['num_episodes']
        
        # 模型参数
        self.weights: Dict[str, np.ndarray] = {}
        self.biases: Dict[str, np.ndarray] = {}
        
        # 训练状态
        self.is_trained = False
        self.training_history: List[Dict[str, float]] = []
        
    def _load_config(self, config_path: Optional[str]) -> Dict:
        """
        加载配置文件
        
        Args:
            config_path: 配置文件路径
            
        Returns:
            配置字典
        """
        default_config = {
            'meta_learning': {
                'support_set_size': 5,
                'query_set_size': 10,
                'inner_lr': 0.01,
                'outer_lr': 0.001,
                'num_inner_steps': 5,
                'num_episodes': 1000,
                'embedding_dim': 128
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
    def initialize_weights(self, input_dim: int) -> None:
        """
        初始化模型权重
        
        Args:
            input_dim: 输入特征维度
        """
        pass
    
    @abstractmethod
    def forward(self, x: np.ndarray, weights: Optional[Dict[str, np.ndarray]] = None) -> np.ndarray:
        """
        前向传播
        
        Args:
            x: 输入特征
            weights: 可选的权重参数（用于内循环更新）
            
        Returns:
            模型输出
        """
        pass
    
    @abstractmethod
    def inner_loop(self, support_x: np.ndarray, support_y: np.ndarray) -> Dict[str, np.ndarray]:
        """
        内循环：在支持集上进行快速适应
        
        Args:
            support_x: 支持集特征
            support_y: 支持集标签
            
        Returns:
            更新后的权重
        """
        pass
    
    @abstractmethod
    def outer_loop(self, tasks: List[Dict[str, np.ndarray]]) -> float:
        """
        外循环：在多个任务上进行元更新
        
        Args:
            tasks: 任务列表，每个任务包含支持集和查询集
            
        Returns:
            元损失
        """
        pass
    
    @abstractmethod
    def predict(self, x: np.ndarray, support_x: Optional[np.ndarray] = None, 
                support_y: Optional[np.ndarray] = None) -> np.ndarray:
        """
        预测
        
        Args:
            x: 待预测样本
            support_x: 支持集特征（用于小样本推理）
            support_y: 支持集标签（用于小样本推理）
            
        Returns:
            预测结果
        """
        pass
    
    @abstractmethod
    def fit(self, tasks: List[Dict]) -> 'MetaLearner':
        """
        训练元学习器
        
        Args:
            tasks: 训练任务列表
            
        Returns:
            训练后的元学习器
        """
        pass
    
    def save_model(self, path: str) -> None:
        """
        保存模型
        
        Args:
            path: 保存路径
        """
        import pickle
        model_data = {
            'weights': self.weights,
            'biases': self.biases,
            'config': self.config,
            'is_trained': self.is_trained,
            'training_history': self.training_history
        }
        with open(path, 'wb') as f:
            pickle.dump(model_data, f)
    
    def load_model(self, path: str) -> None:
        """
        加载模型
        
        Args:
            path: 模型路径
        """
        import pickle
        with open(path, 'rb') as f:
            model_data = pickle.load(f)
            
        self.weights = model_data['weights']
        self.biases = model_data['biases']
        self.config = model_data['config']
        self.is_trained = model_data['is_trained']
        self.training_history = model_data['training_history']
        
    def compute_loss(self, predictions: np.ndarray, targets: np.ndarray) -> float:
        """
        计算损失函数
        
        Args:
            predictions: 预测值
            targets: 真实值
            
        Returns:
            损失值
        """
        # MSE 损失
        return np.mean((predictions - targets) ** 2)
    
    def compute_accuracy(self, predictions: np.ndarray, targets: np.ndarray) -> float:
        """
        计算准确率
        
        Args:
            predictions: 预测值
            targets: 真实值
            
        Returns:
            准确率
        """
        if len(targets.shape) > 1 and targets.shape[1] > 1:
            # 多分类
            pred_classes = np.argmax(predictions, axis=1)
            true_classes = np.argmax(targets, axis=1)
            return np.mean(pred_classes == true_classes)
        else:
            # 二分类或回归
            return np.mean(np.abs(predictions - targets) < 0.5)
