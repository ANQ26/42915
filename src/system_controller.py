import numpy as np
from typing import Dict, List, Tuple, Any, Optional, Callable
import yaml
import os

from .meta_learning import MAML, PrototypicalNetwork, MetaLearner
from .feature_transfer import LatentEncoder, VAEEncoder, DomainAdapter, TransferLearner
from .recommendation import HybridRecommender, HybridClustering
from .content_modeling import ContentEncoder
from .edge_computing import EdgeComputingManager, ModelLightweight
from .privacy import DifferentialPrivacy, PrivacyBudget, DataEncryption, LocalStorage


class UserPreferenceModel:
    """
    用户偏好模型
    整合元学习和特征迁移的用户偏好建模
    """
    
    def __init__(self, config_path: str = None):
        """
        初始化用户偏好模型
        
        Args:
            config_path: 配置文件路径
        """
        self.config = self._load_config(config_path)
        
        self.embedding_dim = self.config['meta_learning']['embedding_dim']
        self.latent_dim = self.config['latent_space']['latent_dim']
        
        self.meta_learner: Optional[MetaLearner] = None
        self.latent_encoder: Optional[LatentEncoder] = None
        self.transfer_learner: Optional[TransferLearner] = None
        
        self.is_trained = False
        self.user_models: Dict[Any, Dict[str, Any]] = {}
        
    def _load_config(self, config_path: Optional[str]) -> Dict:
        """加载配置"""
        default_config = {
            'meta_learning': {
                'support_set_size': 5,
                'query_set_size': 10,
                'inner_lr': 0.01,
                'outer_lr': 0.001,
                'num_inner_steps': 5,
                'num_episodes': 1000,
                'embedding_dim': 128
            },
            'latent_space': {
                'latent_dim': 64,
                'num_layers': 2,
                'dropout_rate': 0.2,
                'reconstruction_weight': 0.5,
                'kl_weight': 0.01
            },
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
                    for key, value in loaded_config.items():
                        if key in default_config:
                            default_config[key].update(value)
                        else:
                            default_config[key] = value
            except (FileNotFoundError, yaml.YAMLError):
                pass
                
        return default_config
    
    def initialize(self, input_dim: int, meta_learner_type: str = 'maml') -> None:
        """
        初始化模型组件
        
        Args:
            input_dim: 输入特征维度
            meta_learner_type: 元学习器类型 ('maml' 或 'prototypical')
        """
        if meta_learner_type == 'maml':
            self.meta_learner = MAML(config_path=None)
            if hasattr(self.meta_learner, 'initialize_weights'):
                self.meta_learner.initialize_weights(input_dim, 1)
        else:
            self.meta_learner = PrototypicalNetwork(config_path=None)
            if hasattr(self.meta_learner, 'initialize_weights'):
                self.meta_learner.initialize_weights(input_dim)
        
        self.latent_encoder = LatentEncoder(config_path=None)
        self.latent_encoder.initialize_network(input_dim)
        
        self.transfer_learner = TransferLearner(config_path=None)
        
    def train_meta_learner(self, tasks: List[Dict[str, Any]],
                           validation_tasks: Optional[List[Dict[str, Any]]] = None) -> List[Dict]:
        """
        训练元学习器
        
        Args:
            tasks: 训练任务列表
            validation_tasks: 验证任务列表
            
        Returns:
            训练历史
        """
        if self.meta_learner is None:
            raise ValueError("元学习器尚未初始化")
            
        self.meta_learner.fit(tasks, validation_tasks)
        self.is_trained = True
        
        return self.meta_learner.training_history
    
    def train_latent_encoder(self, data: np.ndarray,
                              n_epochs: int = 100,
                              batch_size: int = 32,
                              validation_data: Optional[np.ndarray] = None) -> None:
        """
        训练隐空间编码器
        
        Args:
            data: 训练数据
            n_epochs: 训练轮数
            batch_size: 批大小
            validation_data: 验证数据
        """
        if self.latent_encoder is None:
            raise ValueError("隐空间编码器尚未初始化")
            
        self.latent_encoder.fit(data, n_epochs, batch_size, validation_data)
        
    def adapt_to_new_user(self, user_id: Any,
                           support_x: np.ndarray,
                           support_y: np.ndarray) -> Dict[str, Any]:
        """
        适应新用户（小样本快速适应）
        
        Args:
            user_id: 用户ID
            support_x: 支持集特征
            support_y: 支持集标签
            
        Returns:
            用户模型信息
        """
        if self.meta_learner is None:
            raise ValueError("元学习器尚未初始化")
            
        adapted_weights = None
        adapted_biases = None
        
        if hasattr(self.meta_learner, 'inner_loop'):
            if isinstance(self.meta_learner, MAML):
                adapted_weights, adapted_biases = self.meta_learner.inner_loop(support_x, support_y)
            else:
                adapted_weights = self.meta_learner.inner_loop(support_x, support_y)
        
        user_model = {
            'user_id': user_id,
            'support_set_size': len(support_x),
            'adapted_weights': adapted_weights,
            'adapted_biases': adapted_biases,
            'support_x': support_x,
            'support_y': support_y
        }
        
        self.user_models[user_id] = user_model
        return user_model
    
    def predict_user_preference(self, user_id: Any,
                                 query_x: np.ndarray) -> np.ndarray:
        """
        预测用户偏好
        
        Args:
            user_id: 用户ID
            query_x: 查询特征
            
        Returns:
            预测的偏好分数
        """
        if self.meta_learner is None:
            raise ValueError("元学习器尚未初始化")
            
        if user_id in self.user_models:
            user_model = self.user_models[user_id]
            
            if isinstance(self.meta_learner, MAML) and user_model['adapted_weights'] is not None:
                adapted_weights = user_model['adapted_weights']
                adapted_biases = user_model['adapted_biases']
                return self.meta_learner.forward(query_x, adapted_weights, adapted_biases).flatten()
            else:
                support_x = user_model['support_x']
                support_y = user_model['support_y']
                return self.meta_learner.predict(query_x, support_x, support_y)
        else:
            return self.meta_learner.predict(query_x)
    
    def encode_to_latent(self, x: np.ndarray) -> np.ndarray:
        """
        编码到隐空间
        
        Args:
            x: 输入特征
            
        Returns:
            隐空间表示
        """
        if self.latent_encoder is None:
            raise ValueError("隐空间编码器尚未初始化")
            
        return self.latent_encoder.encode(x)
    
    def compute_similarity(self, x1: np.ndarray, x2: np.ndarray,
                            metric: str = 'cosine') -> np.ndarray:
        """
        计算相似度（基于隐空间）
        
        Args:
            x1: 第一组特征
            x2: 第二组特征
            metric: 相似度度量
            
        Returns:
            相似度矩阵
        """
        if self.latent_encoder is None:
            raise ValueError("隐空间编码器尚未初始化")
            
        z1 = self.latent_encoder.encode(x1)
        z2 = self.latent_encoder.encode(x2)
        
        return self.latent_encoder.compute_similarity(z1, z2, metric)
    
    def save_model(self, path: str) -> None:
        """
        保存模型
        
        Args:
            path: 保存路径
        """
        import pickle
        
        model_data = {
            'config': self.config,
            'is_trained': self.is_trained,
            'user_models': self.user_models,
            'meta_learner_type': type(self.meta_learner).__name__ if self.meta_learner else None
        }
        
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'wb') as f:
            pickle.dump(model_data, f)
            
        if self.meta_learner:
            meta_path = path + '.meta'
            self.meta_learner.save_model(meta_path)
            
        if self.latent_encoder:
            latent_path = path + '.latent'
            self.latent_encoder.save_encoder(latent_path)
    
    def load_model(self, path: str) -> None:
        """
        加载模型
        
        Args:
            path: 模型路径
        """
        import pickle
        
        with open(path, 'rb') as f:
            model_data = pickle.load(f)
            
        self.config = model_data.get('config', self.config)
        self.is_trained = model_data.get('is_trained', False)
        self.user_models = model_data.get('user_models', {})
        
        meta_path = path + '.meta'
        if os.path.exists(meta_path):
            meta_learner_type = model_data.get('meta_learner_type', 'MAML')
            if meta_learner_type == 'MAML':
                self.meta_learner = MAML(config_path=None)
            else:
                self.meta_learner = PrototypicalNetwork(config_path=None)
            self.meta_learner.load_model(meta_path)
            
        latent_path = path + '.latent'
        if os.path.exists(latent_path):
            self.latent_encoder = LatentEncoder(config_path=None)
            self.latent_encoder.load_encoder(latent_path)


class PersonalizedRecommendationSystem:
    """
    个性化推荐系统主类
    整合所有模块，提供完整的推荐功能
    """
    
    def __init__(self, config_path: str = None):
        """
        初始化推荐系统
        
        Args:
            config_path: 配置文件路径
        """
        self.config_path = config_path
        self.config = self._load_config(config_path)
        
        self.user_preference_model: Optional[UserPreferenceModel] = None
        self.recommender: Optional[HybridRecommender] = None
        self.content_encoder: Optional[ContentEncoder] = None
        self.edge_manager: Optional[EdgeComputingManager] = None
        self.differential_privacy: Optional[DifferentialPrivacy] = None
        self.data_encryption: Optional[DataEncryption] = None
        self.local_storage: Optional[LocalStorage] = None
        
        self.user_features: Dict[Any, np.ndarray] = {}
        self.content_features: Dict[Any, np.ndarray] = {}
        self.content_types: Dict[Any, str] = {}
        self.user_interactions: List[Tuple[Any, Any, float]] = []
        
        self.is_initialized = False
        
    def _load_config(self, config_path: Optional[str]) -> Dict:
        """加载配置"""
        default_config = {
            'meta_learning': {
                'support_set_size': 5,
                'query_set_size': 10,
                'inner_lr': 0.01,
                'outer_lr': 0.001,
                'num_inner_steps': 5,
                'num_episodes': 1000,
                'embedding_dim': 128
            },
            'latent_space': {
                'latent_dim': 64,
                'num_layers': 2,
                'dropout_rate': 0.2,
                'reconstruction_weight': 0.5,
                'kl_weight': 0.01
            },
            'clustering': {
                'algorithm': 'kmeans',
                'n_clusters': 20,
                'max_iter': 300,
                'random_state': 42
            },
            'recommendation': {
                'top_k': 10,
                'diversity_weight': 0.3,
                'novelty_weight': 0.2,
                'exploration_rate': 0.1
            },
            'edge_computing': {
                'enable': True,
                'local_model_cache_size': 100,
                'sync_interval': 3600,
                'local_inference_threshold': 0.8
            },
            'privacy': {
                'data_encryption': True,
                'local_storage_only': True,
                'differential_privacy': {
                    'enable': True,
                    'epsilon': 1.0,
                    'delta': 1e-5
                }
            }
        }
        
        if config_path:
            try:
                with open(config_path, 'r', encoding='utf-8') as f:
                    loaded_config = yaml.safe_load(f)
                    for key, value in loaded_config.items():
                        if key in default_config and isinstance(value, dict):
                            default_config[key].update(value)
                        else:
                            default_config[key] = value
            except (FileNotFoundError, yaml.YAMLError):
                pass
                
        return default_config
    
    def initialize(self, input_dim: int = 128,
                   meta_learner_type: str = 'maml',
                   enable_edge: bool = True,
                   enable_privacy: bool = True) -> None:
        """
        初始化系统所有组件
        
        Args:
            input_dim: 输入特征维度
            meta_learner_type: 元学习器类型
            enable_edge: 是否启用边缘计算
            enable_privacy: 是否启用隐私保护
        """
        self.user_preference_model = UserPreferenceModel(config_path=self.config_path)
        self.user_preference_model.initialize(input_dim, meta_learner_type)
        
        self.recommender = HybridRecommender(config_path=self.config_path)
        
        self.content_encoder = ContentEncoder(
            embedding_dim=self.config['meta_learning']['embedding_dim'],
            config_path=self.config_path
        )
        
        if enable_edge:
            self.edge_manager = EdgeComputingManager(config_path=self.config_path)
            
        if enable_privacy:
            privacy_config = self.config.get('privacy', {}).get('differential_privacy', {})
            epsilon = privacy_config.get('epsilon', 1.0)
            delta = privacy_config.get('delta', 1e-5)
            
            self.differential_privacy = DifferentialPrivacy(epsilon=epsilon, delta=delta)
            self.data_encryption = DataEncryption()
            self.local_storage = LocalStorage()
            
        self.is_initialized = True
        
    def register_content(self, content_id: Any,
                         content_data: Dict[str, Any],
                         content_type: str) -> None:
        """
        注册内容
        
        Args:
            content_id: 内容ID
            content_data: 内容数据
            content_type: 内容类型
        """
        if not self.is_initialized:
            raise ValueError("系统尚未初始化")
            
        type_specific, unified = self.content_encoder.encode_content(content_data, content_type)
        
        self.content_features[content_id] = unified
        self.content_types[content_id] = content_type
        
    def register_user(self, user_id: Any,
                      user_features: np.ndarray,
                      initial_interactions: Optional[List[Tuple[Any, float]]] = None) -> None:
        """
        注册用户
        
        Args:
            user_id: 用户ID
            user_features: 用户特征
            initial_interactions: 初始交互记录 [(content_id, rating), ...]
        """
        if not self.is_initialized:
            raise ValueError("系统尚未初始化")
            
        self.user_features[user_id] = user_features
        
        if initial_interactions:
            for content_id, rating in initial_interactions:
                self.user_interactions.append((user_id, content_id, rating))
                
    def add_interaction(self, user_id: Any,
                        content_id: Any,
                        rating: float = 1.0,
                        apply_privacy: bool = True) -> None:
        """
        添加用户交互记录
        
        Args:
            user_id: 用户ID
            content_id: 内容ID
            rating: 评分
            apply_privacy: 是否应用隐私保护
        """
        if not self.is_initialized:
            raise ValueError("系统尚未初始化")
            
        if apply_privacy and self.differential_privacy:
            rating = self.differential_privacy.laplace_mechanism(rating, sensitivity=1.0)
            
        self.user_interactions.append((user_id, content_id, rating))
        
        if self.local_storage:
            self.local_storage.save_interaction(user_id, content_id, rating)
            
    def train_recommender(self, use_clustering: bool = True,
                          use_user_cf: bool = True,
                          use_item_cf: bool = True,
                          use_mf: bool = True) -> None:
        """
        训练推荐模型
        
        Args:
            use_clustering: 是否使用聚类
            use_user_cf: 是否使用UserCF
            use_item_cf: 是否使用ItemCF
            use_mf: 是否使用矩阵分解
        """
        if not self.is_initialized:
            raise ValueError("系统尚未初始化")
            
        if self.recommender is None:
            self.recommender = HybridRecommender(config_path=self.config_path)
            
        self.recommender.fit(
            user_features=self.user_features,
            content_features=self.content_features,
            user_interactions=self.user_interactions,
            content_types=self.content_types,
            use_clustering=use_clustering,
            use_user_cf=use_user_cf,
            use_item_cf=use_item_cf,
            use_mf=use_mf
        )
        
    def quick_adapt_user(self, user_id: Any,
                         support_contents: List[Any],
                         support_ratings: List[float]) -> None:
        """
        快速适应用户（小样本学习）
        
        Args:
            user_id: 用户ID
            support_contents: 支持集内容ID列表
            support_ratings: 支持集评分列表
        """
        if not self.is_initialized:
            raise ValueError("系统尚未初始化")
            
        support_x_list = []
        for content_id in support_contents:
            if content_id in self.content_features:
                support_x_list.append(self.content_features[content_id])
                
        if not support_x_list:
            raise ValueError("没有有效的支持集内容")
            
        support_x = np.array(support_x_list)
        support_y = np.array(support_ratings[:len(support_x_list)])
        
        self.user_preference_model.adapt_to_new_user(user_id, support_x, support_y)
        
    def recommend(self, user_id: Any,
                  top_k: int = 10,
                  exclude_history: bool = True,
                  exploration: bool = True,
                  use_edge_inference: bool = True) -> List[Tuple[Any, float, str]]:
        """
        为用户生成推荐
        
        Args:
            user_id: 用户ID
            top_k: 推荐数量
            exclude_history: 是否排除历史交互
            exploration: 是否启用探索
            use_edge_inference: 是否使用边缘推理
            
        Returns:
            [(content_id, score, reason), ...]
        """
        if not self.is_initialized:
            raise ValueError("系统尚未初始化")
            
        if use_edge_inference and self.edge_manager:
            pass
            
        recommendations = self.recommender.recommend(
            user_id=user_id,
            top_k=top_k,
            content_types=self.content_types,
            exclude_history=exclude_history,
            exploration=exploration
        )
        
        if self.differential_privacy and self.config['privacy']['differential_privacy'].get('enable', True):
            noisy_recommendations = []
            for content_id, score, reason in recommendations:
                noisy_score = self.differential_privacy.laplace_mechanism(score, sensitivity=0.1)
                noisy_recommendations.append((content_id, noisy_score, reason))
            recommendations = noisy_recommendations
            
        return recommendations
    
    def get_user_latent_representation(self, user_id: Any) -> Optional[np.ndarray]:
        """
        获取用户的隐空间表征
        
        Args:
            user_id: 用户ID
            
        Returns:
            隐空间表征向量
        """
        if user_id in self.user_features:
            user_feature = self.user_features[user_id].reshape(1, -1)
            return self.user_preference_model.encode_to_latent(user_feature).flatten()
        return None
    
    def get_content_latent_representation(self, content_id: Any) -> Optional[np.ndarray]:
        """
        获取内容的隐空间表征
        
        Args:
            content_id: 内容ID
            
        Returns:
            隐空间表征向量
        """
        if content_id in self.content_features:
            content_feature = self.content_features[content_id].reshape(1, -1)
            return self.user_preference_model.encode_to_latent(content_feature).flatten()
        return None
    
    def compute_content_similarity(self, content_id1: Any,
                                    content_id2: Any) -> float:
        """
        计算内容相似度（基于隐空间）
        
        Args:
            content_id1: 内容ID1
            content_id2: 内容ID2
            
        Returns:
            相似度分数
        """
        if content_id1 not in self.content_features or content_id2 not in self.content_features:
            return 0.0
            
        x1 = self.content_features[content_id1].reshape(1, -1)
        x2 = self.content_features[content_id2].reshape(1, -1)
        
        similarities = self.user_preference_model.compute_similarity(x1, x2)
        return float(similarities[0, 0])
    
    def get_recommendation_explanation(self, user_id: Any,
                                        content_id: Any) -> Dict[str, Any]:
        """
        获取推荐解释
        
        Args:
            user_id: 用户ID
            content_id: 内容ID
            
        Returns:
            解释信息字典
        """
        explanation = {
            'user_id': user_id,
            'content_id': content_id,
            'content_type': self.content_types.get(content_id, 'unknown'),
            'factors': {}
        }
        
        if self.recommender and self.recommender.clustering:
            user_cluster = self.recommender.clustering.user_clustering.user_cluster_map.get(user_id)
            content_cluster = self.recommender.clustering.content_clustering.content_cluster_map.get(content_id)
            
            if user_cluster is not None and content_cluster is not None:
                cluster_prefs = self.recommender.clustering.user_content_preference.get(user_cluster, {})
                cluster_score = cluster_prefs.get(content_cluster, 0.0)
                explanation['factors']['clustering'] = {
                    'user_cluster': user_cluster,
                    'content_cluster': content_cluster,
                    'preference_score': cluster_score
                }
                
        return explanation
    
    def get_system_stats(self) -> Dict[str, Any]:
        """
        获取系统统计信息
        
        Returns:
            统计信息字典
        """
        stats = {
            'users': len(self.user_features),
            'contents': len(self.content_features),
            'interactions': len(self.user_interactions),
            'content_types': {},
            'models': {}
        }
        
        for ctype in set(self.content_types.values()):
            count = sum(1 for t in self.content_types.values() if t == ctype)
            stats['content_types'][ctype] = count
            
        if self.edge_manager:
            stats['edge_inference'] = self.edge_manager.get_inference_stats()
            
        if self.user_preference_model:
            stats['models']['adapted_users'] = len(self.user_preference_model.user_models)
            
        return stats
    
    def save_system(self, base_path: str) -> None:
        """
        保存整个系统状态
        
        Args:
            base_path: 基础路径
        """
        os.makedirs(base_path, exist_ok=True)
        
        if self.user_preference_model:
            self.user_preference_model.save_model(os.path.join(base_path, 'user_preference_model.pkl'))
            
        if self.recommender:
            self.recommender.save_model(os.path.join(base_path, 'recommender.pkl'))
            
        import pickle
        
        system_data = {
            'config': self.config,
            'user_features': self.user_features,
            'content_features': self.content_features,
            'content_types': self.content_types,
            'user_interactions': self.user_interactions,
            'is_initialized': self.is_initialized
        }
        
        with open(os.path.join(base_path, 'system_data.pkl'), 'wb') as f:
            pickle.dump(system_data, f)
            
    def load_system(self, base_path: str) -> None:
        """
        加载系统状态
        
        Args:
            base_path: 基础路径
        """
        import pickle
        
        system_data_path = os.path.join(base_path, 'system_data.pkl')
        if os.path.exists(system_data_path):
            with open(system_data_path, 'rb') as f:
                system_data = pickle.load(f)
                
            self.config = system_data.get('config', self.config)
            self.user_features = system_data.get('user_features', {})
            self.content_features = system_data.get('content_features', {})
            self.content_types = system_data.get('content_types', {})
            self.user_interactions = system_data.get('user_interactions', [])
            self.is_initialized = system_data.get('is_initialized', False)
            
        preference_model_path = os.path.join(base_path, 'user_preference_model.pkl')
        if os.path.exists(preference_model_path):
            self.user_preference_model = UserPreferenceModel(config_path=self.config_path)
            self.user_preference_model.load_model(preference_model_path)
            
        recommender_path = os.path.join(base_path, 'recommender.pkl')
        if os.path.exists(recommender_path):
            if self.recommender is None:
                self.recommender = HybridRecommender(config_path=self.config_path)
            self.recommender.load_model(recommender_path)
