"""
推荐系统核心控制器
整合元学习、特征迁移、隐空间表征、推荐算法、隐私保护、边缘计算
"""

import numpy as np
from typing import Dict, List, Tuple, Any, Optional, Callable
from dataclasses import dataclass, field
from datetime import datetime
import yaml
import os
import pickle
import json
from contextlib import contextmanager
from pathlib import Path
import time
import copy

from .meta_learning import MAML, PrototypicalNetwork, MetaLearner
from .feature_transfer import LatentEncoder, VAEEncoder, FeatureTransfer, DomainAdapter
from .recommendation import HybridRecommender, HybridClustering, UserCF, ItemCF, MatrixFactorization
from .content_modeling import ContentEncoder, ContentTypeAttention, AdaptiveAttention, UnifiedFeatureSpace
from .edge_computing import EdgeComputingManager, ModelCompressor, KnowledgeDistillation
from .privacy import DifferentialPrivacy, PrivacyBudget, DataEncryptor, UserDataManager

from .utils import (
    get_default_logger,
    get_logger,
    RecommendationLogger,
    RecommendationSystemError,
    ModelNotInitializedError,
    DataNotFoundError,
    InsufficientDataError,
    PrivacyBudgetExhaustedError,
    ColdStartError,
    ModelSaveError,
    ModelLoadError,
    handle_exception
)

from .data import (
    UserProfile,
    ContentItem,
    UserInteraction,
    generate_complete_dataset
)


@dataclass
class SystemState:
    """系统状态"""
    is_initialized: bool = False
    is_trained: bool = False
    n_users: int = 0
    n_contents: int = 0
    n_interactions: int = 0
    last_training_time: Optional[datetime] = None
    model_version: str = "1.0.0"


@dataclass
class TrainingConfig:
    """训练配置"""
    meta_learning_epochs: int = 500
    meta_lr: float = 0.001
    inner_lr: float = 0.01
    inner_steps: int = 5
    
    latent_space_epochs: int = 100
    latent_lr: float = 0.001
    
    recommendation_epochs: int = 50
    mf_latent_dim: int = 64
    
    use_feature_transfer: bool = True
    use_latent_encoding: bool = True
    use_differential_privacy: bool = True
    use_edge_inference: bool = True
    
    exploration_rate: float = 0.1
    diversity_weight: float = 0.3


class IntegratedRecommendationSystem:
    """
    整合式推荐系统
    真正接入元学习、特征迁移、隐空间表征、隐私保护
    """
    
    SYSTEM_VERSION = "2.0.0"
    
    def __init__(self, 
                 config_path: Optional[str] = None,
                 log_dir: Optional[str] = None,
                 model_dir: Optional[str] = None):
        """
        初始化推荐系统
        
        Args:
            config_path: 配置文件路径
            log_dir: 日志目录
            model_dir: 模型保存目录
        """
        self.config_path = config_path
        self.log_dir = log_dir or "logs"
        self.model_dir = model_dir or "models"
        
        Path(self.log_dir).mkdir(parents=True, exist_ok=True)
        Path(self.model_dir).mkdir(parents=True, exist_ok=True)
        
        self.config = self._load_config(config_path)
        
        self.logger = get_logger(
            name="IntegratedRecommendationSystem",
            log_dir=self.log_dir,
            log_level=self.config.get('logging', {}).get('level', 'INFO')
        )
        
        self.state = SystemState()
        self.training_config = self._init_training_config()
        
        self._init_components()
        
        self.user_data: Dict[str, UserProfile] = {}
        self.content_data: Dict[str, ContentItem] = {}
        self.user_interactions: List[UserInteraction] = []
        
        self.user_features: Dict[str, np.ndarray] = {}
        self.content_features: Dict[str, np.ndarray] = {}
        self.content_types: Dict[str, str] = {}
        
        self.latent_user_features: Dict[str, np.ndarray] = {}
        self.latent_content_features: Dict[str, np.ndarray] = {}
        
        self.logger.info(f"推荐系统初始化完成，版本: {self.SYSTEM_VERSION}")
        
    def _load_config(self, config_path: Optional[str]) -> Dict:
        """加载配置"""
        default_config = {
            'meta_learning': {
                'support_set_size': 5,
                'query_set_size': 10,
                'inner_lr': 0.01,
                'outer_lr': 0.001,
                'num_inner_steps': 5,
                'num_episodes': 500,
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
            'privacy': {
                'data_encryption': True,
                'differential_privacy': {
                    'enable': True,
                    'epsilon': 2.0,
                    'delta': 1e-5
                }
            },
            'logging': {
                'level': 'INFO',
                'log_to_file': True
            }
        }
        
        if config_path and os.path.exists(config_path):
            try:
                with open(config_path, 'r', encoding='utf-8') as f:
                    loaded_config = yaml.safe_load(f)
                    for key, value in loaded_config.items():
                        if key in default_config and isinstance(value, dict):
                            default_config[key].update(value)
                        else:
                            default_config[key] = value
                self.logger.info(f"已加载配置文件: {config_path}")
            except Exception as e:
                self.logger.warning(f"配置文件加载失败，使用默认配置: {e}")
                
        return default_config
    
    def _init_training_config(self) -> TrainingConfig:
        """初始化训练配置"""
        ml_config = self.config.get('meta_learning', {})
        ls_config = self.config.get('latent_space', {})
        rec_config = self.config.get('recommendation', {})
        privacy_config = self.config.get('privacy', {})
        
        return TrainingConfig(
            meta_learning_epochs=ml_config.get('num_episodes', 500),
            meta_lr=ml_config.get('outer_lr', 0.001),
            inner_lr=ml_config.get('inner_lr', 0.01),
            inner_steps=ml_config.get('num_inner_steps', 5),
            latent_space_epochs=100,
            latent_lr=0.001,
            recommendation_epochs=50,
            mf_latent_dim=ls_config.get('latent_dim', 64),
            use_feature_transfer=True,
            use_latent_encoding=True,
            use_differential_privacy=privacy_config.get('differential_privacy', {}).get('enable', True),
            use_edge_inference=True,
            exploration_rate=rec_config.get('exploration_rate', 0.1),
            diversity_weight=rec_config.get('diversity_weight', 0.3)
        )
    
    def _init_components(self):
        """初始化所有组件"""
        self.logger.info("初始化系统组件...")
        
        embedding_dim = self.config['meta_learning']['embedding_dim']
        latent_dim = self.config['latent_space']['latent_dim']
        
        self.meta_learner_maml: Optional[MAML] = None
        self.meta_learner_proto: Optional[PrototypicalNetwork] = None
        
        self.latent_encoder: Optional[LatentEncoder] = None
        self.vae_encoder: Optional[VAEEncoder] = None
        
        self.feature_transfer: Optional[FeatureTransfer] = None
        self.domain_adapter: Optional[DomainAdapter] = None
        
        self.recommender: Optional[HybridRecommender] = None
        self.user_cf: Optional[UserCF] = None
        self.item_cf: Optional[ItemCF] = None
        self.matrix_factorization: Optional[MatrixFactorization] = None
        
        self.unified_feature_space: Optional[UnifiedFeatureSpace] = None
        self.content_attention: Optional[AdaptiveAttention] = None
        
        self.edge_manager: Optional[EdgeComputingManager] = None
        self.model_compressor: Optional[ModelCompressor] = None
        
        privacy_config = self.config.get('privacy', {})
        dp_config = privacy_config.get('differential_privacy', {})
        
        self.differential_privacy: Optional[DifferentialPrivacy] = None
        if dp_config.get('enable', True):
            self.differential_privacy = DifferentialPrivacy(
                epsilon=dp_config.get('epsilon', 2.0),
                delta=dp_config.get('delta', 1e-5)
            )
            
        self.privacy_budget: Optional[PrivacyBudget] = PrivacyBudget(
            epsilon=dp_config.get('epsilon', 2.0),
            delta=dp_config.get('delta', 1e-5)
        )
        
        self.data_encryptor: Optional[DataEncryptor] = None
        if privacy_config.get('data_encryption', True):
            self.data_encryptor = DataEncryptor()
            
        self.user_data_manager: Optional[UserDataManager] = UserDataManager()
        
        self.logger.info("✓ 系统组件初始化完成")
        
    def load_dataset(self, 
                     users: Optional[List[UserProfile]] = None,
                     contents: Optional[List[ContentItem]] = None,
                     interactions: Optional[List[UserInteraction]] = None,
                     from_dir: Optional[str] = None) -> None:
        """
        加载数据集
        
        Args:
            users: 用户列表
            contents: 内容列表
            interactions: 交互列表
            from_dir: 从目录加载
        """
        self.logger.info("加载数据集...")
        
        if from_dir and os.path.exists(from_dir):
            users, contents, interactions = self._load_dataset_from_dir(from_dir)
            
        if users:
            for user in users:
                self.user_data[user.user_id] = user
                self.user_features[user.user_id] = user.preference_vector
                
        if contents:
            for content in contents:
                self.content_data[content.content_id] = content
                self.content_features[content.content_id] = content.feature_vector
                self.content_types[content.content_id] = content.content_type
                
        if interactions:
            self.user_interactions.extend(interactions)
            
        self.state.n_users = len(self.user_data)
        self.state.n_contents = len(self.content_data)
        self.state.n_interactions = len(self.user_interactions)
        
        self.logger.info(f"✓ 数据集加载完成: {self.state.n_users} 用户, {self.state.n_contents} 内容, {self.state.n_interactions} 交互")
        
        if self.state.n_users > 0 and self.state.n_contents > 0:
            self.state.is_initialized = True
            
    def _load_dataset_from_dir(self, dir_path: str) -> Tuple[List[UserProfile], List[ContentItem], List[UserInteraction]]:
        """从目录加载数据集"""
        import json
        
        users = []
        contents = []
        interactions = []
        
        users_path = os.path.join(dir_path, 'users.json')
        if os.path.exists(users_path):
            with open(users_path, 'r', encoding='utf-8') as f:
                users_data = json.load(f)
                for ud in users_data:
                    user = UserProfile(
                        user_id=ud['user_id'],
                        persona_type=ud.get('persona_type', 'balanced'),
                        persona_name=ud.get('persona_name', '未知'),
                        age=ud.get('age', 25),
                        gender=ud.get('gender', '未知'),
                        location=ud.get('location', '未知'),
                        registration_date=datetime.fromisoformat(ud['registration_date']) if ud.get('registration_date') else datetime.now(),
                        last_active=datetime.fromisoformat(ud['last_active']) if ud.get('last_active') else datetime.now(),
                        interest_weights=ud.get('interest_weights', {}),
                        preference_vector=np.array(ud.get('preference_vector', [])),
                        metadata=ud.get('metadata', {})
                    )
                    users.append(user)
                    
        contents_path = os.path.join(dir_path, 'contents.json')
        if os.path.exists(contents_path):
            with open(contents_path, 'r', encoding='utf-8') as f:
                contents_data = json.load(f)
                for cd in contents_data:
                    content = ContentItem(
                        content_id=cd['content_id'],
                        content_type=cd.get('content_type', 'short_video'),
                        type_name=cd.get('type_name', '未知'),
                        title=cd.get('title', ''),
                        description=cd.get('description', ''),
                        feature_vector=np.array(cd.get('feature_vector', [])),
                        created_date=datetime.fromisoformat(cd['created_date']) if cd.get('created_date') else datetime.now(),
                        popularity=cd.get('popularity', 0.5),
                        metadata=cd.get('metadata', {})
                    )
                    contents.append(content)
                    
        interactions_path = os.path.join(dir_path, 'interactions.json')
        if os.path.exists(interactions_path):
            with open(interactions_path, 'r', encoding='utf-8') as f:
                interactions_data = json.load(f)
                for id_ in interactions_data:
                    interaction = UserInteraction(
                        interaction_id=id_['interaction_id'],
                        user_id=id_['user_id'],
                        content_id=id_['content_id'],
                        interaction_type=id_.get('interaction_type', 'view'),
                        rating=id_.get('rating'),
                        timestamp=datetime.fromisoformat(id_['timestamp']) if id_.get('timestamp') else datetime.now(),
                        duration_seconds=id_.get('duration_seconds'),
                        metadata=id_.get('metadata', {})
                    )
                    interactions.append(interaction)
                    
        return users, contents, interactions
    
    def generate_and_load_dataset(self,
                                   n_users: int = 1000,
                                   n_contents: int = 5000,
                                   n_meta_tasks: int = 100,
                                   save_dir: Optional[str] = None) -> List[Dict]:
        """
        生成并加载数据集
        
        Args:
            n_users: 用户数量
            n_contents: 内容数量
            n_meta_tasks: 元学习任务数量
            save_dir: 保存目录（可选）
            
        Returns:
            元学习任务列表
        """
        self.logger.info(f"生成数据集: {n_users} 用户, {n_contents} 内容...")
        
        users, contents, interactions, tasks = generate_complete_dataset(
            n_users=n_users,
            n_contents=n_contents,
            n_meta_tasks=n_meta_tasks,
            output_dir=save_dir,
            random_seed=42
        )
        
        self.load_dataset(users, contents, interactions)
        
        return tasks or []
    
    def _prepare_interactions_for_cf(self) -> List[Tuple[str, str, float]]:
        """准备协同过滤使用的交互数据"""
        cf_interactions = []
        
        for interaction in self.user_interactions:
            if interaction.rating is not None:
                rating = interaction.rating
            else:
                rating_weights = {
                    'view': 0.3,
                    'like': 0.6,
                    'share': 0.8,
                    'comment': 0.7,
                    'purchase': 0.95,
                    'rating': 0.8
                }
                rating = rating_weights.get(interaction.interaction_type, 0.5)
                
            if self.training_config.use_differential_privacy and self.differential_privacy:
                try:
                    if self.privacy_budget.can_consume(epsilon=0.1):
                        rating = self.differential_privacy.laplace_mechanism(rating, sensitivity=0.1)
                        self.privacy_budget.consume(epsilon=0.1)
                        self.logger.log_privacy_event("加噪", f"交互评分加噪，消耗 ε=0.1")
                except PrivacyBudgetExhaustedError:
                    self.logger.warning("隐私预算耗尽，跳过加噪")
                    
            cf_interactions.append((interaction.user_id, interaction.content_id, rating))
            
        return cf_interactions
    
    def train_meta_learner(self, 
                           tasks: List[Dict],
                           use_maml: bool = True,
                           use_prototypical: bool = False,
                           validation_tasks: Optional[List[Dict]] = None) -> Dict[str, Any]:
        """
        训练元学习器
        
        Args:
            tasks: 元学习任务列表
            use_maml: 是否使用 MAML
            use_prototypical: 是否使用 Prototypical Network
            validation_tasks: 验证任务
            
        Returns:
            训练结果
        """
        if not self.state.is_initialized:
            raise ModelNotInitializedError("推荐系统")
            
        if not tasks:
            raise InsufficientDataError(required=10, actual=0, context="元学习任务")
            
        self.logger.info(f"开始训练元学习器，任务数: {len(tasks)}")
        
        results = {}
        
        if use_maml:
            self.logger.info("训练 MAML 模型...")
            self.meta_learner_maml = MAML(config_path=self.config_path)
            
            first_task = tasks[0]
            if 'support_x' in first_task:
                input_dim = first_task['support_x'].shape[1]
                output_dim = 1
                self.meta_learner_maml.initialize_weights(input_dim, output_dim)
                
            history = self.meta_learner_maml.fit(tasks, validation_tasks)
            
            if history:
                final_loss = history[-1].get('query_loss', 0)
                self.logger.log_model_metrics("MAML", {'final_loss': final_loss})
                results['maml'] = {'final_loss': final_loss, 'n_episodes': len(history)}
                
        if use_prototypical:
            self.logger.info("训练 Prototypical Network...")
            self.meta_learner_proto = PrototypicalNetwork(config_path=self.config_path)
            
            first_task = tasks[0]
            if 'support_x' in first_task:
                input_dim = first_task['support_x'].shape[1]
                self.meta_learner_proto.initialize_weights(input_dim)
                
            history_proto = self.meta_learner_proto.fit(tasks, validation_tasks)
            
            if history_proto:
                final_acc = history_proto[-1].get('accuracy', 0)
                self.logger.log_model_metrics("Prototypical", {'accuracy': final_acc})
                results['prototypical'] = {'accuracy': final_acc, 'n_episodes': len(history_proto)}
                
        return results
    
    def train_latent_encoder(self,
                              use_vae: bool = False,
                              n_epochs: int = 100,
                              batch_size: int = 32) -> Dict[str, Any]:
        """
        训练隐空间编码器
        
        Args:
            use_vae: 是否使用 VAE
            n_epochs: 训练轮数
            batch_size: 批大小
            
        Returns:
            训练结果
        """
        if not self.state.is_initialized:
            raise ModelNotInitializedError("推荐系统")
            
        self.logger.info("训练隐空间编码器...")
        
        all_features = []
        
        for user_id, feat in self.user_features.items():
            all_features.append(feat)
            
        for content_id, feat in self.content_features.items():
            all_features.append(feat)
            
        if not all_features:
            raise InsufficientDataError(required=100, actual=0, context="特征数据")
            
        data = np.array(all_features, dtype=np.float32)
        
        input_dim = data.shape[1]
        latent_dim = self.config['latent_space']['latent_dim']
        
        results = {}
        
        if use_vae:
            self.logger.info("使用 VAE 编码器...")
            self.vae_encoder = VAEEncoder(config_path=self.config_path)
            self.vae_encoder.initialize_network(input_dim)
            
            self.vae_encoder.fit(data, n_epochs=n_epochs, batch_size=batch_size)
            results['vae'] = {'trained': True, 'latent_dim': latent_dim}
        else:
            self.logger.info("使用标准自编码器...")
            self.latent_encoder = LatentEncoder(config_path=self.config_path)
            self.latent_encoder.initialize_network(input_dim)
            
            self.latent_encoder.fit(data, n_epochs=n_epochs, batch_size=batch_size)
            results['autoencoder'] = {'trained': True, 'latent_dim': latent_dim}
            
        self._encode_all_to_latent()
        
        self.logger.info("✓ 隐空间编码器训练完成")
        return results
    
    def _encode_all_to_latent(self):
        """将所有用户和内容编码到隐空间"""
        self.logger.info("编码用户和内容到隐空间...")
        
        encoder = self.vae_encoder if self.vae_encoder else self.latent_encoder
        
        if encoder is None:
            self.logger.warning("编码器未训练，跳过隐空间编码")
            return
            
        for user_id, feat in self.user_features.items():
            try:
                latent = encoder.encode(feat.reshape(1, -1))
                self.latent_user_features[user_id] = latent.flatten()
            except Exception as e:
                self.logger.debug(f"用户 {user_id} 编码失败: {e}")
                
        for content_id, feat in self.content_features.items():
            try:
                latent = encoder.encode(feat.reshape(1, -1))
                self.latent_content_features[content_id] = latent.flatten()
            except Exception as e:
                self.logger.debug(f"内容 {content_id} 编码失败: {e}")
                
        self.logger.info(f"✓ 编码完成: {len(self.latent_user_features)} 用户, {len(self.latent_content_features)} 内容")
        
    def train_feature_transfer(self,
                                source_user_ids: List[str],
                                target_user_ids: List[str],
                                method: str = 'coral') -> Dict[str, Any]:
        """
        训练特征迁移
        
        Args:
            source_user_ids: 源域用户ID
            target_user_ids: 目标域用户ID
            method: 迁移方法 ('coral', 'tca', 'instance_weighting')
            
        Returns:
            训练结果
        """
        if not self.state.is_initialized:
            raise ModelNotInitializedError("推荐系统")
            
        self.logger.info(f"执行特征迁移，方法: {method}")
        
        source_features = []
        for uid in source_user_ids:
            if uid in self.user_features:
                source_features.append(self.user_features[uid])
                
        target_features = []
        for uid in target_user_ids:
            if uid in self.user_features:
                target_features.append(self.user_features[uid])
                
        if not source_features or not target_features:
            raise InsufficientDataError(required=10, actual=min(len(source_features), len(target_features)), 
                                        context="特征迁移数据")
            
        source_data = np.array(source_features, dtype=np.float32)
        target_data = np.array(target_features, dtype=np.float32)
        
        source_labels = np.zeros(len(source_data))
        target_labels = np.ones(len(target_data))
        
        self.feature_transfer = FeatureTransfer()
        
        aligned_source, aligned_target = self.feature_transfer.domain_adaptive_feature_transfer(
            source_data,
            source_labels,
            target_data,
            method=method
        )
        
        for i, uid in enumerate(source_user_ids[:len(aligned_source)]):
            if uid in self.user_features:
                self.user_features[uid] = aligned_source[i]
                
        for i, uid in enumerate(target_user_ids[:len(aligned_target)]):
            if uid in self.user_features:
                self.user_features[uid] = aligned_target[i]
                
        self.logger.info(f"✓ 特征迁移完成: 源域 {len(source_data)} -> 目标域 {len(target_data)}")
        
        return {
            'method': method,
            'source_samples': len(source_data),
            'target_samples': len(target_data),
            'aligned': True
        }
    
    def train_recommendation_models(self,
                                      use_user_cf: bool = True,
                                      use_item_cf: bool = True,
                                      use_mf: bool = True,
                                      use_clustering: bool = True,
                                      use_latent_features: bool = True) -> Dict[str, Any]:
        """
        训练推荐模型
        
        Args:
            use_user_cf: 是否使用 UserCF
            use_item_cf: 是否使用 ItemCF
            use_mf: 是否使用矩阵分解
            use_clustering: 是否使用聚类
            use_latent_features: 是否使用隐空间特征
            
        Returns:
            训练结果
        """
        if not self.state.is_initialized:
            raise ModelNotInitializedError("推荐系统")
            
        self.logger.info("训练推荐模型...")
        
        cf_interactions = self._prepare_interactions_for_cf()
        
        if not cf_interactions:
            raise InsufficientDataError(required=10, actual=0, context="交互数据")
            
        results = {}
        
        features_for_clustering = self.user_features
        if use_latent_features and self.latent_user_features:
            features_for_clustering = {k: self.latent_user_features.get(k, v) 
                                        for k, v in self.user_features.items()}
            
        user_ids = list(features_for_clustering.keys())
        item_ids = list(self.content_features.keys())
        
        if use_user_cf:
            self.logger.info("训练 UserCF...")
            self.user_cf = UserCF(n_neighbors=20, config_path=self.config_path)
            self.user_cf.fit(cf_interactions, user_ids, item_ids)
            results['user_cf'] = {'trained': True, 'n_users': len(self.user_cf.user_id_map)}
            
        if use_item_cf:
            self.logger.info("训练 ItemCF...")
            self.item_cf = ItemCF(n_neighbors=20, config_path=self.config_path)
            self.item_cf.fit(cf_interactions, user_ids, item_ids)
            results['item_cf'] = {'trained': True, 'n_items': len(self.item_cf.item_id_map)}
            
        if use_mf:
            self.logger.info("训练矩阵分解...")
            self.matrix_factorization = MatrixFactorization(
                latent_dim=self.training_config.mf_latent_dim,
                n_epochs=self.training_config.recommendation_epochs,
                config_path=self.config_path
            )
            self.matrix_factorization.fit(cf_interactions, user_ids, item_ids)
            results['matrix_factorization'] = {'trained': True}
            
        if use_clustering:
            self.logger.info("训练混合推荐器（含聚类）...")
            self.recommender = HybridRecommender(config_path=self.config_path)
            
            n_clusters = self.config['clustering']['n_clusters']
            actual_users = min(n_clusters + 5, len(features_for_clustering))
            
            if actual_users >= n_clusters:
                self.recommender.fit(
                    user_features=features_for_clustering,
                    content_features=self.content_features,
                    user_interactions=cf_interactions,
                    content_types=self.content_types,
                    use_clustering=True,
                    use_user_cf=False,
                    use_item_cf=False,
                    use_mf=False
                )
                results['hybrid_clustering'] = {'trained': True}
            else:
                self.logger.warning(f"用户数量不足 ({actual_users} < {n_clusters})，跳过聚类")
                
        self.state.is_trained = True
        self.state.last_training_time = datetime.now()
        
        self.logger.info("✓ 推荐模型训练完成")
        return results
    
    def train_full_pipeline(self,
                             meta_tasks: List[Dict] = None,
                             generate_tasks: bool = True,
                             n_meta_tasks: int = 100) -> Dict[str, Any]:
        """
        完整训练流水线
        
        Args:
            meta_tasks: 元学习任务（可选）
            generate_tasks: 是否自动生成任务
            n_meta_tasks: 生成的任务数量
            
        Returns:
            训练结果
        """
        if not self.state.is_initialized:
            raise ModelNotInitializedError("推荐系统")
            
        self.logger.info("=" * 60)
        self.logger.info("开始完整训练流水线")
        self.logger.info("=" * 60)
        
        all_results = {}
        start_time = time.time()
        
        if generate_tasks and not meta_tasks and self.user_data:
            from .data import StructuredDataGenerator
            
            users_list = list(self.user_data.values())
            contents_list = list(self.content_data.values())
            
            generator = StructuredDataGenerator(random_seed=42)
            meta_tasks = generator.generate_meta_learning_tasks(
                users_list,
                contents_list,
                n_tasks=n_meta_tasks
            )
            
        if meta_tasks:
            meta_results = self.train_meta_learner(
                tasks=meta_tasks,
                use_maml=True,
                use_prototypical=False
            )
            all_results['meta_learning'] = meta_results
            
        latent_results = self.train_latent_encoder(use_vae=False)
        all_results['latent_encoder'] = latent_results
        
        if len(self.user_features) >= 20:
            user_ids = list(self.user_features.keys())
            np.random.seed(42)
            np.random.shuffle(user_ids)
            
            split_idx = int(len(user_ids) * 0.7)
            source_users = user_ids[:split_idx]
            target_users = user_ids[split_idx:]
            
            if len(source_users) >= 10 and len(target_users) >= 10:
                try:
                    transfer_results = self.train_feature_transfer(
                        source_users,
                        target_users,
                        method='coral'
                    )
                    all_results['feature_transfer'] = transfer_results
                except Exception as e:
                    self.logger.warning(f"特征迁移跳过: {e}")
                    
        rec_results = self.train_recommendation_models(
            use_user_cf=True,
            use_item_cf=True,
            use_mf=True,
            use_clustering=True
        )
        all_results['recommendation'] = rec_results
        
        total_time = time.time() - start_time
        all_results['total_time_seconds'] = total_time
        
        self.logger.info(f"完整训练流水线完成，总耗时: {total_time:.2f} 秒")
        self.logger.info("=" * 60)
        
        return all_results
    
    def adapt_user_preference(self,
                               user_id: str,
                               support_content_ids: List[str],
                               support_ratings: List[float],
                               use_maml: bool = True) -> Dict[str, Any]:
        """
        小样本适应用户偏好
        
        Args:
            user_id: 用户ID
            support_content_ids: 支持集内容ID
            support_ratings: 支持集评分
            use_maml: 是否使用 MAML 进行适应
            
        Returns:
            适应结果
        """
        if not self.state.is_initialized:
            raise ModelNotInitializedError("推荐系统")
            
        if len(support_content_ids) < 3:
            raise InsufficientDataError(
                required=3, 
                actual=len(support_content_ids), 
                context=f"用户 {user_id} 的小样本支持集"
            )
            
        self.logger.info(f"小样本适应用户 {user_id}，支持集大小: {len(support_content_ids)}")
        
        support_x_list = []
        valid_content_ids = []
        valid_ratings = []
        
        for cid, rating in zip(support_content_ids, support_ratings):
            if cid in self.content_features:
                support_x_list.append(self.content_features[cid])
                valid_content_ids.append(cid)
                valid_ratings.append(rating)
                
        if not support_x_list:
            raise DataNotFoundError("支持集内容特征", ",".join(support_content_ids))
            
        support_x = np.array(support_x_list, dtype=np.float32)
        support_y = np.array(valid_ratings, dtype=np.float32)
        
        result = {
            'user_id': user_id,
            'support_set_size': len(valid_content_ids),
            'valid_contents': valid_content_ids,
            'adapted': False
        }
        
        if use_maml and self.meta_learner_maml:
            try:
                adapted_weights, adapted_biases = self.meta_learner_maml.inner_loop(support_x, support_y)
                result['maml_adapted'] = True
                result['adapted_weights_shape'] = {k: v.shape for k, v in adapted_weights.items()}
                result['adapted'] = True
                
                if user_id not in self.user_data:
                    self.logger.warning(f"用户 {user_id} 未注册，创建临时用户数据")
                    
            except Exception as e:
                self.logger.error(f"MAML 适应失败: {e}")
                result['maml_error'] = str(e)
                
        if self.user_cf or self.item_cf or self.matrix_factorization:
            for cid, rating in zip(valid_content_ids, valid_ratings):
                interaction = UserInteraction(
                    interaction_id=f"adapt_{user_id}_{cid}_{int(time.time())}",
                    user_id=user_id,
                    content_id=cid,
                    interaction_type='rating',
                    rating=rating,
                    timestamp=datetime.now()
                )
                self.user_interactions.append(interaction)
                
        result['models_updated'] = True
        
        self.logger.info(f"✓ 用户 {user_id} 偏好适应完成")
        return result
    
    def _predict_with_models(self,
                               user_id: str,
                               content_id: str) -> Dict[str, float]:
        """
        使用所有可用模型预测评分
        
        Args:
            user_id: 用户ID
            content_id: 内容ID
            
        Returns:
            各模型的预测评分
        """
        predictions = {}
        
        if self.user_cf and self.user_cf.is_trained:
            try:
                predictions['user_cf'] = float(self.user_cf.predict(user_id, content_id))
            except Exception:
                pass
                
        if self.item_cf and self.item_cf.is_trained:
            try:
                predictions['item_cf'] = float(self.item_cf.predict(user_id, content_id))
            except Exception:
                pass
                
        if self.matrix_factorization and self.matrix_factorization.is_trained:
            try:
                predictions['matrix_factorization'] = float(self.matrix_factorization.predict(user_id, content_id))
            except Exception:
                pass
                
        if self.meta_learner_maml and self.meta_learner_maml.is_trained:
            if content_id in self.content_features:
                try:
                    query_x = self.content_features[content_id].reshape(1, -1)
                    meta_pred = self.meta_learner_maml.predict(query_x)
                    predictions['maml'] = float(meta_pred[0] if hasattr(meta_pred, '__len__') else meta_pred)
                except Exception:
                    pass
                    
        if self.latent_user_features and self.latent_content_features:
            if user_id in self.latent_user_features and content_id in self.latent_content_features:
                user_latent = self.latent_user_features[user_id]
                content_latent = self.latent_content_features[content_id]
                
                norm_u = np.linalg.norm(user_latent)
                norm_c = np.linalg.norm(content_latent)
                
                if norm_u > 0 and norm_c > 0:
                    similarity = np.dot(user_latent, content_latent) / (norm_u * norm_c)
                    predictions['latent_similarity'] = float(0.5 + similarity * 0.4)
                    
        return predictions
    
    def _get_ensemble_score(self, predictions: Dict[str, float]) -> float:
        """
        集成多个模型的预测结果
        
        Args:
            predictions: 各模型的预测
            
        Returns:
            集成后的分数
        """
        if not predictions:
            return 0.5
            
        weights = {
            'maml': 0.25,
            'matrix_factorization': 0.25,
            'user_cf': 0.2,
            'item_cf': 0.2,
            'latent_similarity': 0.1
        }
        
        total_weight = 0.0
        weighted_sum = 0.0
        
        for model_name, score in predictions.items():
            weight = weights.get(model_name, 0.1)
            weighted_sum += weight * score
            total_weight += weight
            
        if total_weight > 0:
            return weighted_sum / total_weight
            
        return np.mean(list(predictions.values()))
    
    def recommend_for_user(self,
                            user_id: str,
                            top_k: int = 10,
                            exclude_history: bool = True,
                            include_diversity: bool = True,
                            exploration: bool = True) -> List[Dict[str, Any]]:
        """
        为用户生成推荐
        
        Args:
            user_id: 用户ID
            top_k: 推荐数量
            exclude_history: 是否排除历史交互
            include_diversity: 是否包含多样性增强
            exploration: 是否启用探索
            
        Returns:
            推荐列表，包含内容ID、分数、原因等信息
        """
        if not self.state.is_initialized:
            raise ModelNotInitializedError("推荐系统")
            
        start_time = time.time()
        
        self.logger.debug(f"为用户 {user_id} 生成推荐...")
        
        interacted_contents = set()
        if exclude_history:
            for interaction in self.user_interactions:
                if interaction.user_id == user_id:
                    interacted_contents.add(interaction.content_id)
                    
        candidate_contents = [
            cid for cid in self.content_features.keys()
            if cid not in interacted_contents
        ]
        
        if not candidate_contents:
            self.logger.warning(f"用户 {user_id} 没有可用的候选内容")
            raise NoCandidatesError(user_id)
            
        is_cold_start = user_id not in self.user_features
        
        if is_cold_start:
            self.logger.debug(f"用户 {user_id} 是冷启动用户")
            
        all_scores = []
        
        for content_id in candidate_contents[:1000]:
            predictions = self._predict_with_models(user_id, content_id)
            final_score = self._get_ensemble_score(predictions)
            
            all_scores.append({
                'content_id': content_id,
                'base_score': final_score,
                'model_predictions': predictions,
                'content_type': self.content_types.get(content_id, 'unknown')
            })
            
        all_scores.sort(key=lambda x: x['base_score'], reverse=True)
        
        final_recommendations = []
        selected_types = set()
        
        for item in all_scores[:top_k * 2]:
            content_id = item['content_id']
            score = item['base_score']
            ctype = item['content_type']
            
            if exploration and np.random.random() < self.training_config.exploration_rate:
                if ctype not in selected_types or not include_diversity:
                    final_recommendations.append(item)
                    selected_types.add(ctype)
            else:
                if include_diversity and ctype in selected_types:
                    continue
                final_recommendations.append(item)
                selected_types.add(ctype)
                
            if len(final_recommendations) >= top_k:
                break
                
        for i, rec in enumerate(final_recommendations):
            content_id = rec['content_id']
            content_data = self.content_data.get(content_id)
            
            rec_info = {
                'rank': i + 1,
                'content_id': content_id,
                'score': rec['base_score'],
                'content_type': rec['content_type'],
                'type_name': self._get_content_type_name(rec['content_type']),
                'model_contributions': rec.get('model_predictions', {}),
                'reason': self._generate_reason(rec)
            }
            
            if content_data:
                rec_info['title'] = content_data.title
                rec_info['popularity'] = content_data.popularity
                
            final_recommendations[i] = rec_info
            
        duration_ms = (time.time() - start_time) * 1000
        
        self.logger.log_recommendation(user_id, len(final_recommendations), duration_ms)
        
        return final_recommendations
    
    def _get_content_type_name(self, content_type: str) -> str:
        """获取内容类型名称"""
        type_names = {
            'cultural_creative': '文创内容',
            'learning_resource': '学习资源',
            'short_video': '休闲短视频',
            'interest_expansion': '兴趣拓展服务'
        }
        return type_names.get(content_type, content_type)
    
    def _generate_reason(self, rec_item: Dict) -> str:
        """生成推荐原因"""
        reasons = []
        predictions = rec_item.get('model_predictions', {})
        
        if 'maml' in predictions:
            reasons.append("基于您的兴趣偏好")
        if 'user_cf' in predictions or 'item_cf' in predictions:
            reasons.append("相似用户喜欢")
        if 'latent_similarity' in predictions:
            reasons.append("与您的兴趣匹配")
            
        if not reasons:
            ctype = rec_item.get('content_type', 'unknown')
            type_name = self._get_content_type_name(ctype)
            reasons.append(f"精选{type_name}")
            
        return "、".join(reasons)
    
    def add_user_interaction(self,
                             user_id: str,
                             content_id: str,
                             interaction_type: str = 'view',
                             rating: Optional[float] = None,
                             apply_privacy: bool = True) -> UserInteraction:
        """
        添加用户交互
        
        Args:
            user_id: 用户ID
            content_id: 内容ID
            interaction_type: 交互类型
            rating: 评分（可选）
            apply_privacy: 是否应用隐私保护
            
        Returns:
            交互记录
        """
        if not self.state.is_initialized:
            raise ModelNotInitializedError("推荐系统")
            
        if content_id not in self.content_features:
            raise DataNotFoundError("内容", content_id)
            
        original_rating = rating
        
        if apply_privacy and self.training_config.use_differential_privacy:
            if rating is not None and self.differential_privacy:
                try:
                    if self.privacy_budget.can_consume(epsilon=0.05):
                        rating = self.differential_privacy.laplace_mechanism(rating, sensitivity=0.1)
                        self.privacy_budget.consume(epsilon=0.05)
                        self.logger.log_privacy_event(
                            "交互评分加噪",
                            f"用户 {user_id}, 内容 {content_id}, ε消耗 0.05"
                        )
                except PrivacyBudgetExhaustedError:
                    self.logger.warning("隐私预算耗尽，跳过加噪")
                    
        interaction = UserInteraction(
            interaction_id=f"inter_{int(time.time() * 1e6)}_{np.random.randint(0, 1000)}",
            user_id=user_id,
            content_id=content_id,
            interaction_type=interaction_type,
            rating=rating,
            timestamp=datetime.now(),
            metadata={
                'original_rating': original_rating,
                'privacy_applied': apply_privacy
            }
        )
        
        self.user_interactions.append(interaction)
        
        if self.user_data_manager:
            try:
                encrypted_interaction = {
                    'user_id': user_id,
                    'content_id': content_id,
                    'type': interaction_type,
                    'rating': rating,
                    'timestamp': datetime.now().isoformat()
                }
                
                if self.data_encryptor:
                    encrypted = self.data_encryptor.encrypt_dict(encrypted_interaction)
                    self.logger.log_privacy_event("交互加密", f"用户 {user_id}")
                    
            except Exception as e:
                self.logger.debug(f"本地存储失败: {e}")
                
        self.logger.log_interaction(user_id, content_id, interaction_type, rating)
        
        return interaction
    
    def get_privacy_status(self) -> Dict[str, Any]:
        """
        获取隐私状态
        
        Returns:
            隐私状态信息
        """
        status = {
            'differential_privacy_enabled': self.training_config.use_differential_privacy,
            'data_encryption_enabled': self.data_encryptor is not None,
            'local_storage_enabled': self.user_data_manager is not None
        }
        
        if self.privacy_budget:
            remaining = self.privacy_budget.get_remaining_budget()
            status['privacy_budget'] = {
                'initial_epsilon': self.privacy_budget.initial_epsilon,
                'initial_delta': self.privacy_budget.initial_delta,
                'remaining_epsilon': remaining[0],
                'remaining_delta': remaining[1],
                'is_exhausted': self.privacy_budget.is_exhausted()
            }
            
        return status
    
    def save_model(self, path: Optional[str] = None) -> str:
        """
        保存模型
        
        Args:
            path: 保存路径（可选）
            
        Returns:
            保存的路径
        """
        if path is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            path = os.path.join(self.model_dir, f"model_v{self.SYSTEM_VERSION}_{timestamp}")
            
        Path(path).mkdir(parents=True, exist_ok=True)
        
        self.logger.info(f"保存模型到: {path}")
        
        try:
            metadata = {
                'system_version': self.SYSTEM_VERSION,
                'model_version': self.state.model_version,
                'saved_at': datetime.now().isoformat(),
                'is_trained': self.state.is_trained,
                'n_users': self.state.n_users,
                'n_contents': self.state.n_contents,
                'n_interactions': self.state.n_interactions,
                'config': self.config
            }
            
            with open(os.path.join(path, 'metadata.json'), 'w', encoding='utf-8') as f:
                json.dump(metadata, f, ensure_ascii=False, indent=2)
                
            model_state = {
                'user_features': self.user_features,
                'content_features': self.content_features,
                'content_types': self.content_types,
                'latent_user_features': self.latent_user_features,
                'latent_content_features': self.latent_content_features
            }
            
            with open(os.path.join(path, 'features.pkl'), 'wb') as f:
                pickle.dump(model_state, f)
                
            if self.meta_learner_maml and self.meta_learner_maml.is_trained:
                maml_path = os.path.join(path, 'maml_model.pkl')
                self.meta_learner_maml.save_model(maml_path)
                
            if self.latent_encoder and hasattr(self.latent_encoder, 'save_encoder'):
                latent_path = os.path.join(path, 'latent_encoder.pkl')
                self.latent_encoder.save_encoder(latent_path)
                
            interaction_data = {
                'interactions': [
                    {
                        'user_id': i.user_id,
                        'content_id': i.content_id,
                        'type': i.interaction_type,
                        'rating': i.rating,
                        'timestamp': i.timestamp.isoformat()
                    }
                    for i in self.user_interactions
                ]
            }
            
            with open(os.path.join(path, 'interactions.json'), 'w', encoding='utf-8') as f:
                json.dump(interaction_data, f, ensure_ascii=False)
                
            self.logger.log_model_save("完整推荐系统", path)
            
        except Exception as e:
            self.logger.error(f"模型保存失败: {e}")
            raise ModelSaveError("完整推荐系统", path, e) from e
            
        return path
    
    def load_model(self, path: str) -> None:
        """
        加载模型
        
        Args:
            path: 模型路径
        """
        if not os.path.exists(path):
            raise ModelLoadError("推荐系统", path)
            
        self.logger.info(f"从 {path} 加载模型...")
        
        try:
            metadata_path = os.path.join(path, 'metadata.json')
            if os.path.exists(metadata_path):
                with open(metadata_path, 'r', encoding='utf-8') as f:
                    metadata = json.load(f)
                    
                self.logger.info(f"模型版本: {metadata.get('model_version')}")
                self.logger.info(f"保存时间: {metadata.get('saved_at')}")
                
                if 'config' in metadata:
                    self.config.update(metadata['config'])
                    
            features_path = os.path.join(path, 'features.pkl')
            if os.path.exists(features_path):
                with open(features_path, 'rb') as f:
                    model_state = pickle.load(f)
                    
                self.user_features = model_state.get('user_features', {})
                self.content_features = model_state.get('content_features', {})
                self.content_types = model_state.get('content_types', {})
                self.latent_user_features = model_state.get('latent_user_features', {})
                self.latent_content_features = model_state.get('latent_content_features', {})
                
            maml_path = os.path.join(path, 'maml_model.pkl')
            if os.path.exists(maml_path):
                self.meta_learner_maml = MAML(config_path=self.config_path)
                self.meta_learner_maml.load_model(maml_path)
                
            latent_path = os.path.join(path, 'latent_encoder.pkl')
            if os.path.exists(latent_path):
                self.latent_encoder = LatentEncoder(config_path=self.config_path)
                self.latent_encoder.load_encoder(latent_path)
                
            interactions_path = os.path.join(path, 'interactions.json')
            if os.path.exists(interactions_path):
                with open(interactions_path, 'r', encoding='utf-8') as f:
                    interaction_data = json.load(f)
                    
                self.user_interactions = []
                for id_ in interaction_data.get('interactions', []):
                    interaction = UserInteraction(
                        interaction_id=f"loaded_{id_['user_id']}_{id_['content_id']}",
                        user_id=id_['user_id'],
                        content_id=id_['content_id'],
                        interaction_type=id_.get('type', 'view'),
                        rating=id_.get('rating'),
                        timestamp=datetime.fromisoformat(id_['timestamp']) if id_.get('timestamp') else datetime.now()
                    )
                    self.user_interactions.append(interaction)
                    
            self.state.n_users = len(self.user_features)
            self.state.n_contents = len(self.content_features)
            self.state.n_interactions = len(self.user_interactions)
            self.state.is_initialized = self.state.n_users > 0 and self.state.n_contents > 0
            self.state.is_trained = True
            
            self.logger.log_model_load("完整推荐系统", path)
            self.logger.info(f"✓ 模型加载完成: {self.state.n_users} 用户, {self.state.n_contents} 内容")
            
        except Exception as e:
            self.logger.error(f"模型加载失败: {e}")
            raise ModelLoadError("推荐系统", path, e) from e
            
    def get_system_stats(self) -> Dict[str, Any]:
        """
        获取系统统计信息
        
        Returns:
            统计信息
        """
        stats = {
            'system_version': self.SYSTEM_VERSION,
            'model_version': self.state.model_version,
            'is_initialized': self.state.is_initialized,
            'is_trained': self.state.is_trained,
            'last_training_time': self.state.last_training_time.isoformat() if self.state.last_training_time else None,
            'data': {
                'n_users': self.state.n_users,
                'n_contents': self.state.n_contents,
                'n_interactions': self.state.n_interactions
            },
            'content_types': {},
            'models': {},
            'privacy': self.get_privacy_status()
        }
        
        type_counts: Dict[str, int] = {}
        for ctype in self.content_types.values():
            type_counts[ctype] = type_counts.get(ctype, 0) + 1
            
        for ctype, count in type_counts.items():
            stats['content_types'][self._get_content_type_name(ctype)] = count
            
        if self.meta_learner_maml:
            stats['models']['maml_trained'] = self.meta_learner_maml.is_trained
        if self.meta_learner_proto:
            stats['models']['prototypical_trained'] = self.meta_learner_proto.is_trained
        if self.latent_encoder:
            stats['models']['latent_encoder_available'] = True
        if self.vae_encoder:
            stats['models']['vae_encoder_available'] = True
        if self.user_cf:
            stats['models']['user_cf_trained'] = self.user_cf.is_trained
        if self.item_cf:
            stats['models']['item_cf_trained'] = self.item_cf.is_trained
        if self.matrix_factorization:
            stats['models']['matrix_factorization_trained'] = self.matrix_factorization.is_trained
        if self.recommender:
            stats['models']['hybrid_recommender_available'] = True
            
        stats['latent_features'] = {
            'users_encoded': len(self.latent_user_features),
            'contents_encoded': len(self.latent_content_features)
        }
        
        return stats
    
    def recommend_for_cold_start_user(self,
                                        sample_content_ids: List[str],
                                        sample_ratings: List[float],
                                        user_id: str = "cold_start_user",
                                        top_k: int = 10) -> Tuple[List[Dict], Dict]:
        """
        为冷启动用户提供快速推荐
        
        Args:
            sample_content_ids: 样本内容ID列表（用户历史交互）
            sample_ratings: 样本评分列表
            user_id: 用户ID
            top_k: 推荐数量
            
        Returns:
            (推荐列表, 适应结果)
        """
        self.logger.info(f"处理冷启动用户 {user_id}，样本数: {len(sample_content_ids)}")
        
        if len(sample_content_ids) < 3:
            raise ColdStartError(user_id=user_id)
            
        adapt_result = self.adapt_user_preference(
            user_id=user_id,
            support_content_ids=sample_content_ids,
            support_ratings=sample_ratings,
            use_maml=True
        )
        
        recommendations = self.recommend_for_user(
            user_id=user_id,
            top_k=top_k,
            exclude_history=True
        )
        
        return recommendations, adapt_result
