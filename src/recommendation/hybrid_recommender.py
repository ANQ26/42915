import numpy as np
from typing import Dict, List, Tuple, Any, Optional, Callable
from abc import ABC, abstractmethod
import yaml

from .clustering import HybridClustering
from .collaborative_filtering import UserCF, ItemCF, MatrixFactorization


class HybridRecommender:
    """
    混合推荐器
    结合聚类、协同过滤、内容特征等多种推荐策略
    """
    
    def __init__(self, config_path: Optional[str] = None):
        """
        初始化混合推荐器
        
        Args:
            config_path: 配置文件路径
        """
        self.config = self._load_config(config_path)
        
        self.top_k = self.config['recommendation']['top_k']
        self.diversity_weight = self.config['recommendation']['diversity_weight']
        self.novelty_weight = self.config['recommendation']['novelty_weight']
        self.exploration_rate = self.config['recommendation']['exploration_rate']
        
        # 各推荐组件
        self.clustering: Optional[HybridClustering] = None
        self.user_cf: Optional[UserCF] = None
        self.item_cf: Optional[ItemCF] = None
        self.matrix_factorization: Optional[MatrixFactorization] = None
        
        # 组件权重
        self.component_weights: Dict[str, float] = {
            'clustering': 0.25,
            'user_cf': 0.25,
            'item_cf': 0.25,
            'mf': 0.25
        }
        
        # 内容类型权重
        self.content_type_weights: Dict[str, float] = {}
        
        # 用户历史记录
        self.user_history: Dict[Any, List[Any]] = {}
        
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
                'novelty_weight': 0.2,
                'exploration_rate': 0.1
            },
            'content_types': [
                {'type': 'cultural_creative', 'name': '文创内容', 'weight': 0.25},
                {'type': 'learning_resource', 'name': '学习资源', 'weight': 0.30},
                {'type': 'short_video', 'name': '休闲短视频', 'weight': 0.25},
                {'type': 'interest_expansion', 'name': '兴趣拓展服务', 'weight': 0.20}
            ]
        }
        
        if config_path:
            try:
                with open(config_path, 'r', encoding='utf-8') as f:
                    loaded_config = yaml.safe_load(f)
                    default_config.update(loaded_config)
            except (FileNotFoundError, yaml.YAMLError):
                pass
                
        # 提取内容类型权重
        if 'content_types' in default_config:
            for ct in default_config['content_types']:
                self.content_type_weights[ct['type']] = ct.get('weight', 0.25)
                
        return default_config
    
    def set_component_weights(self, weights: Dict[str, float]) -> None:
        """
        设置各推荐组件的权重
        
        Args:
            weights: 组件权重字典
        """
        total = sum(weights.values())
        if total > 0:
            self.component_weights = {k: v / total for k, v in weights.items()}
            
    def fit(self,
            user_features: Dict[Any, np.ndarray],
            content_features: Dict[Any, np.ndarray],
            user_interactions: List[Tuple[Any, Any, float]],
            content_types: Optional[Dict[Any, str]] = None,
            use_clustering: bool = True,
            use_user_cf: bool = True,
            use_item_cf: bool = True,
            use_mf: bool = True) -> 'HybridRecommender':
        """
        训练混合推荐模型
        
        Args:
            user_features: 用户特征
            content_features: 内容特征
            user_interactions: 用户交互记录 (user_id, content_id, rating)
            content_types: 内容类型映射
            use_clustering: 是否使用聚类
            use_user_cf: 是否使用 UserCF
            use_item_cf: 是否使用 ItemCF
            use_mf: 是否使用矩阵分解
            
        Returns:
            自身
        """
        # 整理用户历史
        for user_id, content_id, _ in user_interactions:
            if user_id not in self.user_history:
                self.user_history[user_id] = []
            self.user_history[user_id].append(content_id)
            
        # 提取用户和物品ID
        user_ids = list(user_features.keys())
        content_ids = list(content_features.keys())
        
        # 训练各组件
        if use_clustering:
            self.clustering = HybridClustering(config_path=None)
            
            # 转换交互格式
            interaction_dict: Dict[Any, List[Any]] = {}
            for user_id, content_id, _ in user_interactions:
                if user_id not in interaction_dict:
                    interaction_dict[user_id] = []
                interaction_dict[user_id].append(content_id)
                
            self.clustering.fit(user_features, content_features, interaction_dict, content_types)
            
        if use_user_cf:
            self.user_cf = UserCF(n_neighbors=20, config_path=None)
            self.user_cf.fit(user_interactions, user_ids, content_ids)
            
        if use_item_cf:
            self.item_cf = ItemCF(n_neighbors=20, config_path=None)
            self.item_cf.fit(user_interactions, user_ids, content_ids)
            
        if use_mf:
            self.matrix_factorization = MatrixFactorization(
                latent_dim=64, learning_rate=0.001, n_epochs=50, config_path=None
            )
            self.matrix_factorization.fit(user_interactions, user_ids, content_ids)
            
        self.is_trained = True
        return self
    
    def _get_clustering_scores(self, user_id: Any, candidate_contents: List[Any]) -> Dict[Any, float]:
        """
        获取聚类推荐分数
        
        Args:
            user_id: 用户ID
            candidate_contents: 候选内容列表
            
        Returns:
            内容ID到分数的映射
        """
        scores = {}
        
        if self.clustering is None:
            return scores
            
        # 获取推荐的内容簇
        recommended_clusters = self.clustering.get_recommended_clusters(user_id, top_k=10)
        
        if not recommended_clusters:
            return scores
            
        # 计算每个内容的分数（基于所属簇的偏好）
        cluster_preferences = {cluster: score for cluster, score in recommended_clusters}
        
        for content_id in candidate_contents:
            if content_id in self.clustering.content_clustering.content_cluster_map:
                cluster = self.clustering.content_clustering.content_cluster_map[content_id]
                scores[content_id] = cluster_preferences.get(cluster, 0.0)
            else:
                scores[content_id] = 0.0
                
        # 归一化
        if scores:
            max_score = max(scores.values())
            min_score = min(scores.values())
            if max_score > min_score:
                scores = {k: (v - min_score) / (max_score - min_score) for k, v in scores.items()}
                
        return scores
    
    def _get_cf_scores(self, user_id: Any, candidate_contents: List[Any],
                       cf_model: Any) -> Dict[Any, float]:
        """
        获取协同过滤推荐分数
        
        Args:
            user_id: 用户ID
            candidate_contents: 候选内容列表
            cf_model: 协同过滤模型
            
        Returns:
            内容ID到分数的映射
        """
        scores = {}
        
        if cf_model is None:
            return scores
            
        try:
            for content_id in candidate_contents:
                try:
                    scores[content_id] = cf_model.predict(user_id, content_id)
                except:
                    scores[content_id] = 0.5
        except:
            pass
            
        # 归一化
        if scores:
            values = np.array(list(scores.values()))
            if np.max(values) > np.min(values):
                scores = {k: (v - np.min(values)) / (np.max(values) - np.min(values)) 
                         for k, v in scores.items()}
                         
        return scores
    
    def _get_content_type_score(self, content_id: Any, content_types: Optional[Dict[Any, str]],
                                 user_type_preferences: Dict[str, float]) -> float:
        """
        获取内容类型权重分数
        
        Args:
            content_id: 内容ID
            content_types: 内容类型映射
            user_type_preferences: 用户类型偏好
            
        Returns:
            类型权重分数
        """
        if content_types is None or content_id not in content_types:
            return 1.0
            
        content_type = content_types[content_id]
        
        # 结合用户偏好和全局权重
        user_pref = user_type_preferences.get(content_type, 0.5)
        global_weight = self.content_type_weights.get(content_type, 0.25)
        
        return (user_pref + global_weight) / 2.0
    
    def _compute_user_type_preferences(self, user_id: Any, content_types: Optional[Dict[Any, str]]) -> Dict[str, float]:
        """
        计算用户对各内容类型的偏好
        
        Args:
            user_id: 用户ID
            content_types: 内容类型映射
            
        Returns:
            类型偏好字典
        """
        preferences = {k: 0.5 for k in self.content_type_weights}
        
        if user_id not in self.user_history or content_types is None:
            return preferences
            
        # 统计历史交互中的类型分布
        type_counts: Dict[str, int] = {}
        total = 0
        
        for content_id in self.user_history[user_id]:
            if content_id in content_types:
                ctype = content_types[content_id]
                type_counts[ctype] = type_counts.get(ctype, 0) + 1
                total += 1
                
        if total > 0:
            for ctype in preferences:
                preferences[ctype] = type_counts.get(ctype, 0) / total
                
        return preferences
    
    def recommend(self, user_id: Any, top_k: int = 10,
                  content_types: Optional[Dict[Any, str]] = None,
                  exclude_history: bool = True,
                  exploration: bool = True) -> List[Tuple[Any, float, str]]:
        """
        混合推荐
        
        Args:
            user_id: 用户ID
            top_k: 推荐数量
            content_types: 内容类型映射
            exclude_history: 是否排除历史交互
            exploration: 是否启用探索
            
        Returns:
            (内容ID, 综合分数, 推荐理由) 列表
        """
        if not self.is_trained:
            raise ValueError("推荐器尚未训练")
            
        # 获取所有内容
        all_contents = set()
        
        if self.clustering:
            all_contents.update(self.clustering.content_clustering.content_cluster_map.keys())
        if self.user_cf:
            all_contents.update(self.user_cf.item_id_map.keys())
        if self.item_cf:
            all_contents.update(self.item_cf.item_id_map.keys())
        if self.matrix_factorization:
            all_contents.update(self.matrix_factorization.item_id_map.keys())
            
        # 排除历史
        if exclude_history and user_id in self.user_history:
            history_set = set(self.user_history[user_id])
            candidate_contents = [c for c in all_contents if c not in history_set]
        else:
            candidate_contents = list(all_contents)
            
        if not candidate_contents:
            return []
            
        # 计算各组件分数
        clustering_scores = self._get_clustering_scores(user_id, candidate_contents)
        user_cf_scores = self._get_cf_scores(user_id, candidate_contents, self.user_cf)
        item_cf_scores = self._get_cf_scores(user_id, candidate_contents, self.item_cf)
        mf_scores = self._get_cf_scores(user_id, candidate_contents, self.matrix_factorization)
        
        # 计算用户类型偏好
        user_type_preferences = self._compute_user_type_preferences(user_id, content_types)
        
        # 综合评分
        final_scores = []
        
        for content_id in candidate_contents:
            # 获取各组件分数
            cluster_score = clustering_scores.get(content_id, 0.0)
            user_cf_score = user_cf_scores.get(content_id, 0.5)
            item_cf_score = item_cf_scores.get(content_id, 0.5)
            mf_score = mf_scores.get(content_id, 0.5)
            
            # 类型权重
            type_score = self._get_content_type_score(content_id, content_types, user_type_preferences)
            
            # 加权综合
            total_weight = 0.0
            weighted_score = 0.0
            
            if self.clustering and content_id in clustering_scores:
                weighted_score += self.component_weights['clustering'] * cluster_score
                total_weight += self.component_weights['clustering']
                
            if self.user_cf:
                weighted_score += self.component_weights['user_cf'] * user_cf_score
                total_weight += self.component_weights['user_cf']
                
            if self.item_cf:
                weighted_score += self.component_weights['item_cf'] * item_cf_score
                total_weight += self.component_weights['item_cf']
                
            if self.matrix_factorization:
                weighted_score += self.component_weights['mf'] * mf_score
                total_weight += self.component_weights['mf']
                
            if total_weight > 0:
                final_score = weighted_score / total_weight
            else:
                final_score = 0.5
                
            # 应用类型权重
            final_score *= type_score
            
            # 探索机制
            if exploration:
                # 随机添加一些探索项
                exploration_noise = np.random.normal(0, self.exploration_rate * 0.1)
                final_score += exploration_noise
                
            # 生成推荐理由
            score_components = {
                '聚类': cluster_score,
                'UserCF': user_cf_score,
                'ItemCF': item_cf_score,
                '矩阵分解': mf_score
            }
            best_component = max(score_components.items(), key=lambda x: x[1])
            reason = f"基于{best_component[0]}推荐"
            
            final_scores.append((content_id, final_score, reason))
            
        # 排序
        final_scores.sort(key=lambda x: x[1], reverse=True)
        
        # 多样性增强（重排序）
        if self.diversity_weight > 0 and content_types:
            final_scores = self._enhance_diversity(final_scores, content_types, top_k)
            
        return final_scores[:top_k]
    
    def _enhance_diversity(self, recommendations: List[Tuple[Any, float, str]],
                           content_types: Dict[Any, str],
                           top_k: int) -> List[Tuple[Any, float, str]]:
        """
        增强推荐多样性
        
        Args:
            recommendations: 原始推荐列表
            content_types: 内容类型映射
            top_k: 目标数量
            
        Returns:
            多样性增强后的推荐列表
        """
        if len(recommendations) <= top_k:
            return recommendations
            
        # 贪心选择：每次选择当前最优且增加类型多样性的物品
        selected = []
        selected_types = set()
        
        remaining = recommendations.copy()
        
        # 首先选择分数最高的
        if remaining:
            selected.append(remaining[0])
            content_id = remaining[0][0]
            if content_id in content_types:
                selected_types.add(content_types[content_id])
            remaining = remaining[1:]
            
        # 贪心选择剩余的
        while len(selected) < top_k and remaining:
            # 计算每个候选的分数（原始分数 + 多样性奖励）
            scored_remaining = []
            for rec in remaining:
                content_id, score, reason = rec
                diversity_bonus = 0.0
                
                if content_id in content_types:
                    ctype = content_types[content_id]
                    if ctype not in selected_types:
                        # 新类型给予奖励
                        diversity_bonus = self.diversity_weight * 0.3
                        
                final_score = score + diversity_bonus
                scored_remaining.append((content_id, final_score, reason))
                
            # 选择分数最高的
            scored_remaining.sort(key=lambda x: x[1], reverse=True)
            
            best_rec = scored_remaining[0]
            selected.append(best_rec)
            
            # 更新已选类型
            content_id = best_rec[0]
            if content_id in content_types:
                selected_types.add(content_types[content_id])
                
            # 从候选中移除
            remaining = [r for r in remaining if r[0] != best_rec[0]]
            
        return selected
    
    def update_weights_feedback(self, user_id: Any, content_id: Any,
                                 feedback: float, learning_rate: float = 0.01) -> None:
        """
        根据用户反馈更新权重
        
        Args:
            user_id: 用户ID
            content_id: 内容ID
            feedback: 反馈分数（正反馈 > 0.5，负反馈 < 0.5）
            learning_rate: 学习率
        """
        # 简单实现：基于反馈调整类型权重
        pass
    
    def save_model(self, path: str) -> None:
        """
        保存模型
        """
        import pickle
        data = {
            'component_weights': self.component_weights,
            'content_type_weights': self.content_type_weights,
            'user_history': self.user_history,
            'is_trained': self.is_trained
        }
        with open(path, 'wb') as f:
            pickle.dump(data, f)
    
    def load_model(self, path: str) -> None:
        """
        加载模型
        """
        import pickle
        with open(path, 'rb') as f:
            data = pickle.load(f)
            
        self.component_weights = data.get('component_weights', self.component_weights)
        self.content_type_weights = data.get('content_type_weights', self.content_type_weights)
        self.user_history = data.get('user_history', {})
        self.is_trained = data.get('is_trained', False)
