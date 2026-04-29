"""
数据生成器
生成真实结构化的用户、内容和交互数据
"""

import numpy as np
from typing import Dict, List, Tuple, Any, Optional
from dataclasses import dataclass, field
from datetime import datetime, timedelta
import json

CONTENT_TYPES_CONFIG = {
    'cultural_creative': {
        'name': '文创内容',
        'weight': 0.25,
        'themes': ['中国风', '现代艺术', '传统工艺', '数字艺术', '插画设计', '手工艺品'],
        'styles': ['古典', '现代', '简约', '华丽', '抽象', '写实'],
        'tags': ['文创', '设计', '艺术', '手工', '创意', '定制', '礼品']
    },
    'learning_resource': {
        'name': '学习资源',
        'weight': 0.30,
        'subjects': ['编程', '数据科学', '人工智能', '设计', '商业', '语言', '数学', '物理'],
        'difficulties': ['入门', '初级', '中级', '高级', '专家'],
        'formats': ['视频', '文章', '电子书', '课程', '教程', '项目实战']
    },
    'short_video': {
        'name': '休闲短视频',
        'weight': 0.25,
        'categories': ['娱乐', '生活', '科技', '美食', '旅行', '音乐', '游戏', '运动'],
        'durations': ['超短(<15s)', '短(15-60s)', '中(1-5min)', '长(5min+)'],
        'tags': ['搞笑', '教程', 'Vlog', '测评', '开箱', '挑战', '日常']
    },
    'interest_expansion': {
        'name': '兴趣拓展服务',
        'weight': 0.20,
        'categories': ['兴趣社群', '线下活动', '订阅服务', '会员俱乐部', '课程套餐', '工具订阅'],
        'price_ranges': ['免费', '低价(<50)', '中价(50-200)', '高价(200-500)', '奢侈(500+)'],
        'providers': ['平台自营', '第三方', 'KOL推荐', '品牌合作']
    }
}

USER_PERSONA_TYPES = [
    {
        'type': 'tech_enthusiast',
        'name': '科技爱好者',
        'interest_weights': {'learning_resource': 0.5, 'short_video': 0.3, 'interest_expansion': 0.15, 'cultural_creative': 0.05},
        'keywords': ['编程', 'AI', '数据科学', '科技', '开源', 'Python', '机器学习']
    },
    {
        'type': 'creative_professional',
        'name': '创意从业者',
        'interest_weights': {'cultural_creative': 0.45, 'learning_resource': 0.25, 'short_video': 0.2, 'interest_expansion': 0.1},
        'keywords': ['设计', '艺术', '插画', '创意', '品牌', 'UI', '视觉']
    },
    {
        'type': 'life_lover',
        'name': '生活爱好者',
        'interest_weights': {'short_video': 0.4, 'cultural_creative': 0.25, 'interest_expansion': 0.2, 'learning_resource': 0.15},
        'keywords': ['生活', '美食', '旅行', '家居', '手工', '园艺', '烹饪']
    },
    {
        'type': 'continuous_learner',
        'name': '终身学习者',
        'interest_weights': {'learning_resource': 0.6, 'interest_expansion': 0.2, 'short_video': 0.15, 'cultural_creative': 0.05},
        'keywords': ['学习', '课程', '技能', '成长', '职业', '认证', '进阶']
    },
    {
        'type': 'balanced_explorer',
        'name': '平衡探索者',
        'interest_weights': {'cultural_creative': 0.25, 'learning_resource': 0.25, 'short_video': 0.25, 'interest_expansion': 0.25},
        'keywords': ['探索', '新鲜事物', '多样性', '兴趣广泛', '综合']
    }
]


@dataclass
class UserProfile:
    """用户资料"""
    user_id: str
    persona_type: str
    persona_name: str
    age: int
    gender: str
    location: str
    registration_date: datetime
    last_active: datetime
    interest_weights: Dict[str, float]
    preference_vector: np.ndarray
    metadata: Dict[str, Any] = field(default_factory=dict)
    

@dataclass
class ContentItem:
    """内容项"""
    content_id: str
    content_type: str
    type_name: str
    title: str
    description: str
    feature_vector: np.ndarray
    metadata: Dict[str, Any] = field(default_factory=dict)
    created_date: datetime = field(default_factory=datetime.now)
    popularity: float = 0.5
    

@dataclass
class UserInteraction:
    """用户交互记录"""
    interaction_id: str
    user_id: str
    content_id: str
    interaction_type: str  # 'view', 'like', 'share', 'comment', 'purchase', 'rating'
    rating: Optional[float]  # 0.0 - 1.0
    timestamp: datetime
    duration_seconds: Optional[int] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


class StructuredDataGenerator:
    """
    结构化数据生成器
    生成具有真实语义和关联关系的数据
    """
    
    def __init__(self, 
                 embedding_dim: int = 128,
                 n_user_personas: int = 5,
                 random_seed: int = 42):
        """
        初始化数据生成器
        
        Args:
            embedding_dim: 特征向量维度
            n_user_personas: 用户画像类型数量
            random_seed: 随机种子
        """
        self.embedding_dim = embedding_dim
        self.random_seed = random_seed
        np.random.seed(random_seed)
        
        self.content_types = list(CONTENT_TYPES_CONFIG.keys())
        self.user_personas = USER_PERSONA_TYPES
        
        self._init_embedding_bases()
        
    def _init_embedding_bases(self) -> None:
        """初始化嵌入基础向量"""
        self._content_type_bases = {}
        for ctype in self.content_types:
            config = CONTENT_TYPES_CONFIG[ctype]
            base_vectors = {}
            
            for key in ['themes', 'subjects', 'categories']:
                if key in config:
                    items = config[key]
                    for item in items:
                        vec = np.random.randn(self.embedding_dim) * 0.1
                        vec = vec / (np.linalg.norm(vec) + 1e-10)
                        base_vectors[f"{key}_{item}"] = vec
                        
            self._content_type_bases[ctype] = base_vectors
            
        self._persona_bases = {}
        for persona in self.user_personas:
            vec = np.random.randn(self.embedding_dim) * 0.1
            vec = vec / (np.linalg.norm(vec) + 1e-10)
            self._persona_bases[persona['type']] = vec
    
    def generate_users(self, n_users: int = 1000) -> List[UserProfile]:
        """
        生成用户数据
        
        Args:
            n_users: 用户数量
            
        Returns:
            用户资料列表
        """
        print(f"生成 {n_users} 个用户...")
        
        users = []
        locations = ['北京', '上海', '广州', '深圳', '杭州', '成都', '武汉', '南京', '西安', '其他']
        genders = ['男', '女', '其他']
        
        for i in range(n_users):
            persona_idx = np.random.choice(len(self.user_personas))
            persona = self.user_personas[persona_idx]
            
            base_registration = datetime(2023, 1, 1)
            registration_date = base_registration + timedelta(days=np.random.randint(0, 365))
            
            last_active_delta = np.random.randint(0, 30)
            last_active = datetime.now() - timedelta(days=last_active_delta)
            
            persona_base = self._persona_bases[persona['type']]
            preference_vector = persona_base + np.random.randn(self.embedding_dim) * 0.3
            preference_vector = preference_vector / (np.linalg.norm(preference_vector) + 1e-10)
            
            user = UserProfile(
                user_id=f"user_{i:06d}",
                persona_type=persona['type'],
                persona_name=persona['name'],
                age=int(np.random.normal(28, 8)),
                gender=np.random.choice(genders, p=[0.45, 0.45, 0.1]),
                location=np.random.choice(locations),
                registration_date=registration_date,
                last_active=last_active,
                interest_weights=persona['interest_weights'].copy(),
                preference_vector=preference_vector,
                metadata={
                    'persona_keywords': persona['keywords'],
                    'activity_level': np.random.choice(['high', 'medium', 'low'], p=[0.3, 0.5, 0.2])
                }
            )
            
            users.append(user)
            
        print(f"✓ 完成生成 {len(users)} 个用户")
        return users
    
    def generate_contents(self, n_contents: int = 5000) -> List[ContentItem]:
        """
        生成内容数据
        
        Args:
            n_contents: 内容数量
            
        Returns:
            内容项列表
        """
        print(f"生成 {n_contents} 个内容项...")
        
        contents = []
        type_weights = [CONTENT_TYPES_CONFIG[ctype]['weight'] for ctype in self.content_types]
        
        title_templates = {
            'cultural_creative': [
                '【{theme}】{style}风格作品欣赏',
                '探索{style}艺术的魅力',
                '如何用{theme}元素打造独特设计',
                '{style}美学在现代设计中的应用',
                '传统{theme}与现代设计的融合'
            ],
            'learning_resource': [
                '{subject}入门：从零开始学习',
                '{difficulty}{subject}实战教程',
                '掌握{subject}必须了解的核心概念',
                '{format}：{subject}进阶指南',
                '{subject}项目实战详解'
            ],
            'short_video': [
                '{category}日常：{tags}的一天',
                '超治愈{category}视频，看完心情都好了',
                '{duration}{category}精华内容',
                '这{tags}也太有趣了吧',
                '一分钟了解{category}新趋势'
            ],
            'interest_expansion': [
                '{category}新体验：{price_ranges}选择推荐',
                '加入{category}，开启新的生活方式',
                '{providers}精选：{category}推荐',
                '{category}会员服务值得订阅吗？',
                '探索{category}的无限可能'
            ]
        }
        
        for i in range(n_contents):
            content_type = np.random.choice(self.content_types, p=type_weights)
            config = CONTENT_TYPES_CONFIG[content_type]
            
            feature_vector = self._generate_content_features(content_type, config)
            
            template_vars = self._get_template_vars(content_type, config)
            title_template = np.random.choice(title_templates[content_type])
            title = title_template.format(**template_vars)
            
            created_date = datetime.now() - timedelta(days=np.random.randint(0, 180))
            
            content = ContentItem(
                content_id=f"content_{i:07d}",
                content_type=content_type,
                type_name=config['name'],
                title=title,
                description=f"这是一条关于{config['name']}的内容，包含多个相关标签和主题。",
                feature_vector=feature_vector,
                created_date=created_date,
                popularity=np.random.beta(2, 5),
                metadata={
                    'template_vars': template_vars,
                    'freshness': np.random.choice(['new', 'recent', 'archive'], p=[0.1, 0.3, 0.6])
                }
            )
            
            contents.append(content)
            
        print(f"✓ 完成生成 {len(contents)} 个内容项")
        return contents
    
    def _generate_content_features(self, content_type: str, config: Dict) -> np.ndarray:
        """生成内容特征向量"""
        base_vectors = self._content_type_bases.get(content_type, {})
        
        features = np.zeros(self.embedding_dim)
        
        if base_vectors:
            selected_keys = np.random.choice(list(base_vectors.keys()), 
                                              size=min(3, len(base_vectors)), 
                                              replace=False)
            for key in selected_keys:
                weight = np.random.uniform(0.2, 0.5)
                features += weight * base_vectors[key]
                
        noise = np.random.randn(self.embedding_dim) * 0.2
        features += noise
        
        norm = np.linalg.norm(features)
        if norm > 0:
            features = features / norm
            
        return features
    
    def _get_template_vars(self, content_type: str, config: Dict) -> Dict:
        """获取模板变量"""
        vars = {}
        
        if content_type == 'cultural_creative':
            vars['theme'] = np.random.choice(config.get('themes', ['创意']))
            vars['style'] = np.random.choice(config.get('styles', ['现代']))
            
        elif content_type == 'learning_resource':
            vars['subject'] = np.random.choice(config.get('subjects', ['编程']))
            vars['difficulty'] = np.random.choice(config.get('difficulties', ['入门']))
            vars['format'] = np.random.choice(config.get('formats', ['视频']))
            
        elif content_type == 'short_video':
            vars['category'] = np.random.choice(config.get('categories', ['生活']))
            vars['duration'] = np.random.choice(config.get('durations', ['短']))
            vars['tags'] = np.random.choice(config.get('tags', ['搞笑']))
            
        elif content_type == 'interest_expansion':
            vars['category'] = np.random.choice(config.get('categories', ['兴趣社群']))
            vars['price_ranges'] = np.random.choice(config.get('price_ranges', ['低价']))
            vars['providers'] = np.random.choice(config.get('providers', ['平台自营']))
            
        return vars
    
    def generate_interactions(self,
                               users: List[UserProfile],
                               contents: List[ContentItem],
                               avg_interactions_per_user: int = 15,
                               cold_start_ratio: float = 0.2) -> List[UserInteraction]:
        """
        生成用户交互数据
        
        Args:
            users: 用户列表
            contents: 内容列表
            avg_interactions_per_user: 平均每个用户的交互数
            cold_start_ratio: 冷启动用户比例（交互很少的用户）
            
        Returns:
            交互记录列表
        """
        print(f"生成用户交互数据...")
        
        contents_by_type: Dict[str, List[ContentItem]] = {}
        for content in contents:
            if content.content_type not in contents_by_type:
                contents_by_type[content.content_type] = []
            contents_by_type[content.content_type].append(content)
            
        interactions = []
        interaction_id = 0
        
        interaction_types = ['view', 'like', 'share', 'rating']
        interaction_type_weights = [0.5, 0.25, 0.15, 0.10]
        
        for user in users:
            is_cold_start = np.random.random() < cold_start_ratio
            
            if is_cold_start:
                n_interactions = np.random.randint(1, 5)
            else:
                n_interactions = int(np.random.poisson(avg_interactions_per_user))
                n_interactions = max(3, n_interactions)
            
            interest_weights = user.interest_weights
            content_types = list(interest_weights.keys())
            weights = [interest_weights[ctype] for ctype in content_types]
            
            total_weight = sum(weights)
            if total_weight > 0:
                weights = [w / total_weight for w in weights]
            
            for _ in range(n_interactions):
                content_type = np.random.choice(content_types, p=weights)
                
                type_contents = contents_by_type.get(content_type, [])
                if not type_contents:
                    continue
                    
                content = np.random.choice(type_contents)
                
                interaction_type = np.random.choice(interaction_types, p=interaction_type_weights)
                
                if interaction_type == 'rating':
                    base_rating = self._calculate_rating_from_preference(user, content)
                    rating = np.clip(base_rating + np.random.normal(0, 0.1), 0.0, 1.0)
                else:
                    rating = None
                
                days_ago = np.random.randint(0, 90)
                timestamp = datetime.now() - timedelta(days=days_ago)
                
                interaction = UserInteraction(
                    interaction_id=f"interaction_{interaction_id:09d}",
                    user_id=user.user_id,
                    content_id=content.content_id,
                    interaction_type=interaction_type,
                    rating=rating,
                    timestamp=timestamp,
                    duration_seconds=np.random.randint(10, 300) if interaction_type == 'view' else None,
                    metadata={
                        'content_type': content_type,
                        'user_persona': user.persona_type
                    }
                )
                
                interactions.append(interaction)
                interaction_id += 1
                
        print(f"✓ 完成生成 {len(interactions)} 条交互记录")
        return interactions
    
    def _calculate_rating_from_preference(self, user: UserProfile, content: ContentItem) -> float:
        """根据用户偏好和内容特征计算评分"""
        user_vec = user.preference_vector
        content_vec = content.feature_vector
        
        similarity = np.dot(user_vec, content_vec) / (
            np.linalg.norm(user_vec) * np.linalg.norm(content_vec) + 1e-10
        )
        
        rating = 0.5 + similarity * 0.4
        return np.clip(rating, 0.1, 0.9)
    
    def generate_meta_learning_tasks(self,
                                      users: List[UserProfile],
                                      contents: List[ContentItem],
                                      n_tasks: int = 100,
                                      support_size: int = 5,
                                      query_size: int = 10) -> List[Dict[str, Any]]:
        """
        生成元学习任务
        
        Args:
            users: 用户列表
            contents: 内容列表
            n_tasks: 任务数量
            support_size: 支持集大小
            query_size: 查询集大小
            
        Returns:
            任务列表
        """
        print(f"生成 {n_tasks} 个元学习任务...")
        
        content_dict = {c.content_id: c for c in contents}
        
        tasks = []
        
        for task_idx in range(n_tasks):
            selected_users = np.random.choice(users, size=min(3, len(users)), replace=False)
            
            n_samples = support_size + query_size
            selected_contents = np.random.choice(contents, size=n_samples, replace=False)
            
            support_x = []
            support_y = []
            query_x = []
            query_y = []
            
            for i, content in enumerate(selected_contents):
                user = selected_users[i % len(selected_users)]
                
                rating = self._calculate_rating_from_preference(user, content)
                rating = np.clip(rating + np.random.normal(0, 0.1), 0.0, 1.0)
                
                if i < support_size:
                    support_x.append(content.feature_vector)
                    support_y.append(rating)
                else:
                    query_x.append(content.feature_vector)
                    query_y.append(rating)
                    
            task = {
                'task_id': f"task_{task_idx:05d}",
                'support_x': np.array(support_x, dtype=np.float32),
                'support_y': np.array(support_y, dtype=np.float32),
                'query_x': np.array(query_x, dtype=np.float32),
                'query_y': np.array(query_y, dtype=np.float32),
                'user_ids': [u.user_id for u in selected_users]
            }
            
            tasks.append(task)
            
        print(f"✓ 完成生成 {len(tasks)} 个元学习任务")
        return tasks
    
    def save_dataset(self, 
                     users: List[UserProfile],
                     contents: List[ContentItem],
                     interactions: List[UserInteraction],
                     output_dir: str,
                     tasks: Optional[List[Dict]] = None) -> None:
        """
        保存数据集到文件
        
        Args:
            users: 用户列表
            contents: 内容列表
            interactions: 交互列表
            output_dir: 输出目录
            tasks: 元学习任务（可选）
        """
        import os
        import pickle
        
        os.makedirs(output_dir, exist_ok=True)
        
        print(f"保存数据集到 {output_dir}...")
        
        users_dict = [self._user_to_dict(u) for u in users]
        with open(os.path.join(output_dir, 'users.json'), 'w', encoding='utf-8') as f:
            json.dump(users_dict, f, ensure_ascii=False, indent=2, default=str)
            
        contents_dict = [self._content_to_dict(c) for c in contents]
        with open(os.path.join(output_dir, 'contents.json'), 'w', encoding='utf-8') as f:
            json.dump(contents_dict, f, ensure_ascii=False, indent=2, default=str)
            
        interactions_dict = [self._interaction_to_dict(i) for i in interactions]
        with open(os.path.join(output_dir, 'interactions.json'), 'w', encoding='utf-8') as f:
            json.dump(interactions_dict, f, ensure_ascii=False, indent=2, default=str)
            
        user_features = {u.user_id: u.preference_vector for u in users}
        content_features = {c.content_id: c.feature_vector for c in contents}
        content_types_dict = {c.content_id: c.content_type for c in contents}
        
        with open(os.path.join(output_dir, 'features.pkl'), 'wb') as f:
            pickle.dump({
                'user_features': user_features,
                'content_features': content_features,
                'content_types': content_types_dict
            }, f)
            
        if tasks:
            with open(os.path.join(output_dir, 'meta_tasks.pkl'), 'wb') as f:
                pickle.dump(tasks, f)
                
        print(f"✓ 数据集保存完成")
        
    def _user_to_dict(self, user: UserProfile) -> Dict:
        """用户对象转字典"""
        return {
            'user_id': user.user_id,
            'persona_type': user.persona_type,
            'persona_name': user.persona_name,
            'age': user.age,
            'gender': user.gender,
            'location': user.location,
            'registration_date': user.registration_date.isoformat(),
            'last_active': user.last_active.isoformat(),
            'interest_weights': user.interest_weights,
            'preference_vector': user.preference_vector.tolist(),
            'metadata': user.metadata
        }
        
    def _content_to_dict(self, content: ContentItem) -> Dict:
        """内容对象转字典"""
        return {
            'content_id': content.content_id,
            'content_type': content.content_type,
            'type_name': content.type_name,
            'title': content.title,
            'description': content.description,
            'feature_vector': content.feature_vector.tolist(),
            'created_date': content.created_date.isoformat(),
            'popularity': float(content.popularity),
            'metadata': content.metadata
        }
        
    def _interaction_to_dict(self, interaction: UserInteraction) -> Dict:
        """交互对象转字典"""
        return {
            'interaction_id': interaction.interaction_id,
            'user_id': interaction.user_id,
            'content_id': interaction.content_id,
            'interaction_type': interaction.interaction_type,
            'rating': float(interaction.rating) if interaction.rating is not None else None,
            'timestamp': interaction.timestamp.isoformat(),
            'duration_seconds': interaction.duration_seconds,
            'metadata': interaction.metadata
        }


def generate_complete_dataset(n_users: int = 1000,
                                n_contents: int = 5000,
                                n_meta_tasks: int = 100,
                                output_dir: Optional[str] = None,
                                random_seed: int = 42) -> Tuple[List[UserProfile], List[ContentItem], List[UserInteraction], Optional[List[Dict]]]:
    """
    生成完整的数据集
    
    Args:
        n_users: 用户数量
        n_contents: 内容数量
        n_meta_tasks: 元学习任务数量
        output_dir: 输出目录（可选）
        random_seed: 随机种子
        
    Returns:
        (用户列表, 内容列表, 交互列表, 元学习任务列表)
    """
    generator = StructuredDataGenerator(random_seed=random_seed)
    
    users = generator.generate_users(n_users)
    contents = generator.generate_contents(n_contents)
    interactions = generator.generate_interactions(users, contents)
    
    tasks = None
    if n_meta_tasks > 0:
        tasks = generator.generate_meta_learning_tasks(users, contents, n_tasks=n_meta_tasks)
        
    if output_dir:
        generator.save_dataset(users, contents, interactions, output_dir, tasks)
        
    return users, contents, interactions, tasks


if __name__ == "__main__":
    users, contents, interactions, tasks = generate_complete_dataset(
        n_users=500,
        n_contents=2000,
        n_meta_tasks=50,
        output_dir='data/generated'
    )
    
    print("\n数据集统计:")
    print(f"  用户数: {len(users)}")
    print(f"  内容数: {len(contents)}")
    print(f"  交互数: {len(interactions)}")
    print(f"  元任务数: {len(tasks) if tasks else 0}")
