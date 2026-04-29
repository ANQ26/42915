import numpy as np
from typing import Dict, List, Tuple, Any, Optional, Union
import yaml


# 内容类型定义
CONTENT_TYPES = {
    'cultural_creative': {
        'name': '文创内容',
        'features': ['style', 'theme', 'author', 'medium'],
        'default_weight': 0.25
    },
    'learning_resource': {
        'name': '学习资源',
        'features': ['subject', 'difficulty', 'duration', 'format'],
        'default_weight': 0.30
    },
    'short_video': {
        'name': '休闲短视频',
        'features': ['category', 'duration', 'creator', 'tags'],
        'default_weight': 0.25
    },
    'interest_expansion': {
        'name': '兴趣拓展服务',
        'features': ['category', 'price_range', 'location', 'provider'],
        'default_weight': 0.20
    }
}


class ContentEncoder:
    """
    通用内容编码器
    将各种类型的内容编码到统一特征空间
    """
    
    def __init__(self, embedding_dim: int = 128,
                 config_path: Optional[str] = None):
        """
        初始化内容编码器
        
        Args:
            embedding_dim: 嵌入维度
            config_path: 配置文件路径
        """
        self.embedding_dim = embedding_dim
        
        # 加载配置
        self.config = self._load_config(config_path)
        
        # 特征映射
        self.feature_embeddings: Dict[str, Dict[str, np.ndarray]] = {}
        
        # 类型特定编码器
        self.type_encoders: Dict[str, ContentTypeEncoder] = {}
        
        # 初始化各类型编码器
        for content_type in CONTENT_TYPES:
            self.type_encoders[content_type] = ContentTypeEncoder(
                content_type=content_type,
                embedding_dim=embedding_dim
            )
            
        # 统一投影层（将类型特定特征投影到统一空间）
        self.unified_projection: Optional[np.ndarray] = None
        self.unified_bias: Optional[np.ndarray] = None
        
    def _load_config(self, config_path: Optional[str]) -> Dict:
        """
        加载配置文件
        """
        default_config = {}
        
        if config_path:
            try:
                with open(config_path, 'r', encoding='utf-8') as f:
                    loaded_config = yaml.safe_load(f)
                    default_config.update(loaded_config)
            except (FileNotFoundError, yaml.YAMLError):
                pass
                
        return default_config
    
    def initialize_projection(self, input_dim: int) -> None:
        """
        初始化统一投影层
        
        Args:
            input_dim: 输入维度（各类型特征拼接后的维度）
        """
        # He 初始化
        self.unified_projection = np.random.randn(input_dim, self.embedding_dim) * np.sqrt(2.0 / input_dim)
        self.unified_bias = np.zeros((1, self.embedding_dim))
        
    def encode_text_feature(self, text: str, feature_name: str,
                             content_type: str) -> np.ndarray:
        """
        编码文本特征
        
        Args:
            text: 文本值
            feature_name: 特征名称
            content_type: 内容类型
            
        Returns:
            嵌入向量
        """
        key = f"{content_type}_{feature_name}"
        
        if key not in self.feature_embeddings:
            self.feature_embeddings[key] = {}
            
        if text not in self.feature_embeddings[key]:
            # 随机初始化（实际应用中使用预训练词向量）
            self.feature_embeddings[key][text] = np.random.randn(self.embedding_dim) * 0.1
            
        return self.feature_embeddings[key][text]
    
    def encode_numeric_feature(self, value: float, min_val: float,
                               max_val: float) -> np.ndarray:
        """
        编码数值特征
        
        Args:
            value: 数值
            min_val: 最小值
            max_val: 最大值
            
        Returns:
            嵌入向量（使用位置编码风格）
        """
        # 归一化
        normalized = (value - min_val) / (max_val - min_val + 1e-10)
        normalized = np.clip(normalized, 0.0, 1.0)
        
        # 位置编码
        embedding = np.zeros(self.embedding_dim)
        for i in range(self.embedding_dim):
            if i % 2 == 0:
                embedding[i] = np.sin(normalized * 10000 ** (i / self.embedding_dim))
            else:
                embedding[i] = np.cos(normalized * 10000 ** ((i - 1) / self.embedding_dim))
                
        return embedding
    
    def encode_content(self, content_data: Dict[str, Any],
                       content_type: str) -> Tuple[np.ndarray, np.ndarray]:
        """
        编码单个内容
        
        Args:
            content_data: 内容数据字典
            content_type: 内容类型
            
        Returns:
            (类型特定特征, 统一特征)
        """
        if content_type not in self.type_encoders:
            raise ValueError(f"未知的内容类型: {content_type}")
            
        # 使用类型特定编码器
        type_specific_features = self.type_encoders[content_type].encode(content_data)
        
        # 投影到统一空间
        if self.unified_projection is None:
            # 初始化投影层
            input_dim = type_specific_features.shape[0] if type_specific_features.ndim == 1 else type_specific_features.shape[1]
            self.initialize_projection(input_dim)
            
        if type_specific_features.ndim == 1:
            type_specific_features = type_specific_features.reshape(1, -1)
            
        unified_features = np.dot(type_specific_features, self.unified_projection) + self.unified_bias
        
        return type_specific_features.flatten(), unified_features.flatten()
    
    def encode_batch(self, contents: List[Dict[str, Any]],
                     content_types: List[str]) -> Tuple[np.ndarray, np.ndarray]:
        """
        批量编码内容
        
        Args:
            contents: 内容数据列表
            content_types: 对应内容类型列表
            
        Returns:
            (类型特定特征矩阵, 统一特征矩阵)
        """
        type_specific_list = []
        unified_list = []
        
        for content, ctype in zip(contents, content_types):
            type_feat, unified_feat = self.encode_content(content, ctype)
            type_specific_list.append(type_feat)
            unified_list.append(unified_feat)
            
        return np.array(type_specific_list), np.array(unified_list)
    
    def get_content_type_info(self, content_type: str) -> Dict[str, Any]:
        """
        获取内容类型信息
        
        Args:
            content_type: 内容类型
            
        Returns:
            类型信息字典
        """
        return CONTENT_TYPES.get(content_type, {})
    
    def list_content_types(self) -> Dict[str, Dict[str, Any]]:
        """
        列出所有内容类型
        
        Returns:
            内容类型字典
        """
        return CONTENT_TYPES.copy()


class ContentTypeEncoder:
    """
    类型特定内容编码器
    为每种内容类型提供专用编码
    """
    
    def __init__(self, content_type: str, embedding_dim: int = 128):
        """
        初始化类型编码器
        
        Args:
            content_type: 内容类型
            embedding_dim: 嵌入维度
        """
        self.content_type = content_type
        self.embedding_dim = embedding_dim
        
        # 获取类型配置
        self.type_config = CONTENT_TYPES.get(content_type, {
            'features': ['general'],
            'default_weight': 0.25
        })
        
        self.features = self.type_config.get('features', ['general'])
        
        # 特征嵌入
        self.feature_embeddings: Dict[str, Dict[str, np.ndarray]] = {}
        
        # 类型特定投影
        self.type_projection: Optional[np.ndarray] = None
        
    def _get_feature_embedding(self, feature_name: str, value: Any) -> np.ndarray:
        """
        获取单个特征的嵌入
        
        Args:
            feature_name: 特征名称
            value: 特征值
            
        Returns:
            嵌入向量
        """
        if feature_name not in self.feature_embeddings:
            self.feature_embeddings[feature_name] = {}
            
        value_key = str(value)
        
        if value_key not in self.feature_embeddings[feature_name]:
            # 随机初始化
            self.feature_embeddings[feature_name][value_key] = np.random.randn(self.embedding_dim) * 0.1
            
        return self.feature_embeddings[feature_name][value_key]
    
    def encode(self, content_data: Dict[str, Any]) -> np.ndarray:
        """
        编码内容数据
        
        Args:
            content_data: 内容数据字典
            
        Returns:
            类型特定特征向量
        """
        embeddings = []
        
        for feature_name in self.features:
            if feature_name in content_data:
                value = content_data[feature_name]
                emb = self._get_feature_embedding(feature_name, value)
                embeddings.append(emb)
            else:
                # 特征缺失，使用零向量
                embeddings.append(np.zeros(self.embedding_dim))
                
        # 拼接所有特征嵌入
        if embeddings:
            concatenated = np.concatenate(embeddings)
        else:
            concatenated = np.zeros(self.embedding_dim * len(self.features))
            
        return concatenated
    
    def encode_with_attention(self, content_data: Dict[str, Any],
                              attention_weights: Dict[str, float]) -> np.ndarray:
        """
        带注意力权重的编码
        
        Args:
            content_data: 内容数据字典
            attention_weights: 各特征的注意力权重
            
        Returns:
            加权后的特征向量
        """
        embeddings = []
        weights = []
        
        for feature_name in self.features:
            if feature_name in content_data:
                value = content_data[feature_name]
                emb = self._get_feature_embedding(feature_name, value)
                embeddings.append(emb)
                weights.append(attention_weights.get(feature_name, 1.0))
            else:
                embeddings.append(np.zeros(self.embedding_dim))
                weights.append(0.0)
                
        # 归一化权重
        weights_array = np.array(weights)
        if np.sum(weights_array) > 0:
            weights_array = weights_array / np.sum(weights_array)
            
        # 加权拼接
        weighted_embeddings = []
        for emb, w in zip(embeddings, weights_array):
            weighted_embeddings.append(emb * w)
            
        if weighted_embeddings:
            concatenated = np.concatenate(weighted_embeddings)
        else:
            concatenated = np.zeros(self.embedding_dim * len(self.features))
            
        return concatenated
    
    def get_feature_count(self) -> int:
        """
        获取特征数量
        
        Returns:
            特征数量
        """
        return len(self.features)
    
    def get_output_dim(self) -> int:
        """
        获取输出维度
        
        Returns:
            输出维度
        """
        return len(self.features) * self.embedding_dim
