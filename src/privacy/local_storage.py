import numpy as np
from typing import Dict, List, Tuple, Any, Optional
import sqlite3
import os
import json
import pickle
from datetime import datetime


class LocalDatabase:
    """
    本地数据库管理器
    使用 SQLite 进行本地数据存储
    """
    
    def __init__(self, db_path: str = "data/user_data.db"):
        """
        初始化本地数据库
        
        Args:
            db_path: 数据库文件路径
        """
        self.db_path = db_path
        self._connection: Optional[sqlite3.Connection] = None
        
        # 确保目录存在
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        
    def connect(self) -> sqlite3.Connection:
        """
        连接数据库
        
        Returns:
            数据库连接
        """
        if self._connection is None:
            self._connection = sqlite3.connect(self.db_path)
            self._initialize_tables()
            
        return self._connection
    
    def _initialize_tables(self) -> None:
        """
        初始化数据库表
        """
        conn = self.connect()
        cursor = conn.cursor()
        
        # 用户表
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS users (
                user_id TEXT PRIMARY KEY,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                last_active TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                profile_encrypted TEXT,
                metadata TEXT
            )
        ''')
        
        # 用户交互记录表
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS user_interactions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL,
                content_id TEXT NOT NULL,
                interaction_type TEXT NOT NULL,
                rating REAL DEFAULT 0.5,
                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                metadata TEXT,
                FOREIGN KEY (user_id) REFERENCES users(user_id)
            )
        ''')
        
        # 用户偏好表
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS user_preferences (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL,
                preference_vector BLOB,
                content_type TEXT,
                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                version INTEGER DEFAULT 1,
                FOREIGN KEY (user_id) REFERENCES users(user_id)
            )
        ''')
        
        # 内容表
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS contents (
                content_id TEXT PRIMARY KEY,
                content_type TEXT NOT NULL,
                title TEXT,
                description TEXT,
                features_encrypted TEXT,
                metadata TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        # 模型缓存表
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS model_cache (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                model_name TEXT NOT NULL,
                model_data BLOB,
                version TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                last_used TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                usage_count INTEGER DEFAULT 0,
                UNIQUE(model_name)
            )
        ''')
        
        # 创建索引
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_interactions_user ON user_interactions(user_id)')
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_interactions_content ON user_interactions(content_id)')
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_preferences_user ON user_preferences(user_id)')
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_contents_type ON contents(content_type)')
        
        conn.commit()
        
    def close(self) -> None:
        """
        关闭数据库连接
        """
        if self._connection is not None:
            self._connection.close()
            self._connection = None
            
    def add_user(self, user_id: str, profile: Optional[Dict] = None) -> bool:
        """
        添加用户
        
        Args:
            user_id: 用户ID
            profile: 用户资料
            
        Returns:
            是否成功
        """
        conn = self.connect()
        cursor = conn.cursor()
        
        try:
            profile_json = json.dumps(profile) if profile else None
            cursor.execute(
                'INSERT OR IGNORE INTO users (user_id, profile_encrypted) VALUES (?, ?)',
                (user_id, profile_json)
            )
            conn.commit()
            return True
        except sqlite3.Error:
            return False
        
    def update_user_activity(self, user_id: str) -> bool:
        """
        更新用户活跃时间
        
        Args:
            user_id: 用户ID
            
        Returns:
            是否成功
        """
        conn = self.connect()
        cursor = conn.cursor()
        
        try:
            cursor.execute(
                'UPDATE users SET last_active = CURRENT_TIMESTAMP WHERE user_id = ?',
                (user_id,)
            )
            conn.commit()
            return cursor.rowcount > 0
        except sqlite3.Error:
            return False
        
    def add_interaction(self, user_id: str, content_id: str,
                        interaction_type: str = 'view',
                        rating: float = 0.5,
                        metadata: Optional[Dict] = None) -> bool:
        """
        添加用户交互记录
        
        Args:
            user_id: 用户ID
            content_id: 内容ID
            interaction_type: 交互类型 ('view', 'like', 'share', 'purchase' 等)
            rating: 评分 (0-1)
            metadata: 额外元数据
            
        Returns:
            是否成功
        """
        conn = self.connect()
        cursor = conn.cursor()
        
        try:
            metadata_json = json.dumps(metadata) if metadata else None
            cursor.execute(
                '''INSERT INTO user_interactions 
                   (user_id, content_id, interaction_type, rating, metadata)
                   VALUES (?, ?, ?, ?, ?)''',
                (user_id, content_id, interaction_type, rating, metadata_json)
            )
            self.update_user_activity(user_id)
            conn.commit()
            return True
        except sqlite3.Error:
            return False
        
    def get_user_interactions(self, user_id: str,
                              limit: Optional[int] = None,
                              interaction_type: Optional[str] = None) -> List[Tuple]:
        """
        获取用户交互记录
        
        Args:
            user_id: 用户ID
            limit: 返回数量限制
            interaction_type: 交互类型过滤
            
        Returns:
            交互记录列表
        """
        conn = self.connect()
        cursor = conn.cursor()
        
        query = '''SELECT content_id, interaction_type, rating, timestamp, metadata
                   FROM user_interactions WHERE user_id = ?'''
        params = [user_id]
        
        if interaction_type:
            query += ' AND interaction_type = ?'
            params.append(interaction_type)
            
        query += ' ORDER BY timestamp DESC'
        
        if limit:
            query += f' LIMIT {limit}'
            
        cursor.execute(query, params)
        return cursor.fetchall()
    
    def save_user_preferences(self, user_id: str,
                               preference_vector: np.ndarray,
                               content_type: Optional[str] = None,
                               version: int = 1) -> bool:
        """
        保存用户偏好向量
        
        Args:
            user_id: 用户ID
            preference_vector: 偏好向量
            content_type: 内容类型
            version: 版本号
            
        Returns:
            是否成功
        """
        conn = self.connect()
        cursor = conn.cursor()
        
        try:
            # 序列化 numpy 数组
            vector_blob = pickle.dumps(preference_vector)
            
            cursor.execute(
                '''INSERT INTO user_preferences 
                   (user_id, preference_vector, content_type, version)
                   VALUES (?, ?, ?, ?)''',
                (user_id, vector_blob, content_type, version)
            )
            conn.commit()
            return True
        except sqlite3.Error:
            return False
        
    def get_latest_preferences(self, user_id: str) -> Optional[np.ndarray]:
        """
        获取用户最新的偏好向量
        
        Args:
            user_id: 用户ID
            
        Returns:
            偏好向量（不存在则返回 None）
        """
        conn = self.connect()
        cursor = conn.cursor()
        
        cursor.execute(
            '''SELECT preference_vector FROM user_preferences 
               WHERE user_id = ? ORDER BY timestamp DESC LIMIT 1''',
            (user_id,)
        )
        
        result = cursor.fetchone()
        
        if result:
            try:
                return pickle.loads(result[0])
            except (pickle.UnpicklingError, EOFError):
                return None
                
        return None
    
    def add_content(self, content_id: str, content_type: str,
                    title: Optional[str] = None,
                    description: Optional[str] = None,
                    features: Optional[Dict] = None,
                    metadata: Optional[Dict] = None) -> bool:
        """
        添加内容
        
        Args:
            content_id: 内容ID
            content_type: 内容类型
            title: 标题
            description: 描述
            features: 特征字典
            metadata: 元数据
            
        Returns:
            是否成功
        """
        conn = self.connect()
        cursor = conn.cursor()
        
        try:
            features_json = json.dumps(features) if features else None
            metadata_json = json.dumps(metadata) if metadata else None
            
            cursor.execute(
                '''INSERT OR REPLACE INTO contents 
                   (content_id, content_type, title, description, features_encrypted, metadata)
                   VALUES (?, ?, ?, ?, ?, ?)''',
                (content_id, content_type, title, description, features_json, metadata_json)
            )
            conn.commit()
            return True
        except sqlite3.Error:
            return False
        
    def get_content(self, content_id: str) -> Optional[Dict]:
        """
        获取内容信息
        
        Args:
            content_id: 内容ID
            
        Returns:
            内容信息字典
        """
        conn = self.connect()
        cursor = conn.cursor()
        
        cursor.execute(
            '''SELECT content_id, content_type, title, description, features_encrypted, metadata
               FROM contents WHERE content_id = ?''',
            (content_id,)
        )
        
        result = cursor.fetchone()
        
        if result:
            return {
                'content_id': result[0],
                'content_type': result[1],
                'title': result[2],
                'description': result[3],
                'features': json.loads(result[4]) if result[4] else None,
                'metadata': json.loads(result[5]) if result[5] else None
            }
            
        return None
    
    def get_contents_by_type(self, content_type: str, limit: int = 100) -> List[Dict]:
        """
        按类型获取内容
        
        Args:
            content_type: 内容类型
            limit: 返回数量限制
            
        Returns:
            内容列表
        """
        conn = self.connect()
        cursor = conn.cursor()
        
        cursor.execute(
            '''SELECT content_id, content_type, title, description, features_encrypted, metadata
               FROM contents WHERE content_type = ? LIMIT ?''',
            (content_type, limit)
        )
        
        results = []
        for row in cursor.fetchall():
            results.append({
                'content_id': row[0],
                'content_type': row[1],
                'title': row[2],
                'description': row[3],
                'features': json.loads(row[4]) if row[4] else None,
                'metadata': json.loads(row[5]) if row[5] else None
            })
            
        return results
    
    def cache_model(self, model_name: str, model_data: Any,
                    version: str = '1.0') -> bool:
        """
        缓存模型
        
        Args:
            model_name: 模型名称
            model_data: 模型数据
            version: 版本号
            
        Returns:
            是否成功
        """
        conn = self.connect()
        cursor = conn.cursor()
        
        try:
            model_blob = pickle.dumps(model_data)
            
            cursor.execute(
                '''INSERT OR REPLACE INTO model_cache 
                   (model_name, model_data, version, usage_count)
                   VALUES (?, ?, ?, COALESCE((SELECT usage_count FROM model_cache WHERE model_name = ?), 0))''',
                (model_name, model_blob, version, model_name)
            )
            conn.commit()
            return True
        except sqlite3.Error:
            return False
        
    def get_cached_model(self, model_name: str) -> Optional[Any]:
        """
        获取缓存的模型
        
        Args:
            model_name: 模型名称
            
        Returns:
            模型数据（不存在则返回 None）
        """
        conn = self.connect()
        cursor = conn.cursor()
        
        cursor.execute(
            '''SELECT model_data FROM model_cache WHERE model_name = ?''',
            (model_name,)
        )
        
        result = cursor.fetchone()
        
        if result:
            # 更新使用计数和时间
            cursor.execute(
                '''UPDATE model_cache 
                   SET usage_count = usage_count + 1, last_used = CURRENT_TIMESTAMP
                   WHERE model_name = ?''',
                (model_name,)
            )
            conn.commit()
            
            try:
                return pickle.loads(result[0])
            except (pickle.UnpicklingError, EOFError):
                return None
                
        return None


class UserDataManager:
    """
    用户数据管理器
    管理用户数据的隔离和访问控制
    """
    
    def __init__(self, db_path: str = "data/user_data.db"):
        """
        初始化用户数据管理器
        
        Args:
            db_path: 数据库路径
        """
        self.db = LocalDatabase(db_path)
        
        # 活跃用户缓存
        self._active_users: Dict[str, Dict] = {}
        
    def register_user(self, user_id: str, initial_profile: Optional[Dict] = None) -> bool:
        """
        注册新用户
        
        Args:
            user_id: 用户ID
            initial_profile: 初始资料
            
        Returns:
            是否成功
        """
        return self.db.add_user(user_id, initial_profile)
    
    def record_interaction(self, user_id: str, content_id: str,
                           interaction_type: str = 'view',
                           rating: float = 0.5,
                           metadata: Optional[Dict] = None) -> bool:
        """
        记录用户交互
        
        Args:
            user_id: 用户ID
            content_id: 内容ID
            interaction_type: 交互类型
            rating: 评分
            metadata: 元数据
            
        Returns:
            是否成功
        """
        return self.db.add_interaction(user_id, content_id, interaction_type, rating, metadata)
    
    def get_user_history(self, user_id: str, limit: int = 100) -> List[Dict]:
        """
        获取用户历史记录
        
        Args:
            user_id: 用户ID
            limit: 返回数量限制
            
        Returns:
            历史记录列表
        """
        interactions = self.db.get_user_interactions(user_id, limit)
        
        history = []
        for inter in interactions:
            history.append({
                'content_id': inter[0],
                'interaction_type': inter[1],
                'rating': inter[2],
                'timestamp': inter[3],
                'metadata': json.loads(inter[4]) if inter[4] else None
            })
            
        return history
    
    def save_user_model(self, user_id: str, model_data: Any) -> bool:
        """
        保存用户特定模型
        
        Args:
            user_id: 用户ID
            model_data: 模型数据
            
        Returns:
            是否成功
        """
        model_name = f"user_model_{user_id}"
        return self.db.cache_model(model_name, model_data)
    
    def get_user_model(self, user_id: str) -> Optional[Any]:
        """
        获取用户特定模型
        
        Args:
            user_id: 用户ID
            
        Returns:
            模型数据
        """
        model_name = f"user_model_{user_id}"
        return self.db.get_cached_model(model_name)
    
    def save_preferences(self, user_id: str, preferences: np.ndarray,
                         content_type: Optional[str] = None) -> bool:
        """
        保存用户偏好
        
        Args:
            user_id: 用户ID
            preferences: 偏好向量
            content_type: 内容类型
            
        Returns:
            是否成功
        """
        return self.db.save_user_preferences(user_id, preferences, content_type)
    
    def get_preferences(self, user_id: str) -> Optional[np.ndarray]:
        """
        获取用户偏好
        
        Args:
            user_id: 用户ID
            
        Returns:
            偏好向量
        """
        return self.db.get_latest_preferences(user_id)
    
    def has_sufficient_data(self, user_id: str, threshold: int = 5) -> bool:
        """
        检查用户是否有足够的数据
        
        Args:
            user_id: 用户ID
            threshold: 数据量阈值
            
        Returns:
            是否有足够数据
        """
        history = self.get_user_history(user_id, limit=threshold + 1)
        return len(history) >= threshold
    
    def get_cold_start_users(self, threshold: int = 5) -> List[str]:
        """
        获取冷启动用户列表
        
        Args:
            threshold: 数据量阈值
            
        Returns:
            用户ID列表
        """
        # 简化实现：实际需要查询数据库
        return []
    
    def close(self) -> None:
        """
        关闭数据库连接
        """
        self.db.close()
