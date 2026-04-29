import numpy as np
from typing import Dict, List, Tuple, Any, Optional
import hashlib
import base64
import json


class DataEncryptor:
    """
    数据加密器
    提供简单的加密和解密功能
    """
    
    def __init__(self, secret_key: Optional[str] = None):
        """
        初始化加密器
        
        Args:
            secret_key: 密钥（可选，不提供则生成临时密钥）
        """
        if secret_key is None:
            # 生成临时密钥
            import secrets
            self.secret_key = secrets.token_bytes(32)
        else:
            # 从字符串密钥
            self.secret_key = hashlib.sha256(secret_key.encode()).digest()
            
        # 密钥哈希（用于快速验证
        self.key_hash = hashlib.sha256(self.secret_key).hexdigest()
        
    def _simple_encrypt_bytes(self, data: bytes) -> bytes:
        """
        简单的字节加密（使用 XOR）
        
        Args:
            data: 原始数据
            
        Returns:
            加密后的数据
        """
        # 使用密钥派生
        key_bytes = self.secret_key
        result = bytearray()
        
        for i, byte in enumerate(data):
            key_byte = key_bytes[i % len(key_bytes)]
            result.append(byte ^ key_byte)
            
        return bytes(result)
    
    def _simple_decrypt_bytes(self, encrypted_data: bytes) -> bytes:
        """
        简单的字节解密（XOR 是对称的
        
        Args:
            encrypted_data: 加密数据
            
        Returns:
            解密后的数据
        """
        return self._simple_encrypt_bytes(encrypted_data)
    
    def encrypt_string(self, plaintext: str) -> str:
        """
        加密字符串
        
        Args:
            plaintext: 明文字符串
            
        Returns:
            Base64 编码的加密字符串
        """
        # 转换为字节
        data_bytes = plaintext.encode('utf-8')
        
        # 加密
        encrypted = self._simple_encrypt_bytes(data_bytes)
        
        # Base64 编码
        return base64.b64encode(encrypted).decode('utf-8')
    
    def decrypt_string(self, ciphertext: str) -> str:
        """
        解密字符串
        
        Args:
            ciphertext: Base64 编码的加密字符串
            
        Returns:
            明文字符串
        """
        # Base64 解码
        encrypted = base64.b64decode(ciphertext.encode('utf-8'))
        
        # 解密
        decrypted = self._simple_decrypt_bytes(encrypted)
        
        # 转换为字符串
        return decrypted.decode('utf-8')
    
    def encrypt_number(self, number: float) -> Tuple[float, bytes]:
        """
        加密数值（保留数值型加密）
        
        Args:
            number: 原始数值
            
        Returns:
            (加密后的数值, 盐值)
        """
        import struct
        
        # 生成盐值
        import secrets
        salt = secrets.token_bytes(4)
        
        # 将数值转换为字节
        num_bytes = struct.pack('d', number)
        
        # 加密
        encrypted_bytes = self._simple_encrypt_bytes(num_bytes + salt)
        
        # 转换回数值（保留数值属性
        # 这里简化：返回加密后的数值
        encrypted_num = struct.unpack('d', encrypted_bytes[:8])[0]
        
        return encrypted_num, salt
    
    def encrypt_array(self, array: np.ndarray) -> Tuple[np.ndarray, bytes]:
        """
        加密 numpy 数组
        
        Args:
            array: 原始数组
            
        Returns:
            (加密后的数组, 盐值)
        """
        import secrets
        
        # 生成盐值
        salt = secrets.token_bytes(16)
        
        # 获取数组的字节表示
        array_bytes = array.tobytes()
        
        # 加密
        encrypted_bytes = self._simple_encrypt_bytes(array_bytes + salt)
        
        # 转换回数组
        encrypted_array = np.frombuffer(encrypted_bytes[:len(array_bytes)], dtype=array.dtype)
        encrypted_array = encrypted_array.reshape(array.shape)
        
        return encrypted_array, salt
    
    def hash_data(self, data: str) -> str:
        """
        计算数据哈希（不可逆
        
        Args:
            data: 原始数据
            
        Returns:
            SHA-256 哈希值
        """
        return hashlib.sha256(data.encode('utf-8')).hexdigest()
    
    def hash_with_salt(self, data: str, salt: Optional[str] = None) -> Tuple[str, str]:
        """
        带盐值的哈希
        
        Args:
            data: 原始数据
            salt: 盐值（可选，不提供则生成
            
        Returns:
            (哈希值, 盐值)
        """
        import secrets
        
        if salt is None:
            salt = secrets.token_hex(16)
            
        combined = data + salt
        hash_value = hashlib.sha256(combined.encode('utf-8')).hexdigest()
        
        return hash_value, salt
    
    def verify_hash(self, data: str, hash_value: str, salt: str) -> bool:
        """
        验证哈希
        
        Args:
            data: 原始数据
            hash_value: 哈希值
            salt: 盐值
            
        Returns:
            是否匹配
        """
        computed_hash, _ = self.hash_with_salt(data, salt)
        return computed_hash == hash_value
    
    def get_key_hash(self) -> str:
        """
        获取密钥哈希（用于验证密钥一致性
        
        Returns:
            密钥哈希值
        """
        return self.key_hash


class SecureStorage:
    """
    安全存储
    结合加密和安全存储
    """
    
    def __init__(self, encryptor: Optional[DataEncryptor] = None):
        """
        初始化安全存储
        
        Args:
            encryptor: 加密器（可选
        """
        self.encryptor = encryptor or DataEncryptor()
        
        # 内存存储
        self._storage: Dict[str, Tuple[bytes, str]] = {}
        
    def store_encrypted(self, key: str, value: Any, encrypt: bool = True) -> None:
        """
        存储加密数据
        
        Args:
            key: 存储键
            value: 存储值
            encrypt: 是否加密
        """
        import pickle
        
        # 序列化
        value_bytes = pickle.dumps(value)
        
        if encrypt:
            # 加密
            encrypted = self.encryptor._simple_encrypt_bytes(value_bytes)
            self._storage[key] = (encrypted, 'encrypted')
        else:
            self._storage[key] = (value_bytes, 'plain')
            
    def retrieve_encrypted(self, key: str, decrypt: bool = True) -> Optional[Any]:
        """
        检索加密数据
        
        Args:
            key: 存储键
            decrypt: 是否解密
            
        Returns:
            存储值（不存在则返回 None
        """
        import pickle
        
        if key not in self._storage:
            return None
            
        data_bytes, storage_type = self._storage[key]
        
        if decrypt and storage_type == 'encrypted':
            # 解密
            decrypted = self.encryptor._simple_decrypt_bytes(data_bytes)
            return pickle.loads(decrypted)
        else:
            return pickle.loads(data_bytes)
        
    def delete(self, key: str) -> bool:
        """
        删除存储
        
        Args:
            key: 存储键
            
        Returns:
            是否成功删除
        """
        if key in self._storage:
            del self._storage[key]
            return True
        return False
    
    def exists(self, key: str) -> bool:
        """
        检查键是否存在
        
        Args:
            key: 存储键
            
        Returns:
            是否存在
        """
        return key in self._storage
    
    def list_keys(self) -> List[str]:
        """
        列出所有键
        
        Returns:
            键列表
        """
        return list(self._storage.keys())
    
    def clear(self) -> int:
        """
        清空存储
        
        Returns:
            清除的条目数量
        """
        count = len(self._storage)
        self._storage.clear()
        return count
    
    def save_to_file(self, filepath: str, password: Optional[str] = None) -> None:
        """
        保存到文件
        
        Args:
            filepath: 文件路径
            password: 密码（可选，用于额外加密
        """
        import pickle
        
        # 如果提供密码，使用密码创建额外加密
        if password:
            file_encryptor = DataEncryptor(password)
            # 序列化整个存储
            storage_bytes = pickle.dumps(self._storage)
            encrypted = file_encryptor._simple_encrypt_bytes(storage_bytes)
            
            with open(filepath, 'wb') as f:
                f.write(encrypted)
        else:
            with open(filepath, 'wb') as f:
                pickle.dump(self._storage, f)
                
    def load_from_file(self, filepath: str, password: Optional[str] = None) -> bool:
        """
        从文件加载
        
        Args:
            filepath: 文件路径
            password: 密码（可选
            
        Returns:
            是否成功加载
        """
        import pickle
        
        try:
            if password:
                file_encryptor = DataEncryptor(password)
                
                with open(filepath, 'rb') as f:
                    encrypted = f.read()
                    
                decrypted = file_encryptor._simple_decrypt_bytes(encrypted)
                self._storage = pickle.loads(decrypted)
            else:
                with open(filepath, 'rb') as f:
                    self._storage = pickle.load(f)
                    
            return True
        except (FileNotFoundError, pickle.UnpicklingError, Exception):
            return False
