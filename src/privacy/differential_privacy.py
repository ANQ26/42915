import numpy as np
from typing import Dict, List, Tuple, Any, Optional, Union
from abc import ABC, abstractmethod


class PrivacyBudget:
    """
    隐私预算管理器
    跟踪和管理差分隐私预算消耗
    """
    
    def __init__(self, epsilon: float = 1.0, delta: float = 1e-5):
        """
        初始化隐私预算
        
        Args:
            epsilon: 隐私预算（ε）
            delta: 隐私参数（δ）
        """
        self.initial_epsilon = epsilon
        self.initial_delta = delta
        
        self.remaining_epsilon = epsilon
        self.remaining_delta = delta
        
        # 消耗历史
        self.consumption_history: List[Dict[str, float]] = []
        
    def consume(self, epsilon: float, delta: float = 0.0) -> bool:
        """
        消耗隐私预算
        
        Args:
            epsilon: 消耗的 ε
            delta: 消耗的 δ
            
        Returns:
            是否成功消耗（预算是否足够）
        """
        if self.remaining_epsilon >= epsilon and self.remaining_delta >= delta:
            self.remaining_epsilon -= epsilon
            self.remaining_delta -= delta
            
            self.consumption_history.append({
                'epsilon': epsilon,
                'delta': delta,
                'remaining_epsilon': self.remaining_epsilon,
                'remaining_delta': self.remaining_delta
            })
            
            return True
        else:
            return False
        
    def can_consume(self, epsilon: float, delta: float = 0.0) -> bool:
        """
        检查是否可以消耗指定预算
        
        Args:
            epsilon: 要消耗的 ε
            delta: 要消耗的 δ
            
        Returns:
            是否可以消耗
        """
        return self.remaining_epsilon >= epsilon and self.remaining_delta >= delta
    
    def get_remaining_budget(self) -> Tuple[float, float]:
        """
        获取剩余预算
        
        Returns:
            (剩余 ε, 剩余 δ)
        """
        return self.remaining_epsilon, self.remaining_delta
    
    def get_total_consumed(self) -> Tuple[float, float]:
        """
        获取总消耗预算
        
        Returns:
            (总消耗 ε, 总消耗 δ)
        """
        consumed_epsilon = self.initial_epsilon - self.remaining_epsilon
        consumed_delta = self.initial_delta - self.remaining_delta
        return consumed_epsilon, consumed_delta
    
    def reset(self) -> None:
        """
        重置隐私预算
        """
        self.remaining_epsilon = self.initial_epsilon
        self.remaining_delta = self.initial_delta
        self.consumption_history.clear()
        
    def get_consumption_history(self) -> List[Dict[str, float]]:
        """
        获取消耗历史
        
        Returns:
            消耗历史列表
        """
        return self.consumption_history.copy()


class DifferentialPrivacy:
    """
    差分隐私机制实现
    提供 Laplace 机制、高斯机制等差分隐私方法
    """
    
    def __init__(self, epsilon: float = 1.0, delta: float = 1e-5):
        """
        初始化差分隐私
        
        Args:
            epsilon: 隐私预算
            delta: 隐私参数
        """
        self.epsilon = epsilon
        self.delta = delta
        
        # 隐私预算管理器
        self.budget_manager = PrivacyBudget(epsilon, delta)
        
    def laplace_mechanism(self, value: float, sensitivity: float,
                          epsilon: Optional[float] = None) -> float:
        """
        Laplace 机制
        添加 Laplace 噪声实现差分隐私
        
        Args:
            value: 原始值
            sensitivity: 敏感度
            epsilon: 隐私预算（可选，使用默认值）
            
        Returns:
            加噪后的值
        """
        if epsilon is None:
            epsilon = self.epsilon
            
        # 计算噪声尺度
        scale = sensitivity / epsilon
        
        # 生成 Laplace 噪声
        # Laplace 分布: f(x) = 1/(2b) * exp(-|x|/b)
        u = np.random.uniform(-0.5, 0.5)
        noise = -scale * np.sign(u) * np.log(1 - 2 * np.abs(u))
        
        return value + noise
    
    def gaussian_mechanism(self, value: float, sensitivity: float,
                           epsilon: Optional[float] = None,
                           delta: Optional[float] = None) -> float:
        """
        高斯机制
        添加高斯噪声实现近似差分隐私
        
        Args:
            value: 原始值
            sensitivity: 敏感度
            epsilon: 隐私预算
            delta: 隐私参数
            
        Returns:
            加噪后的值
        """
        if epsilon is None:
            epsilon = self.epsilon
        if delta is None:
            delta = self.delta
            
        # 计算高斯噪声标准差
        # 公式来自 Dwork 和 Roth 的差分隐私基础
        # sigma = sqrt(2 * ln(1.25/delta)) * sensitivity / epsilon
        sigma = np.sqrt(2 * np.log(1.25 / delta)) * sensitivity / epsilon
        
        # 生成高斯噪声
        noise = np.random.normal(0, sigma)
        
        return value + noise
    
    def add_noise_to_array(self, array: np.ndarray, sensitivity: float,
                           mechanism: str = 'laplace',
                           epsilon: Optional[float] = None) -> np.ndarray:
        """
        为数组添加噪声
        
        Args:
            array: 原始数组
            sensitivity: 敏感度
            mechanism: 机制类型 ('laplace', 'gaussian')
            epsilon: 隐私预算
            
        Returns:
            加噪后的数组
        """
        noisy_array = array.copy()
        
        if mechanism == 'laplace':
            for i in np.ndindex(array.shape):
                noisy_array[i] = self.laplace_mechanism(
                    array[i], sensitivity, epsilon
                )
        else:  # gaussian
            for i in np.ndindex(array.shape):
                noisy_array[i] = self.gaussian_mechanism(
                    array[i], sensitivity, epsilon
                )
                
        return noisy_array
    
    def privatize_count(self, count: int, epsilon: Optional[float] = None) -> float:
        """
        隐私保护计数
        
        Args:
            count: 原始计数
            epsilon: 隐私预算
            
        Returns:
            隐私保护后的计数
        """
        # 计数查询的敏感度为 1
        return self.laplace_mechanism(count, sensitivity=1.0, epsilon=epsilon)
    
    def privatize_sum(self, sum_value: float, min_val: float, max_val: float,
                      epsilon: Optional[float] = None) -> float:
        """
        隐私保护求和
        
        Args:
            sum_value: 原始和
            min_val: 最小值
            max_val: 最大值
            epsilon: 隐私预算
            
        Returns:
            隐私保护后的和
        """
        # 求和查询的敏感度为 max_val - min_val
        sensitivity = max_val - min_val
        return self.laplace_mechanism(sum_value, sensitivity, epsilon)
    
    def privatize_mean(self, values: np.ndarray, min_val: float, max_val: float,
                       epsilon: Optional[float] = None) -> float:
        """
        隐私保护均值
        
        Args:
            values: 值数组
            min_val: 最小值
            max_val: 最大值
            epsilon: 隐私预算
            
        Returns:
            隐私保护后的均值
        """
        n = len(values)
        
        if n == 0:
            return 0.0
            
        # 将预算分配给计数和求和
        if epsilon is None:
            epsilon = self.epsilon
            
        epsilon_count = epsilon * 0.5
        epsilon_sum = epsilon * 0.5
        
        # 隐私保护计数
        noisy_count = self.privatize_count(n, epsilon_count)
        
        # 隐私保护求和
        sum_val = np.sum(values)
        sensitivity_sum = max_val - min_val
        noisy_sum = self.laplace_mechanism(sum_val, sensitivity_sum, epsilon_sum)
        
        # 计算均值
        if noisy_count > 0:
            return noisy_sum / noisy_count
        else:
            return 0.0
        
    def exponential_mechanism(self, scores: np.ndarray, sensitivity: float,
                              epsilon: Optional[float] = None) -> int:
        """
        指数机制
        从候选集中选择近似最优的元素
        
        Args:
            scores: 每个候选的得分
            sensitivity: 敏感度
            epsilon: 隐私预算
            
        Returns:
            选中的候选索引
        """
        if epsilon is None:
            epsilon = self.epsilon
            
        # 计算概率
        # exp(epsilon * score / (2 * sensitivity))
        probabilities = np.exp(epsilon * scores / (2 * sensitivity))
        
        # 归一化
        probabilities = probabilities / np.sum(probabilities)
        
        # 采样
        selected_index = np.random.choice(len(scores), p=probabilities)
        
        return int(selected_index)
    
    def compute_sensitivity_count(self, n: int = 1) -> float:
        """
        计算计数查询的敏感度
        
        Args:
            n: 查询数量
            
        Returns:
            敏感度
        """
        return float(n)  # 每个计数查询的敏感度为 1
    
    def compute_sensitivity_sum(self, min_val: float, max_val: float) -> float:
        """
        计算求和查询的敏感度
        
        Args:
            min_val: 最小值
            max_val: 最大值
            
        Returns:
            敏感度
        """
        return max_val - min_val
    
    def compute_sensitivity_mean(self, min_val: float, max_val: float,
                                 n_min: int = 1) -> float:
        """
        计算均值查询的敏感度（近似
        
        Args:
            min_val: 最小值
            max_val: 最大值
            n_min: 最小样本数
            
        Returns:
            敏感度
        """
        return (max_val - min_val) / n_min
    
    def check_budget(self, required_epsilon: float,
                     required_delta: float = 0.0) -> bool:
        """
        检查预算是否足够
        
        Args:
            required_epsilon: 需要的 ε
            required_delta: 需要的 δ
            
        Returns:
            是否足够
        """
        return self.budget_manager.can_consume(required_epsilon, required_delta)
    
    def get_remaining_budget(self) -> Tuple[float, float]:
        """
        获取剩余预算
        
        Returns:
            (剩余 ε, 剩余 δ)
        """
        return self.budget_manager.get_remaining_budget()
    
    def reset_budget(self) -> None:
        """
        重置隐私预算
        """
        self.budget_manager.reset()


class PrivateDataRelease:
    """
    隐私数据发布
    实现安全的数据发布机制
    """
    
    def __init__(self, epsilon: float = 1.0, delta: float = 1e-5):
        """
        初始化隐私数据发布
        
        Args:
            epsilon: 隐私预算
            delta: 隐私参数
        """
        self.dp = DifferentialPrivacy(epsilon, delta)
        
    def release_histogram(self, counts: np.ndarray, epsilon_per_bin: float = 0.1) -> np.ndarray:
        """
        发布隐私保护的直方图
        
        Args:
            counts: 原始计数
            epsilon_per_bin: 每个 bin 的隐私预算
            
        Returns:
            隐私保护的计数
        """
        noisy_counts = counts.copy().astype(float)
        
        for i in range(len(counts)):
            noisy_counts[i] = self.dp.privatize_count(counts[i], epsilon_per_bin)
            
        # 确保非负
        noisy_counts = np.maximum(noisy_counts, 0)
        
        return noisy_counts
    
    def release_statistics(self, data: np.ndarray, min_val: float, max_val: float,
                           epsilon: float = 1.0) -> Dict[str, float]:
        """
        发布隐私保护的统计信息
        
        Args:
            data: 原始数据
            min_val: 最小值
            max_val: 最大值
            epsilon: 总隐私预算
            
        Returns:
            隐私保护的统计信息字典
        """
        n = len(data)
        
        # 分配预算
        eps_count = epsilon * 0.2
        eps_sum = epsilon * 0.3
        eps_mean = epsilon * 0.3
        eps_var = epsilon * 0.2
        
        stats = {}
        
        # 计数
        stats['count'] = self.dp.privatize_count(n, eps_count)
        
        # 求和
        sum_val = np.sum(data)
        stats['sum'] = self.dp.laplace_mechanism(sum_val, max_val - min_val, eps_sum)
        
        # 均值
        stats['mean'] = self.dp.privatize_mean(data, min_val, max_val, eps_mean)
        
        # 方差（简化
        # 实际实现需要更复杂的机制
        variance = np.var(data)
        sensitivity_var = (max_val - min_val) ** 2 / 4  # 近似敏感度
        stats['variance'] = self.dp.laplace_mechanism(variance, sensitivity_var, eps_var)
        
        return stats
    
    def release_marginal(self, data: np.ndarray, bin_edges: np.ndarray,
                         epsilon: float = 1.0) -> Tuple[np.ndarray, np.ndarray]:
        """
        发布隐私保护的边际分布
        
        Args:
            data: 原始数据
            bin_edges: 分箱边界
            epsilon: 隐私预算
            
        Returns:
            (分箱中心, 隐私保护计数)
        """
        # 计算原始直方图
        counts, _ = np.histogram(data, bins=bin_edges)
        
        # 每个 bin 的预算
        epsilon_per_bin = epsilon / len(counts)
        
        # 添加噪声
        noisy_counts = self.release_histogram(counts, epsilon_per_bin)
        
        # 计算分箱中心
        bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
        
        return bin_centers, noisy_counts
