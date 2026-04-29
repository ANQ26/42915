"""
小样本元学习用户偏好建模与个性化推荐系统
使用示例脚本

本示例演示了如何使用整个系统的核心功能：
1. 系统初始化
2. 小样本元学习用户偏好建模
3. 特征自适应迁移
4. 隐空间表征重构
5. 聚类增强个性化推荐
6. 端边协同推理
7. 隐私保护机制
"""

import numpy as np
from typing import List, Dict, Tuple, Any
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import (
    PersonalizedRecommendationSystem,
    UserPreferenceModel,
    MAML,
    PrototypicalNetwork,
    LatentEncoder,
    VAEEncoder,
    FeatureTransfer,
    DomainAdapter,
    HybridRecommender,
    HybridClustering,
    ContentEncoder,
    CONTENT_TYPES,
    EdgeComputingManager,
    DifferentialPrivacy,
    PrivacyBudget,
    DataEncryptor,
    UserDataManager
)


def generate_sample_data(n_users: int = 100,
                      n_contents: int = 200,
                      feature_dim: int = 128) -> Tuple[Dict, Dict, Dict, List]:
    """
    生成模拟数据

    Args:
        n_users: 用户数量
        n_contents: 内容数量
        feature_dim: 特征维度

    Returns:
        (user_features, content_features, content_types, interactions)
    """
    print(f"生成模拟数据: {n_users} 用户, {n_contents} 内容, {feature_dim} 特征维度")

    np.random.seed(42)

    user_features = {}
    for i in range(n_users):
        user_id = f"user_{i:04d}"
        user_features[user_id] = np.random.randn(feature_dim).astype(np.float32)

    content_types_list = list(CONTENT_TYPES.keys())
    content_features = {}
    content_types = {}

    for i in range(n_contents):
        content_id = f"content_{i:05d}"
        content_features[content_id] = np.random.randn(feature_dim).astype(np.float32)
        content_types[content_id] = np.random.choice(content_types_list)

    interactions = []
    for user_id in user_features.keys():
        n_interactions = np.random.randint(3, 15)
        interacted_contents = np.random.choice(
            list(content_features.keys()),
            size=n_interactions,
            replace=False
        )
        for content_id in interacted_contents:
            rating = np.random.uniform(0.3, 1.0)
            interactions.append((user_id, content_id, rating))

    print(f"生成完成: {len(interactions)} 交互记录")
    return user_features, content_features, content_types, interactions


def generate_meta_learning_tasks(user_features: Dict[str, np.ndarray],
                              content_features: Dict[str, np.ndarray],
                              n_tasks: int = 50,
                              support_size: int = 5,
                              query_size: int = 10) -> List[Dict[str, Any]]:
    """
    生成元学习任务

    Args:
        user_features: 用户特征
        content_features: 内容特征
        n_tasks: 任务数量
        support_size: 支持集大小
        query_size: 查询集大小

    Returns:
        任务列表
    """
    print(f"生成 {n_tasks} 个元学习任务...")

    user_ids = list(user_features.keys())
    content_ids = list(content_features.keys())
    feature_dim = list(content_features.values())[0].shape[0]

    tasks = []

    for _ in range(n_tasks):
        user_subset = np.random.choice(user_ids, size=2, replace=False)
        user_feat = np.mean([user_features[uid] for uid in user_subset], axis=0)

        support_content_ids = np.random.choice(content_ids, size=support_size, replace=False)
        query_content_ids = np.random.choice(
            [cid for cid in content_ids if cid not in support_content_ids],
            size=query_size,
            replace=False
        )

        support_x = np.array([content_features[cid] for cid in support_content_ids])
        support_y = np.random.uniform(0.3, 1.0, size=support_size).astype(np.float32)

        query_x = np.array([content_features[cid] for cid in query_content_ids])
        query_y = np.random.uniform(0.3, 1.0, size=query_size).astype(np.float32)

        tasks.append({
            'support_x': support_x,
            'support_y': support_y,
            'query_x': query_x,
            'query_y': query_y,
            'user_features': user_feat
        })

    return tasks


def demo_system_initialization():
    """演示系统初始化"""
    print("\n" + "="*60)
    print("1. 系统初始化演示")
    print("="*60)

    config_path = os.path.join(os.path.dirname(__file__), 'config', 'config.yaml')

    system = PersonalizedRecommendationSystem(config_path=config_path)

    system.initialize(
        input_dim=128,
        meta_learner_type='maml',
        enable_edge=True,
        enable_privacy=True
    )

    print("✓ 系统初始化成功")
    print(f"  - 元学习器: MAML")
    print(f"  - 边缘计算: 已启用")
    print(f"  - 隐私保护: 已启用")

    return system


def demo_meta_learning(system: PersonalizedRecommendationSystem):
    """演示小样本元学习"""
    print("\n" + "="*60)
    print("2. 小样本元学习演示")
    print("="*60)

    user_features, content_features, content_types, interactions = generate_sample_data(
        n_users=50, n_contents=100, feature_dim=128
    )

    tasks = generate_meta_learning_tasks(
        user_features, content_features,
        n_tasks=30, support_size=5, query_size=10
    )

    print("\n训练元学习器...")

    if system.user_preference_model and system.user_preference_model.meta_learner:
        history = system.user_preference_model.meta_learner.fit(tasks[:10])

        print(f"✓ 元学习训练完成，共 {len(history)} 个episode")

    print("\n演示快速适应新用户（小样本学习）...")

    new_user_id = "new_user_001"

    support_content_ids = np.random.choice(list(content_features.keys()), size=5, replace=False)
    support_ratings = np.array([0.9, 0.8, 0.3, 0.7, 0.5], dtype=np.float32)

    system.register_user(new_user_id, np.random.randn(128).astype(np.float32))

    system.quick_adapt_user(
        user_id=new_user_id,
        support_contents=list(support_content_ids),
        support_ratings=list(support_ratings)
    )

    print("✓ 新用户适应完成")
    print(f"  - 使用 {len(support_content_ids)} 个样本完成快速适应")

    return system, user_features, content_features, content_types, interactions


def demo_recommendation(system: PersonalizedRecommendationSystem,
                       user_features: Dict,
                       content_features: Dict,
                       content_types: Dict,
                       interactions: List):
    """演示个性化推荐"""
    print("\n" + "="*60)
    print("3. 聚类增强个性化推荐演示")
    print("="*60)

    for user_id, features in user_features.items():
        system.register_user(user_id, features)

    for content_id, features in content_features.items():
        system.content_features[content_id] = features
        system.content_types[content_id] = content_types[content_id]

    for user_id, content_id, rating in interactions:
        system.add_interaction(user_id, content_id, rating, apply_privacy=False)

    print("\n训练推荐模型...")
    system.train_recommender(
        use_clustering=True,
        use_user_cf=True,
        use_item_cf=True,
        use_mf=True
    )
    print("✓ 推荐模型训练完成")

    target_user_id = list(user_features.keys())[0]

    print(f"\n为用户 {target_user_id} 生成个性化推荐...")

    recommendations = system.recommend(
        user_id=target_user_id,
        top_k=10,
        exclude_history=True,
        exploration=True
    )

    print(f"\nTop-10 推荐结果:")
    for i, (content_id, score, reason) in enumerate(recommendations[:10], 1):
        ctype = content_types.get(content_id, 'unknown')
        type_name = CONTENT_TYPES.get(ctype, {}).get('name', ctype)
        print(f"  {i}. {content_id} - 分数: {score:.4f} - {reason} - 类型: {type_name}")

    if recommendations:
        content_id = recommendations[0][0]
        explanation = system.get_recommendation_explanation(target_user_id, content_id)
        print(f"\n推荐解释 (针对 {content_id}):")
        print(f"  - 内容类型: {explanation.get('content_type', 'unknown')}")
        if 'factors' in explanation and 'clustering' in explanation['factors']:
            cluster_info = explanation['factors']['clustering']
            print(f"  - 用户簇: {cluster_info.get('user_cluster')}")
            print(f"  - 内容簇: {cluster_info.get('content_cluster')}")
            print(f"  - 偏好分数: {cluster_info.get('preference_score', 0):.4f}")

    return system


def demo_latent_space(system: PersonalizedRecommendationSystem,
                      user_features: Dict,
                      content_features: Dict):
    """演示隐空间表征"""
    print("\n" + "="*60)
    print("4. 隐空间表征与相似度计算演示")
    print("="*60)

    user_ids = list(user_features.keys())[:3]
    content_ids = list(content_features.keys())[:5]

    print("\n用户隐空间表征:")
    for user_id in user_ids:
        latent = system.get_user_latent_representation(user_id)
        if latent is not None:
            print(f"  {user_id}: 隐空间维度 = {latent.shape[0]}, L2范数 = {np.linalg.norm(latent):.4f}")

    print("\n内容隐空间表征:")
    for content_id in content_ids:
        latent = system.get_content_latent_representation(content_id)
        if latent is not None:
            print(f"  {content_id}: 隐空间维度 = {latent.shape[0]}, L2范数 = {np.linalg.norm(latent):.4f}")

    print("\n内容相似度计算（基于隐空间）:")
    if len(content_ids) >= 2:
        sim = system.compute_content_similarity(content_ids[0], content_ids[1])
        print(f"  {content_ids[0]} <-> {content_ids[1]}: 相似度 = {sim:.4f}")

    return system


def demo_feature_transfer(system: PersonalizedRecommendationSystem,
                        user_features: Dict):
    """演示特征自适应迁移"""
    print("\n" + "="*60)
    print("5. 特征自适应迁移演示")
    print("="*60)

    transfer = FeatureTransfer()

    user_ids = list(user_features.keys())
    source_users = user_ids[:40]
    target_users = user_ids[40:50]

    source_features = np.array([user_features[uid] for uid in source_users])
    target_features = np.array([user_features[uid] for uid in target_users])

    print(f"源域用户数: {len(source_users)}, 目标域用户数: {len(target_users)}")

    print("\n执行 CORAL 特征对齐...")
    source_aligned, target_aligned = transfer.domain_adaptive_feature_transfer(
        source_features,
        np.zeros(len(source_features)),
        target_features,
        method='coral'
    )

    print(f"✓ 特征迁移完成")
    print(f"  - 源域特征维度: {source_aligned.shape[1]}")
    print(f"  - 目标域特征维度: {target_aligned.shape[1]}")

    source_mean = np.mean(source_features, axis=0)
    target_mean = np.mean(target_features, axis=0)
    aligned_source_mean = np.mean(source_aligned, axis=0)

    print(f"\n对齐前后统计差异:")
    print(f"  - 源域-目标域均值差异 (对齐前): {np.linalg.norm(source_mean - target_mean):.4f}")
    print(f"  - 源域-目标域均值差异 (对齐后): {np.linalg.norm(aligned_source_mean - target_mean):.4f}")

    return system


def demo_privacy_protection():
    """演示隐私保护机制"""
    print("\n" + "="*60)
    print("6. 隐私保护机制演示")
    print("="*60)

    dp = DifferentialPrivacy(epsilon=1.0, delta=1e-5)

    original_count = 1000
    privatized_count = dp.privatize_count(original_count)
    print(f"\n差分隐私 - 计数保护:")
    print(f"  - 原始计数: {original_count}")
    print(f"  - 隐私保护后计数: {privatized_count:.2f}")
    print(f"  - 绝对误差: {abs(privatized_count - original_count):.2f}")

    original_values = np.random.uniform(0, 100, size=100)
    private_mean = dp.privatize_mean(original_values, min_val=0, max_val=100)
    true_mean = np.mean(original_values)
    print(f"\n差分隐私 - 均值保护:")
    print(f"  - 真实均值: {true_mean:.4f}")
    print(f"  - 隐私保护后均值: {private_mean:.4f}")
    print(f"  - 绝对误差: {abs(private_mean - true_mean):.4f}")

    encryptor = DataEncryptor(secret_key="test_secret_key_123")

    original_text = "这是敏感的用户偏好数据"
    encrypted = encryptor.encrypt_string(original_text)
    decrypted = encryptor.decrypt_string(encrypted)

    print(f"\n数据加密演示:")
    print(f"  - 原始文本: {original_text}")
    print(f"  - 加密后 (Base64): {encrypted[:30]}...")
    print(f"  - 解密后: {decrypted}")
    print(f"  - 加密解密一致: {original_text == decrypted}")

    budget = PrivacyBudget(epsilon=1.0, delta=1e-5)

    print(f"\n隐私预算管理:")
    print(f"  - 初始预算: ε={budget.initial_epsilon}, δ={budget.initial_delta}")

    consumed = budget.consume(epsilon=0.3)
    print(f"  - 消耗 0.3 ε 后: 剩余 {budget.get_remaining_budget()[0]:.1f} ε")
    print(f"  - 消耗成功: {consumed}")

    return True


def demo_edge_computing(system: PersonalizedRecommendationSystem):
    """演示端边协同推理"""
    print("\n" + "="*60)
    print("7. 端边协同推理演示")
    print("="*60)

    if system.edge_manager is None:
        print("边缘计算未启用，跳过演示")
        return system

    edge_manager = system.edge_manager

    print("\n注册云端模型...")

    def simple_model(x):
        return np.mean(x, axis=-1, keepdims=True)

    edge_manager.register_cloud_model("preference_model", simple_model)
    edge_manager.register_cloud_model("recommendation_model", simple_model)
    print("✓ 云端模型注册完成")

    print("\n同步模型到本地缓存...")
    sync_results = edge_manager.sync_with_cloud()
    print(f"✓ 同步结果: {sync_results}")

    test_input = np.random.randn(1, 128).astype(np.float32)

    print("\n执行推理测试...")
    result, location, time_used = edge_manager.infer("preference_model", test_input)
    print(f"  - 推理位置: {location}")
    print(f"  - 推理耗时: {time_used:.6f} 秒")
    print(f"  - 推理结果形状: {result.shape if hasattr(result, 'shape') else 'N/A'}")

    result2, location2, time_used2 = edge_manager.infer("recommendation_model", test_input)
    print(f"  - 二次推理位置: {location2}")
    print(f"  - 二次推理耗时: {time_used2:.6f} 秒")

    stats = edge_manager.get_inference_stats()
    print(f"\n推理统计信息:")
    print(f"  - 总推理次数: {stats['summary']['total_inferences']}")
    print(f"  - 本地推理率: {stats['summary']['local_inference_rate']:.2%}")
    print(f"  - 缓存模型数: {stats['summary']['cached_models']}")

    return system


def demo_system_stats(system: PersonalizedRecommendationSystem):
    """演示系统统计信息"""
    print("\n" + "="*60)
    print("8. 系统统计信息")
    print("="*60)

    stats = system.get_system_stats()

    print(f"\n系统概览:")
    print(f"  - 用户数: {stats['users']}")
    print(f"  - 内容数: {stats['contents']}")
    print(f"  - 交互记录数: {stats['interactions']}")

    if stats['content_types']:
        print(f"\n内容类型分布:")
        for ctype, count in stats['content_types'].items():
            type_name = CONTENT_TYPES.get(ctype, {}).get('name', ctype)
            print(f"  - {type_name}: {count}")

    if 'models' in stats:
        print(f"\n模型状态:")
        print(f"  - 已适应的用户数: {stats['models'].get('adapted_users', 0)}")

    return system


def main():
    """主函数"""
    print("\n" + "#"*60)
    print("# 小样本元学习用户偏好建模与个性化推荐系统")
    print("# 完整功能演示")
    print("#"*60)

    system = demo_system_initialization()

    system, user_features, content_features, content_types, interactions = demo_meta_learning(system)

    system = demo_recommendation(system, user_features, content_features, content_types, interactions)

    system = demo_latent_space(system, user_features, content_features)

    system = demo_feature_transfer(system, user_features)

    demo_privacy_protection()

    system = demo_edge_computing(system)

    system = demo_system_stats(system)

    print("\n" + "#"*60)
    print("# 演示完成！")
    print("#"*60)

    return system


if __name__ == "__main__":
    main()
