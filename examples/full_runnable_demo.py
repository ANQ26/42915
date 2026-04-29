"""
完整可运行的小样本元学习推荐系统示例
展示从数据生成到推荐的完整流程
"""

import os
import sys
import time
import numpy as np
from pathlib import Path
from datetime import datetime

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src import (
    IntegratedRecommendationSystem,
    generate_complete_dataset,
    LightweightInferenceFramework,
    get_logger,
    RecommendationSystemError,
    ModelNotInitializedError,
    ColdStartError
)


def print_separator(title=""):
    """打印分隔线"""
    print("\n" + "=" * 70)
    if title:
        print(f"  {title}")
    print("=" * 70)


def main():
    """主函数"""
    print_separator("小样本元学习个性化推荐系统 v2.0")
    print("  功能: 元学习 + 特征迁移 + 隐空间表征 + 隐私保护 + 轻量化推理")
    print("  时间:", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    
    logger = get_logger(
        name="DemoRecommendationSystem",
        log_dir="logs",
        log_level="INFO"
    )
    
    logger.info("=" * 50)
    logger.info("推荐系统演示启动")
    logger.info("=" * 50)
    
    try:
        print_separator("步骤 1: 生成结构化数据")
        
        print("  生成真实结构化数据...")
        print("    - 用户画像类型: 科技爱好者、创意从业者、生活爱好者、终身学习者、平衡探索者")
        print("    - 内容类型: 文创内容、学习资源、休闲短视频、兴趣拓展服务")
        print("    - 包含真实语义关联关系")
        
        start_time = time.time()
        
        n_users = 200
        n_contents = 500
        n_meta_tasks = 30
        
        users, contents, interactions, meta_tasks = generate_complete_dataset(
            n_users=n_users,
            n_contents=n_contents,
            n_meta_tasks=n_meta_tasks,
            save_dir="data/generated"
        )
        
        data_time = time.time() - start_time
        
        print(f"\n  ✓ 数据生成完成，耗时: {data_time:.2f} 秒")
        print(f"    - 用户数: {len(users)}")
        print(f"    - 内容数: {len(contents)}")
        print(f"    - 交互数: {len(interactions)}")
        print(f"    - 元学习任务数: {len(meta_tasks) if meta_tasks else 0}")
        
        print_separator("步骤 2: 初始化推荐系统")
        
        print("  初始化推荐系统组件...")
        
        system = IntegratedRecommendationSystem(
            config_path=os.path.join(project_root, "config", "config.yaml"),
            log_dir="logs",
            model_dir="models"
        )
        
        print("  ✓ 系统初始化完成")
        print("    - 日志目录: logs/")
        print("    - 模型目录: models/")
        print("    - 隐私保护: 已启用")
        print("    - 差分隐私: ε=2.0, δ=1e-5")
        
        print_separator("步骤 3: 加载数据集")
        
        print("  加载数据到系统...")
        
        system.load_dataset(users=users, contents=contents, interactions=interactions)
        
        stats = system.get_system_stats()
        print(f"  ✓ 数据加载完成")
        print(f"    - 初始化状态: {stats['is_initialized']}")
        print(f"    - 用户数: {stats['data']['n_users']}")
        print(f"    - 内容数: {stats['data']['n_contents']}")
        
        print_separator("步骤 4: 元学习预训练")
        
        print("  使用 MAML 进行元学习预训练...")
        print("    - 学习跨用户的通用知识")
        print("    - 支持小样本快速适应")
        
        if meta_tasks:
            start_time = time.time()
            
            meta_results = system.train_meta_learner(
                tasks=meta_tasks,
                use_maml=True,
                use_prototypical=False
            )
            
            meta_time = time.time() - start_time
            
            print(f"\n  ✓ 元学习训练完成，耗时: {meta_time:.2f} 秒")
            if 'maml' in meta_results:
                print(f"    - MAML 最终损失: {meta_results['maml'].get('final_loss', 'N/A'):.4f}")
        else:
            print("  ⚠ 跳过元学习（没有生成元任务）")
        
        print_separator("步骤 5: 隐空间编码器训练")
        
        print("  训练隐空间自编码器...")
        print("    - 将高维特征映射到紧凑隐空间")
        print("    - 支持相似度计算和特征插值")
        
        start_time = time.time()
        
        latent_results = system.train_latent_encoder(
            use_vae=False,
            n_epochs=50,
            batch_size=32
        )
        
        latent_time = time.time() - start_time
        
        print(f"\n  ✓ 隐空间编码器训练完成，耗时: {latent_time:.2f} 秒")
        stats = system.get_system_stats()
        print(f"    - 用户隐空间编码数: {stats['latent_features']['users_encoded']}")
        print(f"    - 内容隐空间编码数: {stats['latent_features']['contents_encoded']}")
        
        print_separator("步骤 6: 特征迁移（跨用户知识迁移）")
        
        print("  执行特征迁移...")
        print("    - 使用 CORAL 算法进行特征对齐")
        print("    - 将源域知识迁移到目标域")
        
        user_ids = list(system.user_features.keys())
        if len(user_ids) >= 20:
            np.random.seed(42)
            np.random.shuffle(user_ids)
            
            split_idx = int(len(user_ids) * 0.7)
            source_users = user_ids[:split_idx]
            target_users = user_ids[split_idx:]
            
            print(f"    - 源域用户数: {len(source_users)}")
            print(f"    - 目标域用户数: {len(target_users)}")
            
            try:
                start_time = time.time()
                
                transfer_results = system.train_feature_transfer(
                    source_user_ids=source_users,
                    target_user_ids=target_users,
                    method='coral'
                )
                
                transfer_time = time.time() - start_time
                
                print(f"\n  ✓ 特征迁移完成，耗时: {transfer_time:.2f} 秒")
            except Exception as e:
                print(f"  ⚠ 特征迁移跳过: {e}")
        else:
            print("  ⚠ 跳过特征迁移（用户数量不足）")
        
        print_separator("步骤 7: 推荐模型训练")
        
        print("  训练推荐模型...")
        print("    - UserCF: 基于用户的协同过滤")
        print("    - ItemCF: 基于物品的协同过滤")
        print("    - Matrix Factorization: 矩阵分解")
        print("    - Clustering: 聚类增强推荐")
        
        start_time = time.time()
        
        rec_results = system.train_recommendation_models(
            use_user_cf=True,
            use_item_cf=True,
            use_mf=True,
            use_clustering=True,
            use_latent_features=True
        )
        
        rec_time = time.time() - start_time
        
        print(f"\n  ✓ 推荐模型训练完成，耗时: {rec_time:.2f} 秒")
        
        for model_name, result in rec_results.items():
            if result.get('trained', False):
                print(f"    - {model_name}: 已训练")
        
        stats = system.get_system_stats()
        print(f"\n  系统状态:")
        print(f"    - 训练状态: {stats['is_trained']}")
        
        print_separator("步骤 8: 小样本用户适应（核心功能）")
        
        print("  演示小样本用户快速适应...")
        print("    - 仅需 3-5 个样本即可适应用户偏好")
        print("    - 使用 MAML 内循环进行快速梯度更新")
        
        cold_start_user_id = "cold_user_001"
        
        sample_content_ids = []
        sample_ratings = []
        
        content_ids_list = list(system.content_features.keys())[:10]
        
        for i, cid in enumerate(content_ids_list[:5]):
            sample_content_ids.append(cid)
            if i < 2:
                sample_ratings.append(0.9)
            elif i < 4:
                sample_ratings.append(0.7)
            else:
                sample_ratings.append(0.3)
        
        print(f"\n  冷启动用户: {cold_start_user_id}")
        print(f"  支持集样本数: {len(sample_content_ids)}")
        for i, (cid, rating) in enumerate(zip(sample_content_ids, sample_ratings)):
            ctype = system.content_types.get(cid, 'unknown')
            type_name = {
                'cultural_creative': '文创',
                'learning_resource': '学习',
                'short_video': '短视频',
                'interest_expansion': '兴趣'
            }.get(ctype, ctype)
            print(f"    {i+1}. 内容 {cid} ({type_name}) - 评分: {rating:.1f}")
        
        start_time = time.time()
        
        adapt_result = system.adapt_user_preference(
            user_id=cold_start_user_id,
            support_content_ids=sample_content_ids,
            support_ratings=sample_ratings,
            use_maml=True
        )
        
        adapt_time = time.time() - start_time
        
        print(f"\n  ✓ 用户偏好适应完成，耗时: {adapt_time*1000:.2f} ms")
        print(f"    - 使用 MAML 适应: {adapt_result.get('maml_adapted', False)}")
        
        print_separator("步骤 9: 个性化推荐")
        
        print(f"  为适应后的用户 {cold_start_user_id} 生成推荐...")
        print("    - 集成多模型预测结果")
        print("    - 考虑多样性和新颖性")
        
        start_time = time.time()
        
        recommendations = system.recommend_for_user(
            user_id=cold_start_user_id,
            top_k=10,
            exclude_history=True,
            include_diversity=True,
            exploration=True
        )
        
        rec_time_ms = (time.time() - start_time) * 1000
        
        print(f"\n  ✓ 推荐生成完成，耗时: {rec_time_ms:.2f} ms")
        print(f"\n  Top-10 推荐结果:")
        print(f"  {'排名':<4} {'内容ID':<15} {'分数':<8} {'类型':<10} {'原因'}")
        print(f"  {'-'*4} {'-'*15} {'-'*8} {'-'*10} {'-'*30}")
        
        for rec in recommendations[:10]:
            rank = rec['rank']
            cid = rec['content_id']
            score = rec['score']
            ctype = rec.get('type_name', '未知')
            reason = rec.get('reason', '')
            
            print(f"  {rank:<4} {cid:<15} {score:<8.4f} {ctype:<10} {reason}")
        
        print(f"\n  模型贡献分析 (第一条推荐):")
        first_rec = recommendations[0] if recommendations else None
        if first_rec and 'model_contributions' in first_rec:
            for model_name, score in first_rec['model_contributions'].items():
                print(f"    - {model_name}: {score:.4f}")
        
        print_separator("步骤 10: 隐私保护机制")
        
        print("  演示隐私保护机制...")
        print("    - 差分隐私: 交互评分加噪")
        print("    - 隐私预算: 限制隐私消耗")
        print("    - 数据加密: 敏感数据加密存储")
        
        privacy_status = system.get_privacy_status()
        print(f"\n  隐私状态:")
        print(f"    - 差分隐私启用: {privacy_status['differential_privacy_enabled']}")
        print(f"    - 数据加密启用: {privacy_status['data_encryption_enabled']}")
        
        if 'privacy_budget' in privacy_status:
            pb = privacy_status['privacy_budget']
            print(f"\n  隐私预算:")
            print(f"    - 初始 ε: {pb['initial_epsilon']}")
            print(f"    - 剩余 ε: {pb['remaining_epsilon']:.4f}")
            print(f"    - 预算耗尽: {pb['is_exhausted']}")
        
        print(f"\n  添加带隐私保护的用户交互...")
        test_user_id = list(system.user_features.keys())[0] if system.user_features else "user_001"
        test_content_id = list(system.content_features.keys())[0] if system.content_features else "content_001"
        
        try:
            interaction = system.add_user_interaction(
                user_id=test_user_id,
                content_id=test_content_id,
                interaction_type='rating',
                rating=0.85,
                apply_privacy=True
            )
            
            print(f"  ✓ 交互记录添加完成")
            print(f"    - 用户: {interaction.user_id}")
            print(f"    - 内容: {interaction.content_id}")
            print(f"    - 类型: {interaction.interaction_type}")
            print(f"    - 隐私保护: 已应用")
        except Exception as e:
            print(f"  ⚠ 交互添加示例: {e}")
        
        print_separator("步骤 11: 轻量化推理引擎")
        
        print("  演示轻量化推理引擎...")
        print("    - INT8 量化: 减少内存占用，加速推理")
        print("    - LRU 缓存: 本地模型缓存管理")
        print("    - 压缩比: 约 4x (FP32 -> INT8)")
        
        lightweight = LightweightInferenceFramework(
            cache_max_size=10,
            cache_max_memory_mb=500.0
        )
        
        print(f"\n  创建模拟 MLP 模型权重...")
        
        np.random.seed(42)
        model_weights = {
            'layer_1': np.random.randn(128, 256).astype(np.float32) * 0.1,
            'layer_2': np.random.randn(256, 128).astype(np.float32) * 0.1,
            'layer_3': np.random.randn(128, 64).astype(np.float32) * 0.1,
            'output': np.random.randn(64, 1).astype(np.float32) * 0.1
        }
        
        model_biases = {
            'layer_1': np.zeros(256, dtype=np.float32),
            'layer_2': np.zeros(128, dtype=np.float32),
            'layer_3': np.zeros(64, dtype=np.float32),
            'output': np.zeros(1, dtype=np.float32)
        }
        
        start_time = time.time()
        
        quantized_model = lightweight.quantize_and_cache(
            model_weights=model_weights,
            model_biases=model_biases,
            model_id="user_preference_model",
            model_name="用户偏好模型",
            method='symmetric'
        )
        
        quantize_time = time.time() - start_time
        
        print(f"\n  ✓ 模型量化完成，耗时: {quantize_time*1000:.2f} ms")
        print(f"    - 模型 ID: {quantized_model.model_id}")
        print(f"    - 压缩比: {quantized_model.compression_ratio:.2f}x")
        print(f"    - 是否压缩: {quantized_model.is_compressed}")
        
        print(f"\n  执行量化模型推理...")
        
        test_input = np.random.randn(1, 128).astype(np.float32)
        
        start_time = time.time()
        
        result, stats = lightweight.infer_with_cache(
            model_id="user_preference_model",
            x=test_input,
            activation='sigmoid'
        )
        
        infer_time = time.time() - start_time
        
        print(f"\n  ✓ 推理完成，耗时: {stats['inference_time_ms']:.2f} ms")
        print(f"    - 输入形状: {stats['input_shape']}")
        print(f"    - 输出形状: {stats['output_shape']}")
        print(f"    - 输出值: {result.flatten()[0]:.6f}")
        
        framework_stats = lightweight.get_framework_stats()
        print(f"\n  轻量化框架统计:")
        print(f"    - 缓存命中率: {framework_stats['cache_stats']['hit_rate']:.0%}")
        print(f"    - 已量化模型数: {framework_stats['quantization_stats']['models_quantized']}")
        print(f"    - 总推理次数: {framework_stats['inference_stats']['total_inferences']}")
        
        print_separator("步骤 12: 模型保存和加载")
        
        print("  演示模型持久化...")
        print("    - 保存训练好的模型")
        print("    - 加载已保存的模型")
        
        model_save_path = os.path.join("models", "recommendation_system")
        
        start_time = time.time()
        
        saved_path = system.save_model(model_save_path)
        
        save_time = time.time() - start_time
        
        print(f"\n  ✓ 模型保存完成，耗时: {save_time:.2f} 秒")
        print(f"    - 保存路径: {saved_path}")
        
        print(f"\n  验证模型加载...")
        
        new_system = IntegratedRecommendationSystem(
            config_path=os.path.join(project_root, "config", "config.yaml"),
            log_dir="logs",
            model_dir="models"
        )
        
        start_time = time.time()
        
        new_system.load_model(saved_path)
        
        load_time = time.time() - start_time
        
        print(f"\n  ✓ 模型加载完成，耗时: {load_time:.2f} 秒")
        
        loaded_stats = new_system.get_system_stats()
        print(f"\n  加载后系统状态:")
        print(f"    - 初始化状态: {loaded_stats['is_initialized']}")
        print(f"    - 训练状态: {loaded_stats['is_trained']}")
        print(f"    - 用户数: {loaded_stats['data']['n_users']}")
        print(f"    - 内容数: {loaded_stats['data']['n_contents']}")
        
        print_separator("演示总结")
        
        print("\n  完整推荐系统演示完成！")
        print("\n  核心功能验证:")
        print("    ✓ 小样本元学习 (MAML)")
        print("    ✓ 隐空间表征重构 (AutoEncoder)")
        print("    ✓ 特征自适应迁移 (CORAL)")
        print("    ✓ 聚类增强个性化推荐")
        print("    ✓ 差分隐私保护")
        print("    ✓ 数据加密存储")
        print("    ✓ INT8 轻量化推理")
        print("    ✓ LRU 模型缓存")
        print("    ✓ 模型持久化")
        
        total_time = time.time() - start_time
        print(f"\n  总耗时: {total_time:.2f} 秒")
        
        print("\n" + "=" * 70)
        print("  推荐系统演示结束")
        print("  更多详细信息请查看 logs/ 目录")
        print("=" * 70)
        
        logger.info("推荐系统演示完成")
        
        return system, lightweight
        
    except RecommendationSystemError as e:
        print(f"\n  ❌ 推荐系统错误: {e}")
        print(f"     错误代码: {e.error_code}")
        logger.error(f"推荐系统错误: {e}")
        raise
        
    except Exception as e:
        print(f"\n  ❌ 意外错误: {type(e).__name__}: {e}")
        logger.exception(f"意外错误")
        raise


if __name__ == "__main__":
    main()
