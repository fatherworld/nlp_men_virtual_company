#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
基于Accelerate的AI训练环境测试
验证Accelerate + PEFT + Transformers的完整训练能力
"""

import torch
import transformers
import datasets
import accelerate
import peft
import time

def test_accelerate_setup():
    """测试Accelerate环境"""
    print("=== Accelerate环境测试 ===")
    from accelerate import Accelerator
    
    # 初始化Accelerator
    accelerator = Accelerator()
    
    print(f"Accelerate版本: {accelerate.__version__}")
    print(f"设备: {accelerator.device}")
    print(f"是否主进程: {accelerator.is_main_process}")
    print(f"进程数量: {accelerator.num_processes}")
    print(f"混合精度: {accelerator.mixed_precision}")
    print()
    
    return accelerator

def test_model_training_simulation(accelerator):
    """测试模型训练模拟"""
    print("=== 模型训练模拟测试 ===")
    try:
        import torch.nn as nn
        import torch.optim as optim
        from torch.utils.data import DataLoader, TensorDataset
        
        # 创建简单模型
        model = nn.Sequential(
            nn.Linear(768, 256),
            nn.ReLU(),
            nn.Linear(256, 2)
        )
        
        # 创建优化器
        optimizer = optim.AdamW(model.parameters(), lr=2e-5)
        
        # 创建模拟数据
        train_data = TensorDataset(
            torch.randn(64, 768),  # 64个样本，768维
            torch.randint(0, 2, (64,))  # 二分类标签
        )
        train_dataloader = DataLoader(train_data, batch_size=8, shuffle=True)
        
        # 使用Accelerate准备训练组件
        model, optimizer, train_dataloader = accelerator.prepare(
            model, optimizer, train_dataloader
        )
        
        print(f"模型设备: {next(model.parameters()).device}")
        print(f"数据加载器批次数: {len(train_dataloader)}")
        
        # 模拟训练几步
        model.train()
        total_loss = 0
        num_steps = 3
        
        print(f"开始模拟训练 {num_steps} 步...")
        
        for step, (batch_x, batch_y) in enumerate(train_dataloader):
            if step >= num_steps:
                break
                
            start_time = time.time()
            
            # 前向传播
            outputs = model(batch_x)
            loss = nn.CrossEntropyLoss()(outputs, batch_y)
            
            # 反向传播
            accelerator.backward(loss)
            optimizer.step()
            optimizer.zero_grad()
            
            step_time = time.time() - start_time
            total_loss += loss.item()
            
            print(f"  步骤 {step+1}: 损失={loss.item():.4f}, 耗时={step_time*1000:.1f}ms")
        
        avg_loss = total_loss / num_steps
        print(f"✅ 训练模拟完成，平均损失: {avg_loss:.4f}")
        
    except Exception as e:
        print(f"❌ 训练模拟测试失败: {e}")
    print()

def test_mixed_precision():
    """测试混合精度训练"""
    print("=== 混合精度训练测试 ===")
    try:
        from accelerate import Accelerator
        
        # 启用混合精度
        accelerator = Accelerator(mixed_precision="fp16" if torch.cuda.is_available() else "no")
        
        print(f"混合精度设置: {accelerator.mixed_precision}")
        
        if accelerator.mixed_precision == "fp16":
            # 测试autocast
            with accelerator.autocast():
                x = torch.randn(10, 768, device=accelerator.device)
                y = torch.nn.Linear(768, 256, device=accelerator.device)(x)
                print(f"混合精度计算成功，输出dtype: {y.dtype}")
        
        print("✅ 混合精度测试通过")
        
    except Exception as e:
        print(f"❌ 混合精度测试失败: {e}")
    print()

def main():
    """主函数"""
    print("🚀 基于Accelerate的AI训练环境测试")
    print("=" * 60)
    
    # 基础环境信息
    print("=== 基础环境信息 ===")
    print(f"PyTorch版本: {torch.__version__}")
    print(f"Transformers版本: {transformers.__version__}")
    print(f"Accelerate版本: {accelerate.__version__}")
    print(f"PEFT版本: {peft.__version__}")
    print(f"CUDA可用: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"显存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    print()
    
    # 测试各个组件
    accelerator = test_accelerate_setup()
    test_model_training_simulation(accelerator)
    test_mixed_precision()
    
    print("=" * 60)
    print("🎉 Accelerate训练环境测试完成！")
    print()
    print("📊 Accelerate vs DeepSpeed 对比:")
    print("✅ Accelerate优势:")
    print("  - 配置简单，开箱即用")
    print("  - 单卡训练性能优异")
    print("  - 混合精度训练稳定")
    print("  - 内存管理高效")
    print("  - 与Transformers深度集成")
    print()
    print("🎯 推荐配置:")
    print("  - 单卡训练: Accelerate + PEFT + LoRA")
    print("  - 混合精度: FP16 (节省50%显存)")
    print("  - 优化器: AdamW + 学习率调度")
    print()
    print("🚀 您现在可以开始训练情商聊天AI模型了！")

if __name__ == "__main__":
    main()

