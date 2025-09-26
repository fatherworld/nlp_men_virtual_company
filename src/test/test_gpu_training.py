#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
GPU训练环境测试脚本
验证PyTorch CUDA、Transformers、PEFT等是否正常工作
"""

import torch
import transformers
import datasets
import accelerate
import peft
from transformers import AutoTokenizer, AutoModel
import time

def test_basic_environment():
    """测试基础环境"""
    print("=== 基础环境测试 ===")
    print(f"PyTorch版本: {torch.__version__}")
    print(f"Transformers版本: {transformers.__version__}")
    print(f"Datasets版本: {datasets.__version__}")
    print(f"Accelerate版本: {accelerate.__version__}")
    print(f"PEFT版本: {peft.__version__}")
    print()

def test_cuda_support():
    """测试CUDA支持"""
    print("=== CUDA支持测试 ===")
    print(f"CUDA可用: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA版本: {torch.version.cuda}")
        print(f"GPU数量: {torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            print(f"GPU {i}: {torch.cuda.get_device_name(i)}")
            print(f"  显存总量: {torch.cuda.get_device_properties(i).total_memory / 1024**3:.1f} GB")
    print()

def test_gpu_computation():
    """测试GPU计算"""
    print("=== GPU计算测试 ===")
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"使用设备: {device}")
        
        # 创建测试张量
        x = torch.randn(1000, 1000).to(device)
        y = torch.randn(1000, 1000).to(device)
        
        # 测试矩阵乘法
        start_time = time.time()
        z = torch.mm(x, y)
        torch.cuda.synchronize()  # 等待GPU计算完成
        end_time = time.time()
        
        print(f"GPU矩阵乘法 (1000x1000): {(end_time - start_time)*1000:.2f} ms")
        print(f"结果形状: {z.shape}")
        print(f"GPU内存使用: {torch.cuda.memory_allocated()/1024**2:.1f} MB")
    else:
        print("CUDA不可用，跳过GPU计算测试")
    print()

def main():
    """主函数"""
    print("🚀 墨言AI训练环境测试")
    print("=" * 50)
    
    test_basic_environment()
    test_cuda_support()
    test_gpu_computation()
    
    print("=" * 50)
    if torch.cuda.is_available():
        print("✅ 恭喜！您的GPU训练环境已完全配置成功！")
        print("🎯 现在可以开始训练您的情商聊天AI模型了！")
        print("\n📝 下一步建议：")
        print("1. 准备训练数据（情商聊天对话数据）")
        print("2. 下载ChatGLM3-6B基础模型")
        print("3. 开始LoRA微调训练")
    else:
        print("⚠️ GPU不可用，建议检查NVIDIA驱动和CUDA安装")
    
    print("\n关于DeepSpeed：")
    print("- DeepSpeed安装失败是因为缺少完整的CUDA Toolkit")
    print("- 对于单卡训练，可以使用Accelerate替代DeepSpeed")
    print("- 如需多卡训练，建议安装完整的CUDA Toolkit 11.8")

if __name__ == "__main__":
    main()

