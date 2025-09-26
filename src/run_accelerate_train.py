#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Accelerate训练启动脚本
简化版本，直接运行训练
"""

import subprocess
import sys
import os

def main():
    """启动Accelerate训练"""
    print("🚀 启动Accelerate+LoRA训练")
    print("=" * 50)
    
    # 检查环境
    try:
        import accelerate
        print(f"✅ Accelerate版本: {accelerate.__version__}")
    except ImportError:
        print("❌ 未安装accelerate，正在安装...")
        subprocess.run([sys.executable, "-m", "pip", "install", "accelerate"], check=True)
        import accelerate
        print(f"✅ Accelerate安装完成: {accelerate.__version__}")
    
    # 检查数据文件
    data_path = "./data/emotion_chat_data.json"
    if not os.path.exists(data_path):
        print(f"❌ 数据文件不存在: {data_path}")
        return
    
    # 检查模型路径
    model_path = "../chatglm3-6b"
    if not os.path.exists(model_path):
        print(f"❌ 模型路径不存在: {model_path}")
        return
    
    print("✅ 环境检查完成")
    
    # 训练参数
    train_args = [
        sys.executable, "accelerate_lora_train.py",
        "--model_name_or_path", model_path,
        "--data_path", data_path,
        "--output_dir", "./accelerate_lora_output",
        "--num_train_epochs", "3",
        "--per_device_train_batch_size", "2",
        "--gradient_accumulation_steps", "4",
        "--learning_rate", "2e-4",
        "--lora_r", "8",
        "--lora_alpha", "32",
        "--max_length", "512",
        "--fp16"
    ]
    
    print("🔄 开始训练...")
    print("训练参数:")
    for i in range(1, len(train_args), 2):
        if i + 1 < len(train_args) and not train_args[i+1].startswith("--"):
            print(f"  {train_args[i]}: {train_args[i+1]}")
        else:
            print(f"  {train_args[i]}: True")
    
    print("\n" + "=" * 50)
    
    # 启动训练
    try:
        result = subprocess.run(train_args, check=True)
        print("\n🎉 训练完成！")
    except subprocess.CalledProcessError as e:
        print(f"\n❌ 训练失败: {e}")
        return e.returncode
    
    return 0

if __name__ == "__main__":
    sys.exit(main())
