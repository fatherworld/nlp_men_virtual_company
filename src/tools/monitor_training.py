#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
训练监控脚本
用于实时查看训练进度和状态
"""

import os
import time
import json
import glob
from datetime import datetime


def check_training_status():
    """检查训练状态"""
    output_dir = "./output"
    
    if not os.path.exists(output_dir):
        print("❌ 输出目录不存在，训练可能还未开始")
        return
    
    # 检查检查点文件
    checkpoints = glob.glob(os.path.join(output_dir, "checkpoint-*"))
    if checkpoints:
        latest_checkpoint = max(checkpoints, key=os.path.getctime)
        print(f"✅ 找到检查点: {latest_checkpoint}")
        
        # 检查训练状态文件
        trainer_state_file = os.path.join(latest_checkpoint, "trainer_state.json")
        if os.path.exists(trainer_state_file):
            with open(trainer_state_file, 'r', encoding='utf-8') as f:
                trainer_state = json.load(f)
            
            print(f"📊 当前步数: {trainer_state.get('global_step', 0)}")
            print(f"📈 当前轮次: {trainer_state.get('epoch', 0):.2f}")
            
            # 显示最近的日志
            log_history = trainer_state.get('log_history', [])
            if log_history:
                latest_log = log_history[-1]
                print(f"📝 最新日志: {latest_log}")
    
    # 检查模型文件
    model_files = glob.glob(os.path.join(output_dir, "adapter_*.safetensors"))
    if model_files:
        print(f"💾 找到模型文件: {len(model_files)} 个")
    
    # 检查日志文件
    log_files = glob.glob("*.log")
    if log_files:
        latest_log_file = max(log_files, key=os.path.getctime)
        print(f"📋 最新日志文件: {latest_log_file}")
        
        # 显示最后几行日志
        try:
            with open(latest_log_file, 'r', encoding='utf-8') as f:
                lines = f.readlines()
                print("\n📄 最近的日志:")
                for line in lines[-5:]:
                    print(f"   {line.strip()}")
        except Exception as e:
            print(f"读取日志文件失败: {e}")


def monitor_gpu_usage():
    """监控GPU使用情况"""
    try:
        import torch
        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                memory_allocated = torch.cuda.memory_allocated(i) / 1024**3
                memory_cached = torch.cuda.memory_reserved(i) / 1024**3
                memory_total = torch.cuda.get_device_properties(i).total_memory / 1024**3
                
                print(f"🖥️  GPU {i}:")
                print(f"   已分配: {memory_allocated:.2f} GB")
                print(f"   已缓存: {memory_cached:.2f} GB")
                print(f"   总内存: {memory_total:.2f} GB")
                print(f"   使用率: {memory_allocated/memory_total*100:.1f}%")
        else:
            print("❌ CUDA不可用")
    except ImportError:
        print("❌ PyTorch未安装，无法检查GPU状态")


def main():
    """主函数"""
    print("=" * 50)
    print("🚀 情商聊天助手训练监控")
    print("=" * 50)
    print(f"⏰ 检查时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()
    
    # 检查训练状态
    check_training_status()
    print()
    
    # 检查GPU使用情况
    monitor_gpu_usage()
    print()
    
    print("=" * 50)


if __name__ == "__main__":
    main()
