#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
工具函数模块
包含数据处理、模型评估等实用函数
"""

import os
import json
from typing import List, Dict, Tuple, Optional
from datetime import datetime

# 可选依赖，如果未安装会跳过相关功能
try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

try:
    import numpy as np
    NUMPY_AVAILABLE = True
except ImportError:
    NUMPY_AVAILABLE = False


def setup_logging(log_dir: str = "./logs") -> None:
    """
    设置日志配置
    
    Args:
        log_dir: 日志目录
    """
    import logging
    
    os.makedirs(log_dir, exist_ok=True)
    
    # 创建日志文件名
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(log_dir, f"training_{timestamp}.log")
    
    # 配置日志
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file, encoding='utf-8'),
            logging.StreamHandler()
        ]
    )


def check_gpu_memory():
    """检查GPU内存使用情况"""
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            memory_allocated = torch.cuda.memory_allocated(i) / 1024**3
            memory_cached = torch.cuda.memory_reserved(i) / 1024**3
            memory_total = torch.cuda.get_device_properties(i).total_memory / 1024**3
            
            print(f"GPU {i}:")
            print(f"  已分配内存: {memory_allocated:.2f} GB")
            print(f"  已缓存内存: {memory_cached:.2f} GB")
            print(f"  总内存: {memory_total:.2f} GB")
            print(f"  使用率: {memory_allocated/memory_total*100:.1f}%")
    else:
        print("CUDA不可用")


def clear_gpu_cache():
    """清理GPU缓存"""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        print("GPU缓存已清理")


def save_model_info(model, tokenizer, save_path: str):
    """
    保存模型信息
    
    Args:
        model: 模型对象
        tokenizer: 分词器
        save_path: 保存路径
    """
    info = {
        "model_type": type(model).__name__,
        "vocab_size": tokenizer.vocab_size,
        "max_position_embeddings": getattr(model.config, 'max_position_embeddings', None),
        "hidden_size": getattr(model.config, 'hidden_size', None),
        "num_attention_heads": getattr(model.config, 'num_attention_heads', None),
        "num_hidden_layers": getattr(model.config, 'num_hidden_layers', None),
        "timestamp": datetime.now().isoformat()
    }
    
    with open(save_path, 'w', encoding='utf-8') as f:
        json.dump(info, f, ensure_ascii=False, indent=2)


def create_data_statistics(data_path: str, output_path: str = None):
    """
    创建数据集统计信息
    
    Args:
        data_path: 数据集路径
        output_path: 输出路径
    """
    if not os.path.exists(data_path):
        print(f"数据文件不存在: {data_path}")
        return
    
    with open(data_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # 统计信息
    stats = {
        "总样本数": len(data),
        "平均输入长度": np.mean([len(item.get('input', '')) for item in data]),
        "平均输出长度": np.mean([len(item.get('output', '')) for item in data]),
        "最长输入长度": max([len(item.get('input', '')) for item in data]),
        "最长输出长度": max([len(item.get('output', '')) for item in data]),
        "最短输入长度": min([len(item.get('input', '')) for item in data]),
        "最短输出长度": min([len(item.get('output', '')) for item in data])
    }
    
    # 打印统计信息
    print("数据集统计信息:")
    for key, value in stats.items():
        if isinstance(value, float):
            print(f"  {key}: {value:.2f}")
        else:
            print(f"  {key}: {value}")
    
    # 保存统计信息
    if output_path:
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(stats, f, ensure_ascii=False, indent=2)
        print(f"统计信息已保存到: {output_path}")
    
    return stats


def plot_training_curves(log_file: str, output_dir: str = "./plots"):
    """
    绘制训练曲线
    
    Args:
        log_file: 日志文件路径
        output_dir: 输出目录
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # 这里需要根据实际的日志格式来解析训练数据
    # 示例实现
    epochs = []
    train_losses = []
    eval_losses = []
    
    try:
        with open(log_file, 'r', encoding='utf-8') as f:
            for line in f:
                if "train_loss" in line:
                    # 解析训练损失
                    pass
                elif "eval_loss" in line:
                    # 解析验证损失
                    pass
    except FileNotFoundError:
        print(f"日志文件不存在: {log_file}")
        return
    
    # 绘制曲线
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 2, 1)
    plt.plot(epochs, train_losses, label='Training Loss')
    plt.plot(epochs, eval_losses, label='Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training and Validation Loss')
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'training_curves.png'), dpi=300, bbox_inches='tight')
    plt.show()


def evaluate_responses(generated_responses: List[str], reference_responses: List[str]) -> Dict:
    """
    评估生成的回复质量
    
    Args:
        generated_responses: 生成的回复列表
        reference_responses: 参考回复列表
    
    Returns:
        评估指标字典
    """
    # 这里可以实现更复杂的评估指标
    # 如BLEU、ROUGE、情感分析等
    
    metrics = {
        "样本数量": len(generated_responses),
        "平均生成长度": np.mean([len(resp) for resp in generated_responses]),
        "平均参考长度": np.mean([len(resp) for resp in reference_responses])
    }
    
    return metrics


def create_emotion_keywords():
    """创建情感关键词字典"""
    emotion_keywords = {
        "积极情感": [
            "开心", "高兴", "快乐", "兴奋", "满足", "幸福", "愉快", "欣喜",
            "激动", "舒心", "舒服", "轻松", "自信", "骄傲", "成就感"
        ],
        "消极情感": [
            "难过", "伤心", "沮丧", "失望", "焦虑", "担心", "害怕", "恐惧",
            "愤怒", "生气", "烦躁", "郁闷", "压抑", "孤独", "无助", "绝望"
        ],
        "中性情感": [
            "平静", "冷静", "普通", "一般", "还好", "正常", "平常", "淡然"
        ]
    }
    
    return emotion_keywords


def analyze_emotion_distribution(data_path: str):
    """
    分析数据集中的情感分布
    
    Args:
        data_path: 数据集路径
    """
    if not os.path.exists(data_path):
        print(f"数据文件不存在: {data_path}")
        return
    
    with open(data_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    emotion_keywords = create_emotion_keywords()
    emotion_counts = {emotion: 0 for emotion in emotion_keywords.keys()}
    
    # 分析每条数据的情感倾向
    for item in data:
        input_text = item.get('input', '').lower()
        
        for emotion, keywords in emotion_keywords.items():
            if any(keyword in input_text for keyword in keywords):
                emotion_counts[emotion] += 1
                break
    
    # 打印分布
    print("情感分布统计:")
    total = sum(emotion_counts.values())
    for emotion, count in emotion_counts.items():
        percentage = count / total * 100 if total > 0 else 0
        print(f"  {emotion}: {count} ({percentage:.1f}%)")
    
    return emotion_counts


def create_training_script(output_path: str = "./run_training.sh"):
    """
    创建训练脚本
    
    Args:
        output_path: 输出路径
    """
    script_content = """#!/bin/bash

# 情商聊天助手 LoRA 微调训练脚本

echo "开始训练情商聊天助手..."

python train_lora.py \\
    --model_name_or_path ./chatglm3-6b \\
    --data_path ./data/emotion_chat_data.json \\
    --output_dir ./output \\
    --overwrite_output_dir \\
    --num_train_epochs 3 \\
    --per_device_train_batch_size 4 \\
    --per_device_eval_batch_size 4 \\
    --gradient_accumulation_steps 4 \\
    --learning_rate 2e-4 \\
    --weight_decay 0.01 \\
    --lr_scheduler_type "cosine" \\
    --warmup_steps 100 \\
    --logging_steps 10 \\
    --save_steps 500 \\
    --eval_steps 500 \\
    --evaluation_strategy "steps" \\
    --save_strategy "steps" \\
    --save_total_limit 3 \\
    --load_best_model_at_end \\
    --metric_for_best_model "eval_loss" \\
    --greater_is_better False \\
    --fp16 \\
    --dataloader_num_workers 4 \\
    --remove_unused_columns False \\
    --seed 42 \\
    --lora_r 8 \\
    --lora_alpha 32 \\
    --lora_dropout 0.1

echo "训练完成！"
echo "开始推理测试..."

python inference.py \\
    --base_model_path ./chatglm3-6b \\
    --lora_model_path ./output \\
    --mode batch \\
    --test_data_path ./data/emotion_chat_data.json \\
    --output_path ./test_results.json

echo "所有任务完成！"
"""
    
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(script_content)
    
    # 设置执行权限（Linux/Mac）
    try:
        os.chmod(output_path, 0o755)
    except:
        pass
    
    print(f"训练脚本已创建: {output_path}")


def create_windows_batch_script(output_path: str = "./run_training.bat"):
    """
    创建Windows批处理训练脚本
    
    Args:
        output_path: 输出路径
    """
    script_content = """@echo off
chcp 65001 > nul

echo 开始训练情商聊天助手...

python train_lora.py ^
    --model_name_or_path ./chatglm3-6b ^
    --data_path ./data/emotion_chat_data.json ^
    --output_dir ./output ^
    --overwrite_output_dir ^
    --num_train_epochs 3 ^
    --per_device_train_batch_size 4 ^
    --per_device_eval_batch_size 4 ^
    --gradient_accumulation_steps 4 ^
    --learning_rate 2e-4 ^
    --weight_decay 0.01 ^
    --lr_scheduler_type cosine ^
    --warmup_steps 100 ^
    --logging_steps 10 ^
    --save_steps 500 ^
    --eval_steps 500 ^
    --evaluation_strategy steps ^
    --save_strategy steps ^
    --save_total_limit 3 ^
    --load_best_model_at_end ^
    --metric_for_best_model eval_loss ^
    --greater_is_better False ^
    --fp16 ^
    --dataloader_num_workers 4 ^
    --remove_unused_columns False ^
    --seed 42 ^
    --lora_r 8 ^
    --lora_alpha 32 ^
    --lora_dropout 0.1

if %ERRORLEVEL% NEQ 0 (
    echo 训练过程中出现错误！
    pause
    exit /b %ERRORLEVEL%
)

echo 训练完成！
echo 开始推理测试...

python inference.py ^
    --base_model_path ./chatglm3-6b ^
    --lora_model_path ./output ^
    --mode batch ^
    --test_data_path ./data/emotion_chat_data.json ^
    --output_path ./test_results.json

echo 所有任务完成！
pause
"""
    
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(script_content)
    
    print(f"Windows训练脚本已创建: {output_path}")


if __name__ == "__main__":
    # 示例用法
    print("工具函数模块")
    
    try:
        # 检查GPU内存
        check_gpu_memory()
        
        # 创建情感关键词字典
        emotions = create_emotion_keywords()
        print("情感关键词字典:", emotions)
        
        # 创建训练脚本
        create_training_script()
        create_windows_batch_script()
        
        print("所有工具脚本创建完成！")
        
    except Exception as e:
        print(f"运行时出错: {e}")
        import traceback
        traceback.print_exc()
