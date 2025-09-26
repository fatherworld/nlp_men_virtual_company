#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
快速测试脚本
测试模型加载和基本功能
"""

import os
import json
import torch
from transformers import AutoTokenizer, AutoModel
from peft import LoraConfig, get_peft_model, TaskType

def test_model_loading():
    """测试模型加载"""
    print("🔄 测试模型加载...")
    
    try:
        # 加载分词器
        tokenizer = AutoTokenizer.from_pretrained(
            "../chatglm3-6b",
            trust_remote_code=True
        )
        print("✅ 分词器加载成功")
        
        # 加载模型
        model = AutoModel.from_pretrained(
            "../chatglm3-6b",
            trust_remote_code=True,
            torch_dtype=torch.float16,
            device_map="auto"
        )
        print("✅ 基础模型加载成功")
        
        # 配置LoRA
        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=4,
            lora_alpha=16,
            lora_dropout=0.1,
            target_modules=["query_key_value", "dense"],
            bias="none"
        )
        
        # 应用LoRA
        model = get_peft_model(model, lora_config)
        print("✅ LoRA配置成功")
        model.print_trainable_parameters()
        
        return tokenizer, model
        
    except Exception as e:
        print(f"❌ 模型加载失败: {e}")
        return None, None

def test_data_loading():
    """测试数据加载"""
    print("🔄 测试数据加载...")
    
    data_path = "./data/emotion_chat_data.json"
    
    if not os.path.exists(data_path):
        print(f"❌ 数据文件不存在: {data_path}")
        return None
    
    try:
        with open(data_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        print(f"✅ 数据加载成功，共 {len(data)} 条")
        
        # 显示第一条数据
        if data:
            print("📝 第一条数据示例:")
            print(f"   输入: {data[0].get('input', '')[:50]}...")
            print(f"   输出: {data[0].get('output', '')[:50]}...")
        
        return data
        
    except Exception as e:
        print(f"❌ 数据加载失败: {e}")
        return None

def test_tokenization(tokenizer, data):
    """测试分词"""
    if not tokenizer or not data:
        return
    
    print("🔄 测试分词...")
    
    try:
        sample = data[0]
        input_text = sample.get('input', '')
        output_text = sample.get('output', '')
        
        # 构建对话格式
        formatted_text = f"[用户]: {input_text}\n[助手]: {output_text}"
        
        # 分词
        tokens = tokenizer(
            formatted_text,
            max_length=256,
            truncation=True,
            padding=True,
            return_tensors="pt"
        )
        
        print(f"✅ 分词成功")
        print(f"   输入长度: {tokens['input_ids'].shape}")
        print(f"   词汇表大小: {tokenizer.vocab_size}")
        
        # 解码测试
        decoded = tokenizer.decode(tokens['input_ids'][0], skip_special_tokens=True)
        print(f"   解码结果: {decoded[:100]}...")
        
    except Exception as e:
        print(f"❌ 分词测试失败: {e}")

def test_gpu_info():
    """测试GPU信息"""
    print("🔄 检查GPU信息...")
    
    if torch.cuda.is_available():
        print(f"✅ CUDA可用")
        print(f"   GPU数量: {torch.cuda.device_count()}")
        
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            memory_total = props.total_memory / 1024**3
            memory_allocated = torch.cuda.memory_allocated(i) / 1024**3
            memory_reserved = torch.cuda.memory_reserved(i) / 1024**3
            
            print(f"   GPU {i}: {props.name}")
            print(f"     总内存: {memory_total:.2f} GB")
            print(f"     已分配: {memory_allocated:.2f} GB")
            print(f"     已保留: {memory_reserved:.2f} GB")
    else:
        print("❌ CUDA不可用")

def main():
    """主函数"""
    print("=" * 60)
    print("🚀 情商聊天助手快速测试")
    print("=" * 60)
    
    # 测试GPU
    test_gpu_info()
    print()
    
    # 测试数据加载
    data = test_data_loading()
    print()
    
    # 测试模型加载
    tokenizer, model = test_model_loading()
    print()
    
    # 测试分词
    test_tokenization(tokenizer, data)
    print()
    
    print("=" * 60)
    print("✅ 测试完成！")

if __name__ == "__main__":
    main()
