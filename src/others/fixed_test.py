#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
修复配置问题的测试脚本
"""

import torch
from transformers import AutoTokenizer, AutoModel
from peft import PeftModel
import os

def fix_model_config(model):
    """修复模型配置问题"""
    # 修复ChatGLMConfig缺少num_hidden_layers属性的问题
    if hasattr(model, 'config'):
        config = model.config
        if not hasattr(config, 'num_hidden_layers'):
            # 根据ChatGLM3-6B的实际配置设置
            config.num_hidden_layers = getattr(config, 'num_layers', 28)
        if not hasattr(config, 'hidden_size'):
            config.hidden_size = getattr(config, 'hidden_size', 4096)
        if not hasattr(config, 'num_attention_heads'):
            config.num_attention_heads = getattr(config, 'num_attention_heads', 32)
    return model

def safe_generate(model, tokenizer, input_ids, attention_mask, **kwargs):
    """安全的生成函数，处理各种异常"""
    try:
        # 尝试标准生成
        outputs = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            **kwargs
        )
        return outputs
    except Exception as e:
        print(f"⚠️ 标准生成失败: {e}")
        
        # 尝试简化的生成参数
        try:
            outputs = model.generate(
                input_ids=input_ids,
                max_length=input_ids.shape[1] + 100,
                temperature=0.7,
                do_sample=True,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id
            )
            return outputs
        except Exception as e2:
            print(f"⚠️ 简化生成也失败: {e2}")
            
            # 最后尝试：不使用采样
            try:
                outputs = model.generate(
                    input_ids=input_ids,
                    max_length=input_ids.shape[1] + 50,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id
                )
                return outputs
            except Exception as e3:
                print(f"❌ 所有生成方法都失败: {e3}")
                return None

def test_chat_fixed():
    """修复版本的聊天测试"""
    print("🚀 启动修复版情商聊天助手")
    
    base_model_path = "../chatglm3-6b"
    lora_model_path = "./memory_optimized_output"
    
    try:
        # 加载分词器
        print("📚 加载分词器...")
        tokenizer = AutoTokenizer.from_pretrained(
            base_model_path,
            trust_remote_code=True,
            use_fast=False  # 使用慢速分词器避免一些兼容性问题
        )
        
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        
        print("🤖 加载基础模型...")
        
        # 使用更兼容的加载方式
        model = AutoModel.from_pretrained(
            base_model_path,
            trust_remote_code=True,
            torch_dtype=torch.float16,
            low_cpu_mem_usage=True,
            device_map=None  # 不使用自动设备映射
        )
        
        # 修复配置问题
        model = fix_model_config(model)
        
        # 手动移动到GPU
        if torch.cuda.is_available():
            model = model.cuda()
            print("✅ 模型已移动到GPU")
        
        # 加载LoRA模型
        if os.path.exists(lora_model_path):
            print("⚡ 加载LoRA模型...")
            model = PeftModel.from_pretrained(
                model,
                lora_model_path,
                torch_dtype=torch.float16
            )
            model = model.merge_and_unload()
            print("✅ LoRA模型加载并合并完成")
        else:
            print("⚠️ 未找到LoRA模型，使用基础模型")
        
        model.eval()
        
        print("✅ 模型加载完成！\n")
        
        # 测试对话
        test_inputs = [
            "我今天工作很累，感觉压力很大",
            "我和朋友吵架了，心情不好",
            "我感觉很孤独",
            "你好"
        ]
        
        print("💬 开始测试对话...")
        print("=" * 60)
        
        for i, user_input in enumerate(test_inputs, 1):
            print(f"\n【测试 {i}】")
            print(f"👤 用户: {user_input}")
            
            try:
                # 构建输入
                formatted_input = f"[用户]: {user_input}\n[助手]: "
                
                # 分词
                inputs = tokenizer(
                    formatted_input,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=300
                )
                
                input_ids = inputs['input_ids']
                attention_mask = inputs.get('attention_mask', None)
                
                # 移动到设备
                if torch.cuda.is_available():
                    input_ids = input_ids.cuda()
                    if attention_mask is not None:
                        attention_mask = attention_mask.cuda()
                
                # 安全生成
                with torch.no_grad():
                    outputs = safe_generate(
                        model, tokenizer, input_ids, attention_mask,
                        max_new_tokens=100,
                        temperature=0.7,
                        top_p=0.9,
                        do_sample=True,
                        pad_token_id=tokenizer.pad_token_id,
                        eos_token_id=tokenizer.eos_token_id,
                        repetition_penalty=1.1
                    )
                
                if outputs is not None:
                    # 解码输出
                    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
                    
                    # 提取助手回复
                    if "[助手]: " in response:
                        response = response.split("[助手]: ")[-1].strip()
                    
                    print(f"🤖 助手: {response}")
                else:
                    print("❌ 无法生成回复")
                
            except Exception as e:
                print(f"❌ 处理输入 '{user_input}' 时出错: {e}")
                import traceback
                traceback.print_exc()
        
        print("\n" + "=" * 60)
        print("✅ 测试完成！")
        
    except Exception as e:
        print(f"❌ 初始化失败: {e}")
        import traceback
        traceback.print_exc()

def interactive_chat_fixed():
    """修复版本的交互式聊天"""
    print("🚀 启动修复版交互式聊天")
    
    base_model_path = "../chatglm3-6b"
    lora_model_path = "./memory_optimized_output"
    
    try:
        # 加载模型（使用与测试相同的方法）
        print("📚 加载模型组件...")
        
        tokenizer = AutoTokenizer.from_pretrained(
            base_model_path,
            trust_remote_code=True,
            use_fast=False
        )
        
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        
        model = AutoModel.from_pretrained(
            base_model_path,
            trust_remote_code=True,
            torch_dtype=torch.float16,
            low_cpu_mem_usage=True,
            device_map=None
        )
        
        model = fix_model_config(model)
        
        if torch.cuda.is_available():
            model = model.cuda()
        
        if os.path.exists(lora_model_path):
            model = PeftModel.from_pretrained(model, lora_model_path, torch_dtype=torch.float16)
            model = model.merge_and_unload()
        
        model.eval()
        
        print("✅ 模型加载完成！")
        print("\n💬 情商聊天助手已准备就绪！")
        print("输入 'quit', 'exit' 或 '退出' 结束对话")
        print("=" * 50)
        
        while True:
            try:
                user_input = input("\n👤 你: ").strip()
                
                if user_input.lower() in ['quit', 'exit', '退出', '再见']:
                    print("👋 再见！希望我们的对话对你有帮助。")
                    break
                
                if not user_input:
                    continue
                
                # 生成回复
                formatted_input = f"[用户]: {user_input}\n[助手]: "
                inputs = tokenizer(formatted_input, return_tensors="pt", padding=True, truncation=True, max_length=300)
                
                input_ids = inputs['input_ids']
                attention_mask = inputs.get('attention_mask', None)
                
                if torch.cuda.is_available():
                    input_ids = input_ids.cuda()
                    if attention_mask is not None:
                        attention_mask = attention_mask.cuda()
                
                with torch.no_grad():
                    outputs = safe_generate(
                        model, tokenizer, input_ids, attention_mask,
                        max_new_tokens=100,
                        temperature=0.7,
                        top_p=0.9,
                        do_sample=True,
                        pad_token_id=tokenizer.pad_token_id,
                        eos_token_id=tokenizer.eos_token_id,
                        repetition_penalty=1.1
                    )
                
                if outputs is not None:
                    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
                    if "[助手]: " in response:
                        response = response.split("[助手]: ")[-1].strip()
                    print(f"🤖 助手: {response}")
                else:
                    print("❌ 抱歉，我现在无法生成回复，请重试。")
                
            except KeyboardInterrupt:
                print("\n👋 再见！")
                break
            except Exception as e:
                print(f"❌ 生成回复时出错: {e}")
        
    except Exception as e:
        print(f"❌ 初始化失败: {e}")
        import traceback
        traceback.print_exc()

def main():
    """主函数"""
    print("🎯 修复版情商聊天助手测试")
    print("1. 批量测试")
    print("2. 交互式聊天")
    
    try:
        choice = input("请选择 (1/2): ").strip()
        
        if choice == "1":
            test_chat_fixed()
        elif choice == "2":
            interactive_chat_fixed()
        else:
            print("❌ 无效选择，默认运行批量测试")
            test_chat_fixed()
    
    except KeyboardInterrupt:
        print("\n👋 再见！")

if __name__ == "__main__":
    main()
