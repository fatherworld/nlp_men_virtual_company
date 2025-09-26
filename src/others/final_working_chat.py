#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
最终工作版本的情商聊天助手
基于修复后的配置和兼容版本
"""

import torch
import os
import sys

def main():
    """主函数"""
    print("🚀 情商聊天助手 - 最终版本")
    print("基于ChatGLM3-6B + LoRA微调")
    print("=" * 50)
    
    # 检查环境
    print("🔍 环境检查:")
    try:
        import transformers
        print(f"   ✅ transformers版本: {transformers.__version__}")
        
        import peft
        print(f"   ✅ peft版本: {peft.__version__}")
        
        print(f"   ✅ torch版本: {torch.__version__}")
        print(f"   ✅ CUDA可用: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"   ✅ GPU: {torch.cuda.get_device_name(0)}")
        
    except ImportError as e:
        print(f"   ❌ 导入错误: {e}")
        return
    
    # 检查模型路径
    base_model_path = "../chatglm3-6b"
    if not os.path.exists(base_model_path):
        print(f"❌ 模型路径不存在: {base_model_path}")
        return
    
    # 检查关键文件
    required_files = [
        "configuration_chatglm.py",
        "modeling_chatglm.py", 
        "tokenization_chatglm.py",
        "config.json"
    ]
    
    print("\n📋 模型文件检查:")
    for file in required_files:
        file_path = os.path.join(base_model_path, file)
        if os.path.exists(file_path):
            print(f"   ✅ {file}")
        else:
            print(f"   ❌ {file} - 缺失")
    
    # 检查LoRA模型
    lora_paths = [
        "./memory_optimized_output",
        "./simple_output"
    ]
    
    available_lora = None
    print("\n⚡ LoRA模型检查:")
    for path in lora_paths:
        if os.path.exists(path):
            print(f"   ✅ {path}")
            if available_lora is None:
                available_lora = path
        else:
            print(f"   ❌ {path} - 不存在")
    
    if available_lora:
        print(f"   🎯 将使用: {available_lora}")
    else:
        print("   ⚠️ 未找到LoRA模型，将使用基础模型")
    
    print("\n" + "=" * 50)
    
    # 尝试加载模型
    try:
        from transformers import AutoTokenizer, AutoModel
        from peft import PeftModel
        
        print("📚 加载分词器...")
        tokenizer = AutoTokenizer.from_pretrained(
            base_model_path,
            trust_remote_code=True,
            local_files_only=True  # 只使用本地文件
        )
        
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        
        print("✅ 分词器加载成功")
        
        print("🤖 加载基础模型...")
        model = AutoModel.from_pretrained(
            base_model_path,
            trust_remote_code=True,
            torch_dtype=torch.float16,
            low_cpu_mem_usage=True,
            local_files_only=True
        )
        
        # 检查配置修复是否生效
        config = model.config
        if hasattr(config, 'num_hidden_layers'):
            print(f"✅ 配置修复成功: num_hidden_layers = {config.num_hidden_layers}")
        else:
            print("⚠️ 配置可能需要进一步修复")
        
        # 移动到GPU
        if torch.cuda.is_available():
            model = model.cuda()
            print("✅ 模型已移动到GPU")
        
        # 加载LoRA模型
        if available_lora:
            print(f"⚡ 加载LoRA模型: {available_lora}")
            model = PeftModel.from_pretrained(
                model,
                available_lora,
                torch_dtype=torch.float16
            )
            model = model.merge_and_unload()
            print("✅ LoRA模型加载并合并完成")
        
        model.eval()
        
        # 开始交互式聊天
        print("\n💬 情商聊天助手已准备就绪！")
        print("我是您的情感支持助手，可以倾听您的心声并提供建议。")
        print("输入 'quit', 'exit' 或 '退出' 结束对话")
        print("=" * 50)
        
        while True:
            try:
                user_input = input("\n👤 你: ").strip()
                
                if user_input.lower() in ['quit', 'exit', '退出', '再见', 'bye']:
                    print("🤖 助手: 很高兴能和您聊天，希望我的陪伴对您有帮助。再见！👋")
                    break
                
                if not user_input:
                    continue
                
                # 构建对话格式
                formatted_input = f"[用户]: {user_input}\n[助手]: "
                
                # 分词
                inputs = tokenizer(
                    formatted_input,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=400
                )
                
                # 移动到设备
                if torch.cuda.is_available():
                    inputs = {k: v.cuda() for k, v in inputs.items()}
                
                # 生成回复
                with torch.no_grad():
                    outputs = model.generate(
                        input_ids=inputs['input_ids'],
                        attention_mask=inputs['attention_mask'],
                        max_new_tokens=120,
                        temperature=0.7,
                        top_p=0.9,
                        do_sample=True,
                        pad_token_id=tokenizer.pad_token_id,
                        eos_token_id=tokenizer.eos_token_id,
                        repetition_penalty=1.1
                    )
                
                # 解码输出
                response = tokenizer.decode(outputs[0], skip_special_tokens=True)
                
                # 提取助手回复
                if "[助手]: " in response:
                    response = response.split("[助手]: ")[-1].strip()
                
                print(f"🤖 助手: {response}")
                
            except KeyboardInterrupt:
                print("\n🤖 助手: 再见！希望下次还能为您服务。👋")
                break
            except Exception as e:
                print(f"❌ 生成回复时出错: {e}")
                print("   请重试或输入其他内容。")
        
    except Exception as e:
        print(f"❌ 模型加载失败: {e}")
        print("\n🔧 可能的解决方案:")
        print("   1. 检查模型文件是否完整")
        print("   2. 确认transformers和peft版本兼容")
        print("   3. 清除transformers缓存: ~/.cache/huggingface/")
        print("   4. 重新下载模型文件")

if __name__ == "__main__":
    main()
