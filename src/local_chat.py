#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
完全本地加载的情商聊天助手
不使用transformers缓存，直接从本地路径加载
"""

import torch
import os
import sys

# 添加模型路径到Python路径，以便直接导入本地模块
MODEL_PATH = os.path.abspath("../chatglm3-6b")
if MODEL_PATH not in sys.path:
    sys.path.insert(0, MODEL_PATH)

def load_local_model():
    """完全从本地路径加载模型，不使用缓存"""
    print("🔄 从本地路径加载模型...")
    
    # 使用绝对路径
    model_path = os.path.abspath("../chatglm3-6b")
    lora_path = os.path.abspath("./stable_accelerate_output/final_model")
    
    print(f"📁 模型路径: {model_path}")
    print(f"📁 LoRA路径: {lora_path}")
    
    # 检查路径存在
    if not os.path.exists(model_path):
        print(f"❌ 模型路径不存在: {model_path}")
        return None, None, None
    
    try:
        # 方法1: 直接导入本地配置和模型类
        print("📚 导入本地配置类...")
        
        # 导入本地的配置和模型类
        from configuration_chatglm import ChatGLMConfig
        from modeling_chatglm import ChatGLMForConditionalGeneration
        from tokenization_chatglm import ChatGLMTokenizer
        
        print("✅ 本地类导入成功")
        
        # 加载配置
        print("⚙️ 加载配置...")
        config = ChatGLMConfig.from_pretrained(model_path)
        print(f"✅ 配置加载成功: num_layers={config.num_layers}")
        
        # 检查我们的修复是否生效
        if hasattr(config, 'num_hidden_layers'):
            print(f"✅ 配置修复生效: num_hidden_layers={config.num_hidden_layers}")
        else:
            print("⚠️ 正在动态添加num_hidden_layers属性...")
            config.num_hidden_layers = config.num_layers
        
        # 加载分词器
        print("📚 加载分词器...")
        tokenizer = ChatGLMTokenizer.from_pretrained(model_path)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        print("✅ 分词器加载成功")
        
        # 加载模型
        print("🤖 加载模型...")
        model = ChatGLMForConditionalGeneration.from_pretrained(
            model_path,
            config=config,
            torch_dtype=torch.float16,
            low_cpu_mem_usage=True
        )
        
        # 移动到GPU
        if torch.cuda.is_available():
            model = model.cuda()
            print("✅ 模型已移动到GPU")
        
        # 加载LoRA模型（如果存在）
        if os.path.exists(lora_path):
            print("⚡ 加载LoRA模型...")
            from peft import PeftModel
            model = PeftModel.from_pretrained(
                model,
                lora_path,
                torch_dtype=torch.float16
            )
            model = model.merge_and_unload()
            print("✅ LoRA模型加载并合并完成")
        
        model.eval()
        print("✅ 模型加载完成")
        
        return model, tokenizer, config
        
    except Exception as e:
        print(f"❌ 本地加载失败: {e}")
        print("尝试使用transformers AutoModel方式...")
        
        # 方法2: 使用transformers但指定本地路径
        try:
            from transformers import AutoTokenizer, AutoModel
            
            # 清除环境变量，强制使用本地文件
            os.environ['HF_HUB_OFFLINE'] = '1'
            os.environ['TRANSFORMERS_OFFLINE'] = '1'
            
            print("📚 使用AutoTokenizer加载分词器...")
            tokenizer = AutoTokenizer.from_pretrained(
                model_path,
                trust_remote_code=True,
                local_files_only=True,
                cache_dir=None
            )
            
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token
            
            print("🤖 使用AutoModel加载模型...")
            model = AutoModel.from_pretrained(
                model_path,
                trust_remote_code=True,
                torch_dtype=torch.float16,
                low_cpu_mem_usage=True,
                local_files_only=True,
                cache_dir=None
            )
            
            # 检查并修复配置
            config = model.config
            if not hasattr(config, 'num_hidden_layers'):
                config.num_hidden_layers = getattr(config, 'num_layers', 28)
                print(f"✅ 动态修复配置: num_hidden_layers={config.num_hidden_layers}")
            
            # 移动到GPU
            if torch.cuda.is_available():
                model = model.cuda()
                print("✅ 模型已移动到GPU")
            
            # 加载LoRA模型
            if os.path.exists(lora_path):
                print("⚡ 加载LoRA模型...")
                from peft import PeftModel
                model = PeftModel.from_pretrained(
                    model,
                    lora_path,
                    torch_dtype=torch.float16
                )
                model = model.merge_and_unload()
                print("✅ LoRA模型加载并合并完成")
            
            model.eval()
            return model, tokenizer, config
            
        except Exception as e2:
            print(f"❌ AutoModel加载也失败: {e2}")
            return None, None, None

def chat_with_model(model, tokenizer, user_input):
    """与模型对话"""
    try:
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
                attention_mask=inputs.get('attention_mask'),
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
        
        return response
        
    except Exception as e:
        print(f"❌ 生成回复时出错: {e}")
        return "抱歉，我现在无法理解您的话，请重新表达一下。"

def main():
    """主函数"""
    print("🚀 本地情商聊天助手")
    print("完全从本地路径加载，不使用transformers缓存")
    print("=" * 60)
    
    # 环境检查
    print("🔍 环境检查:")
    model_path = os.path.abspath("../chatglm3-6b")
    print(f"   📁 模型路径: {model_path}")
    print(f"   📁 路径存在: {os.path.exists(model_path)}")
    
    # 检查关键文件
    key_files = [
        "configuration_chatglm.py",
        "modeling_chatglm.py", 
        "tokenization_chatglm.py",
        "config.json"
    ]
    
    print("   📋 关键文件:")
    for file in key_files:
        file_path = os.path.join(model_path, file)
        exists = os.path.exists(file_path)
        print(f"      {'✅' if exists else '❌'} {file}")
    
    print()
    
    # 加载模型
    model, tokenizer, config = load_local_model()
    
    if model is None or tokenizer is None:
        print("❌ 模型加载失败，程序退出")
        return
    
    print("\n💬 情商聊天助手已准备就绪！")
    print("我是您的情感支持助手，可以倾听您的心声并提供建议。")
    print("输入 'quit', 'exit' 或 '退出' 结束对话")
    print("=" * 60)
    
    # 交互式聊天
    while True:
        try:
            user_input = input("\n👤 你: ").strip()
            
            if user_input.lower() in ['quit', 'exit', '退出', '再见', 'bye']:
                print("🤖 助手: 很高兴能和您聊天，希望我的陪伴对您有帮助。再见！👋")
                break
            
            if not user_input:
                continue
            
            # 生成回复
            response = chat_with_model(model, tokenizer, user_input)
            print(f"🤖 助手: {response}")
            
        except KeyboardInterrupt:
            print("\n🤖 助手: 再见！希望下次还能为您服务。👋")
            break
        except Exception as e:
            print(f"❌ 对话出错: {e}")

if __name__ == "__main__":
    main()
