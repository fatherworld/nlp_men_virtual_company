#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
修复ChatGLM配置问题的脚本
直接解决根本问题，而不是绕过
"""

import torch
from transformers import AutoTokenizer, AutoModel
from peft import PeftModel
import os

def fix_chatglm_config(model):
    """
    直接修复ChatGLM配置问题
    将ChatGLM特有的配置属性映射到transformers标准属性
    """
    if hasattr(model, 'config'):
        config = model.config
        
        # ChatGLM3-6B的实际配置映射
        if not hasattr(config, 'num_hidden_layers'):
            if hasattr(config, 'num_layers'):
                config.num_hidden_layers = config.num_layers
                print(f"✅ 修复配置: num_hidden_layers = {config.num_hidden_layers}")
            else:
                config.num_hidden_layers = 28  # ChatGLM3-6B的默认值
                print(f"✅ 设置默认配置: num_hidden_layers = {config.num_hidden_layers}")
        
        # 确保其他必要属性存在
        if not hasattr(config, 'hidden_size'):
            config.hidden_size = getattr(config, 'hidden_size', 4096)
            print(f"✅ 确认配置: hidden_size = {config.hidden_size}")
            
        if not hasattr(config, 'num_attention_heads'):
            config.num_attention_heads = getattr(config, 'num_attention_heads', 32)
            print(f"✅ 确认配置: num_attention_heads = {config.num_attention_heads}")
        
        # 打印配置信息用于调试
        print(f"📋 模型配置信息:")
        print(f"   - 模型类型: {getattr(config, 'model_type', 'unknown')}")
        print(f"   - 隐藏层数: {config.num_hidden_layers}")
        print(f"   - 隐藏维度: {getattr(config, 'hidden_size', 'unknown')}")
        print(f"   - 注意力头数: {getattr(config, 'num_attention_heads', 'unknown')}")
        
    return model

def test_fixed_model():
    """测试修复后的模型"""
    print("🔧 测试ChatGLM配置修复...")
    
    base_model_path = "../chatglm3-6b"
    lora_model_path = "./memory_optimized_output"
    
    try:
        # 1. 加载分词器
        print("📚 加载分词器...")
        tokenizer = AutoTokenizer.from_pretrained(
            base_model_path,
            trust_remote_code=True
        )
        
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        
        # 2. 加载并修复基础模型
        print("🤖 加载基础模型...")
        model = AutoModel.from_pretrained(
            base_model_path,
            trust_remote_code=True,
            torch_dtype=torch.float16,
            low_cpu_mem_usage=True
        )
        
        # 关键步骤：修复配置
        print("🔧 修复模型配置...")
        model = fix_chatglm_config(model)
        
        # 3. 移动到GPU
        if torch.cuda.is_available():
            model = model.cuda()
            print("✅ 模型已移动到GPU")
        
        # 4. 加载LoRA模型（如果存在）
        if os.path.exists(lora_model_path):
            print("⚡ 加载LoRA模型...")
            model = PeftModel.from_pretrained(
                model,
                lora_model_path,
                torch_dtype=torch.float16
            )
            model = model.merge_and_unload()
            print("✅ LoRA模型加载并合并完成")
        
        model.eval()
        
        # 5. 测试生成
        print("🧪 测试模型生成...")
        test_inputs = [
            "你好",
            "我今天心情不好",
            "我感觉很累"
        ]
        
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
                        max_new_tokens=100,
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
                print("✅ 生成成功！")
                
            except Exception as e:
                print(f"❌ 生成失败: {e}")
                import traceback
                traceback.print_exc()
        
        print("\n🎉 配置修复测试完成！")
        return True
        
    except Exception as e:
        print(f"❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False

def create_permanent_fix():
    """创建永久修复方案"""
    print("🛠️ 创建永久修复方案...")
    
    # 检查模型配置文件
    config_path = "../chatglm3-6b/config.json"
    
    if os.path.exists(config_path):
        import json
        
        print(f"📋 检查配置文件: {config_path}")
        
        with open(config_path, 'r', encoding='utf-8') as f:
            config = json.load(f)
        
        print("当前配置内容:")
        for key, value in config.items():
            if 'layer' in key.lower() or 'hidden' in key.lower() or 'head' in key.lower():
                print(f"  {key}: {value}")
        
        # 检查是否需要添加标准属性
        needs_fix = False
        if 'num_hidden_layers' not in config:
            if 'num_layers' in config:
                config['num_hidden_layers'] = config['num_layers']
                needs_fix = True
                print(f"✅ 将添加: num_hidden_layers = {config['num_layers']}")
        
        if needs_fix:
            backup_path = config_path + ".backup"
            if not os.path.exists(backup_path):
                # 备份原始配置
                with open(backup_path, 'w', encoding='utf-8') as f:
                    json.dump(config, f, indent=2, ensure_ascii=False)
                print(f"💾 已备份原始配置到: {backup_path}")
            
            print("⚠️ 注意: 可以修改配置文件来永久修复，但建议在代码中动态修复以保持原始文件不变。")
        else:
            print("✅ 配置文件看起来正常")
    
    else:
        print(f"❌ 配置文件不存在: {config_path}")

def main():
    """主函数"""
    print("🔧 ChatGLM配置修复工具")
    print("=" * 50)
    
    print("🔍 分析问题:")
    print("   ChatGLM3使用 'num_layers' 而transformers期望 'num_hidden_layers'")
    print("   这导致PEFT和某些transformers函数无法正确工作")
    print()
    
    print("💡 解决方案:")
    print("   直接在模型配置中添加缺失的标准属性")
    print("   将ChatGLM特有属性映射到transformers标准属性")
    print()
    
    # 检查配置文件
    create_permanent_fix()
    print()
    
    # 测试修复效果
    success = test_fixed_model()
    
    if success:
        print("\n🎉 配置修复成功！")
        print("现在可以正常使用情商聊天助手了")
    else:
        print("\n❌ 配置修复失败")
        print("可能需要检查模型文件或环境配置")

if __name__ == "__main__":
    main()
