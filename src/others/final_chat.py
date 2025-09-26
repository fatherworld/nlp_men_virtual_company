#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
最终版本的情商聊天助手
解决所有已知问题
"""

import torch
from transformers import AutoTokenizer, AutoModel
from peft import PeftModel
import os

def create_attention_mask(input_ids, pad_token_id):
    """手动创建attention_mask"""
    return (input_ids != pad_token_id).long()

def safe_chat_generate(model, tokenizer, input_text, max_new_tokens=100):
    """最安全的生成方法"""
    try:
        # 分词
        inputs = tokenizer(
            input_text,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=400,
            add_special_tokens=True
        )
        
        input_ids = inputs['input_ids']
        
        # 确保attention_mask存在
        if 'attention_mask' in inputs and inputs['attention_mask'] is not None:
            attention_mask = inputs['attention_mask']
        else:
            # 手动创建attention_mask
            attention_mask = create_attention_mask(input_ids, tokenizer.pad_token_id)
        
        # 移动到GPU
        if torch.cuda.is_available():
            input_ids = input_ids.cuda()
            attention_mask = attention_mask.cuda()
        
        # 生成参数
        generation_kwargs = {
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'max_new_tokens': max_new_tokens,
            'do_sample': True,
            'temperature': 0.7,
            'top_p': 0.9,
            'pad_token_id': tokenizer.pad_token_id,
            'eos_token_id': tokenizer.eos_token_id,
            'repetition_penalty': 1.1
        }
        
        # 生成
        with torch.no_grad():
            outputs = model.generate(**generation_kwargs)
        
        return outputs
        
    except Exception as e:
        print(f"生成过程出错: {e}")
        return None

class EmotionChatBot:
    """情商聊天助手类"""
    
    def __init__(self, base_model_path, lora_model_path=None):
        self.base_model_path = base_model_path
        self.lora_model_path = lora_model_path
        self.tokenizer = None
        self.model = None
        self.load_model()
    
    def load_model(self):
        """加载模型"""
        print("🔄 正在加载情商聊天助手...")
        
        try:
            # 加载分词器
            print("📚 加载分词器...")
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.base_model_path,
                trust_remote_code=True,
                use_fast=False
            )
            
            # 确保有pad_token
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            
            # 加载基础模型
            print("🤖 加载基础模型...")
            self.model = AutoModel.from_pretrained(
                self.base_model_path,
                trust_remote_code=True,
                torch_dtype=torch.float16,
                low_cpu_mem_usage=True
            )
            
            # 移动到GPU
            if torch.cuda.is_available():
                self.model = self.model.cuda()
                print("✅ 模型已移动到GPU")
            
            # 加载LoRA模型
            if self.lora_model_path and os.path.exists(self.lora_model_path):
                print("⚡ 加载LoRA微调模型...")
                self.model = PeftModel.from_pretrained(
                    self.model,
                    self.lora_model_path,
                    torch_dtype=torch.float16
                )
                self.model = self.model.merge_and_unload()
                print("✅ LoRA模型加载并合并完成")
            else:
                print("⚠️ 未找到LoRA模型，使用基础ChatGLM3-6B模型")
            
            self.model.eval()
            print("✅ 模型加载完成！")
            
        except Exception as e:
            print(f"❌ 模型加载失败: {e}")
            raise
    
    def chat(self, user_input):
        """单次对话"""
        if not user_input.strip():
            return "请输入您想说的话。"
        
        try:
            # 构建对话格式
            formatted_input = f"[用户]: {user_input}\n[助手]: "
            
            # 生成回复
            outputs = safe_chat_generate(
                self.model, 
                self.tokenizer, 
                formatted_input,
                max_new_tokens=120
            )
            
            if outputs is None:
                return "抱歉，我现在无法理解您的话，请重新表达一下。"
            
            # 解码输出
            response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            
            # 提取助手回复部分
            if "[助手]: " in response:
                response = response.split("[助手]: ")[-1].strip()
            
            return response if response else "我需要一点时间来思考，请稍后再试。"
            
        except Exception as e:
            print(f"对话生成错误: {e}")
            return "抱歉，我遇到了一些技术问题，请重试。"
    
    def interactive_chat(self):
        """交互式聊天"""
        print("\n💬 情商聊天助手已准备就绪！")
        print("我是您的情感支持助手，可以倾听您的心声并提供建议。")
        print("输入 'quit', 'exit' 或 '退出' 结束对话")
        print("=" * 60)
        
        while True:
            try:
                user_input = input("\n👤 你: ").strip()
                
                if user_input.lower() in ['quit', 'exit', '退出', '再见', 'bye']:
                    print("🤖 助手: 很高兴能和您聊天，希望我的陪伴对您有帮助。再见！👋")
                    break
                
                if not user_input:
                    continue
                
                # 生成回复
                response = self.chat(user_input)
                print(f"🤖 助手: {response}")
                
            except KeyboardInterrupt:
                print("\n🤖 助手: 再见！希望下次还能为您服务。👋")
                break
            except Exception as e:
                print(f"❌ 对话出错: {e}")
    
    def batch_test(self):
        """批量测试"""
        test_cases = [
            "我今天工作很累，感觉压力很大",
            "我和朋友吵架了，心情很不好",
            "我感觉很孤独，没有人理解我",
            "我对未来感到迷茫，不知道该怎么办",
            "我今天心情特别好，想分享一下",
            "我考试没考好，觉得很沮丧",
            "我最近总是失眠，很烦躁",
            "你好，你能帮助我吗？"
        ]
        
        print("🧪 开始批量测试情商聊天助手...")
        print("=" * 60)
        
        for i, test_input in enumerate(test_cases, 1):
            print(f"\n【测试 {i}/{len(test_cases)}】")
            print(f"👤 用户: {test_input}")
            
            response = self.chat(test_input)
            print(f"🤖 助手: {response}")
            
            print("-" * 40)
        
        print("\n✅ 批量测试完成！")

def main():
    """主函数"""
    print("🚀 情商聊天助手 v1.0")
    print("基于ChatGLM3-6B + LoRA微调")
    
    # 模型路径
    base_model_path = "../chatglm3-6b"
    
    # 检查可用的微调模型
    available_models = []
    model_paths = [
        ("内存优化模型", "./memory_optimized_output"),
        ("简单训练模型", "./simple_output"),
        ("快速训练模型", "./fast_output")
    ]
    
    for name, path in model_paths:
        if os.path.exists(path):
            available_models.append((name, path))
    
    # 选择模型
    if available_models:
        print(f"\n📋 找到 {len(available_models)} 个微调模型:")
        for i, (name, _) in enumerate(available_models, 1):
            print(f"  {i}. {name}")
        
        # 默认使用第一个可用模型
        selected_model = available_models[0]
        lora_model_path = selected_model[1]
        print(f"✅ 将使用: {selected_model[0]}")
    else:
        print("⚠️ 未找到微调模型，将使用基础ChatGLM3-6B模型")
        lora_model_path = None
    
    try:
        # 初始化聊天机器人
        chatbot = EmotionChatBot(base_model_path, lora_model_path)
        
        # 选择运行模式
        print("\n🎯 选择运行模式:")
        print("1. 交互式聊天")
        print("2. 批量测试")
        
        choice = input("请选择 (1/2，默认1): ").strip()
        
        if choice == "2":
            chatbot.batch_test()
        else:
            chatbot.interactive_chat()
            
    except Exception as e:
        print(f"❌ 程序运行失败: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
