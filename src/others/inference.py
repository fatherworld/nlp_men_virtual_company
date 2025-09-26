#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
情商聊天助手推理脚本
用于测试训练后的LoRA模型
"""

import os
import torch
import argparse
from transformers import AutoTokenizer, AutoModel
from peft import PeftModel
import json


class EmotionChatBot:
    """情商聊天助手推理类"""
    
    def __init__(self, base_model_path: str, lora_model_path: str = None):
        """
        初始化聊天机器人
        
        Args:
            base_model_path: 基础模型路径
            lora_model_path: LoRA模型路径，如果为None则使用原始模型
        """
        self.base_model_path = base_model_path
        self.lora_model_path = lora_model_path
        
        self.tokenizer = None
        self.model = None
        
        self.load_model()
    
    def load_model(self):
        """加载模型和分词器"""
        print("正在加载模型...")
        
        # 加载分词器
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.base_model_path,
            trust_remote_code=True
        )
        
        # 加载基础模型
        self.model = AutoModel.from_pretrained(
            self.base_model_path,
            trust_remote_code=True,
            torch_dtype=torch.float16,
            device_map="auto"
        )
        
        # 如果有LoRA模型，则加载
        if self.lora_model_path and os.path.exists(self.lora_model_path):
            print(f"加载LoRA模型: {self.lora_model_path}")
            self.model = PeftModel.from_pretrained(
                self.model,
                self.lora_model_path,
                torch_dtype=torch.float16
            )
            self.model = self.model.merge_and_unload()
        
        self.model.eval()
        print("模型加载完成！")
    
    def generate_response(self, user_input: str, max_length: int = 512, temperature: float = 0.7, top_p: float = 0.9) -> str:
        """
        生成回复
        
        Args:
            user_input: 用户输入
            max_length: 最大生成长度
            temperature: 温度参数
            top_p: top_p参数
        
        Returns:
            生成的回复
        """
        # 构建输入格式
        formatted_input = f"[用户]: {user_input}\n[助手]: "
        
        # 编码输入
        inputs = self.tokenizer(
            formatted_input,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512
        )
        
        input_ids = inputs['input_ids']
        attention_mask = inputs['attention_mask']
        
        if torch.cuda.is_available():
            input_ids = input_ids.cuda()
            attention_mask = attention_mask.cuda()
        
        # 生成回复
        with torch.no_grad():
            outputs = self.model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=200,  # 使用max_new_tokens而不是max_length
                temperature=temperature,
                top_p=top_p,
                do_sample=True,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
                repetition_penalty=1.1
            )
        
        # 解码输出
        response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # 提取助手的回复部分
        if "[助手]: " in response:
            response = response.split("[助手]: ")[-1].strip()
        
        return response
    
    def chat_interactive(self):
        """交互式聊天"""
        print("=== 情商聊天助手 ===")
        print("输入 'quit' 或 'exit' 退出聊天")
        print("输入 'clear' 清屏")
        print("=" * 50)
        
        while True:
            try:
                user_input = input("\n用户: ").strip()
                
                if user_input.lower() in ['quit', 'exit', '退出']:
                    print("再见！希望我们的对话对你有帮助。")
                    break
                
                if user_input.lower() in ['clear', '清屏']:
                    os.system('cls' if os.name == 'nt' else 'clear')
                    continue
                
                if not user_input:
                    continue
                
                # 生成回复
                response = self.generate_response(user_input)
                print(f"\n助手: {response}")
                
            except KeyboardInterrupt:
                print("\n\n再见！")
                break
            except Exception as e:
                print(f"\n生成回复时出错: {e}")
    
    def batch_test(self, test_data_path: str, output_path: str = None):
        """
        批量测试
        
        Args:
            test_data_path: 测试数据路径
            output_path: 输出结果路径
        """
        if not os.path.exists(test_data_path):
            print(f"测试数据文件不存在: {test_data_path}")
            return
        
        # 加载测试数据
        with open(test_data_path, 'r', encoding='utf-8') as f:
            test_data = json.load(f)
        
        results = []
        
        print(f"开始批量测试，共 {len(test_data)} 条数据...")
        
        for i, item in enumerate(test_data):
            user_input = item.get('input', '')
            expected_output = item.get('output', '')
            
            if not user_input:
                continue
            
            print(f"测试 {i+1}/{len(test_data)}: {user_input[:50]}...")
            
            # 生成回复
            generated_output = self.generate_response(user_input)
            
            result = {
                'input': user_input,
                'expected': expected_output,
                'generated': generated_output
            }
            results.append(result)
            
            # 打印结果
            print(f"期望输出: {expected_output[:100]}...")
            print(f"生成输出: {generated_output[:100]}...")
            print("-" * 50)
        
        # 保存结果
        if output_path:
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(results, f, ensure_ascii=False, indent=2)
            print(f"测试结果已保存到: {output_path}")
        
        return results


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="情商聊天助手推理")
    parser.add_argument(
        "--base_model_path",
        type=str,
        default="./chatglm3-6b",
        help="基础模型路径"
    )
    parser.add_argument(
        "--lora_model_path",
        type=str,
        default="./output",
        help="LoRA模型路径"
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["interactive", "batch"],
        default="interactive",
        help="运行模式：interactive（交互式）或 batch（批量测试）"
    )
    parser.add_argument(
        "--test_data_path",
        type=str,
        default="./data/emotion_chat_data.json",
        help="批量测试数据路径"
    )
    parser.add_argument(
        "--output_path",
        type=str,
        default="./test_results.json",
        help="批量测试结果输出路径"
    )
    parser.add_argument(
        "--max_length",
        type=int,
        default=512,
        help="最大生成长度"
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="温度参数"
    )
    parser.add_argument(
        "--top_p",
        type=float,
        default=0.9,
        help="top_p参数"
    )
    
    args = parser.parse_args()
    
    # 初始化聊天机器人
    chatbot = EmotionChatBot(
        base_model_path=args.base_model_path,
        lora_model_path=args.lora_model_path
    )
    
    # 根据模式运行
    if args.mode == "interactive":
        chatbot.chat_interactive()
    elif args.mode == "batch":
        chatbot.batch_test(
            test_data_path=args.test_data_path,
            output_path=args.output_path
        )


if __name__ == "__main__":
    main()
