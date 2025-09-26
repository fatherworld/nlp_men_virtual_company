#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
使用Accelerate+PEFT的单卡LoRA微调脚本
专为情商聊天助手训练优化
"""

import os
import json
import torch
import logging
from datetime import datetime
from tqdm import tqdm

from transformers import (
    AutoTokenizer, 
    AutoModel,
    get_scheduler
)
from datasets import Dataset
from peft import LoraConfig, get_peft_model, TaskType
from accelerate import Accelerator
from torch.utils.data import DataLoader
import torch.nn.functional as F

# 设置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class EmotionChatDataset:
    """情商聊天数据集"""
    
    def __init__(self, data_path, tokenizer, max_length=512):
        self.tokenizer = tokenizer
        self.max_length = max_length
        
        # 加载数据
        with open(data_path, 'r', encoding='utf-8') as f:
            self.data = json.load(f)
        
        logger.info(f"加载了 {len(self.data)} 条训练数据")
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        item = self.data[idx]
        input_text = item.get('input', '')
        output_text = item.get('output', '')
        
        # 构建完整对话
        full_text = f"[用户]: {input_text}\n[助手]: {output_text}"
        
        # 分词
        encoding = self.tokenizer(
            full_text,
            max_length=self.max_length,
            truncation=True,
            padding='max_length',
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].squeeze(),
            'attention_mask': encoding['attention_mask'].squeeze(),
            'labels': encoding['input_ids'].squeeze().clone()
        }

def compute_loss(model, batch):
    """计算损失"""
    input_ids = batch['input_ids']
    attention_mask = batch['attention_mask']
    labels = batch['labels']
    
    # 前向传播
    outputs = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        labels=labels
    )
    
    return outputs.loss

def train_epoch(model, dataloader, optimizer, lr_scheduler, accelerator, epoch):
    """训练一个epoch"""
    model.train()
    total_loss = 0
    progress_bar = tqdm(dataloader, desc=f"Epoch {epoch}")
    
    for step, batch in enumerate(progress_bar):
        # 前向传播
        loss = compute_loss(model, batch)
        
        # 反向传播
        accelerator.backward(loss)
        
        # 更新参数
        optimizer.step()
        lr_scheduler.step()
        optimizer.zero_grad()
        
        # 记录损失
        total_loss += loss.item()
        avg_loss = total_loss / (step + 1)
        
        # 更新进度条
        progress_bar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'avg_loss': f'{avg_loss:.4f}',
            'lr': f'{lr_scheduler.get_last_lr()[0]:.2e}'
        })
        
        # 每10步打印一次日志
        if step % 10 == 0:
            logger.info(f"Epoch {epoch}, Step {step}: loss={loss.item():.4f}")
    
    return total_loss / len(dataloader)

def main():
    """主函数"""
    # 配置参数
    config = {
        'model_path': '../chatglm3-6b',
        'data_path': './data/emotion_chat_data.json',
        'output_dir': './accelerate_output',
        'max_length': 512,
        'batch_size': 2,
        'gradient_accumulation_steps': 2,
        'num_epochs': 3,
        'learning_rate': 2e-4,
        'weight_decay': 0.01,
        'warmup_steps': 10,
        'lora_r': 8,
        'lora_alpha': 32,
        'lora_dropout': 0.1,
        'save_steps': 50,
    }
    
    # 初始化Accelerator
    accelerator = Accelerator(
        gradient_accumulation_steps=config['gradient_accumulation_steps']
    )
    
    logger.info("开始Accelerate+PEFT LoRA微调...")
    logger.info(f"使用设备: {accelerator.device}")
    
    # 1. 加载分词器和模型
    logger.info("加载分词器和模型...")
    tokenizer = AutoTokenizer.from_pretrained(
        config['model_path'],
        trust_remote_code=True,
        padding_side="left"
    )
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    model = AutoModel.from_pretrained(
        config['model_path'],
        trust_remote_code=True,
        torch_dtype=torch.float16 if accelerator.device.type == 'cuda' else torch.float32,
        low_cpu_mem_usage=True
    )
    
    # 2. 配置LoRA
    logger.info("配置LoRA...")
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=config['lora_r'],
        lora_alpha=config['lora_alpha'],
        lora_dropout=config['lora_dropout'],
        target_modules=["query_key_value", "dense", "dense_h_to_4h", "dense_4h_to_h"],
        bias="none"
    )
    
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    
    # 3. 准备数据
    logger.info("准备数据...")
    dataset = EmotionChatDataset(
        config['data_path'], 
        tokenizer, 
        config['max_length']
    )
    
    dataloader = DataLoader(
        dataset,
        batch_size=config['batch_size'],
        shuffle=True,
        num_workers=0,
        pin_memory=True if accelerator.device.type == 'cuda' else False
    )
    
    # 4. 设置优化器和学习率调度器
    logger.info("设置优化器...")
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config['learning_rate'],
        weight_decay=config['weight_decay']
    )
    
    num_training_steps = len(dataloader) * config['num_epochs']
    lr_scheduler = get_scheduler(
        name="cosine",
        optimizer=optimizer,
        num_warmup_steps=config['warmup_steps'],
        num_training_steps=num_training_steps
    )
    
    # 5. 使用Accelerator准备模型、优化器和数据加载器
    model, optimizer, dataloader, lr_scheduler = accelerator.prepare(
        model, optimizer, dataloader, lr_scheduler
    )
    
    # 6. 开始训练
    logger.info("开始训练...")
    os.makedirs(config['output_dir'], exist_ok=True)
    
    best_loss = float('inf')
    
    for epoch in range(config['num_epochs']):
        logger.info(f"开始第 {epoch + 1} 轮训练...")
        
        avg_loss = train_epoch(
            model, dataloader, optimizer, lr_scheduler, accelerator, epoch + 1
        )
        
        logger.info(f"Epoch {epoch + 1} 完成，平均损失: {avg_loss:.4f}")
        
        # 保存最佳模型
        if avg_loss < best_loss:
            best_loss = avg_loss
            logger.info(f"保存最佳模型 (loss: {best_loss:.4f})")
            
            # 只在主进程保存模型
            if accelerator.is_main_process:
                unwrapped_model = accelerator.unwrap_model(model)
                unwrapped_model.save_pretrained(config['output_dir'])
                tokenizer.save_pretrained(config['output_dir'])
    
    logger.info("训练完成!")
    logger.info(f"最佳损失: {best_loss:.4f}")
    logger.info(f"模型已保存到: {config['output_dir']}")

if __name__ == "__main__":
    main()
