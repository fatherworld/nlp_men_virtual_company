#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
高效稳定的Accelerate+LoRA训练脚本
专为ChatGLM3-6B设计，确保GPU资源充分利用和训练稳定性
"""

import os
import json
import torch
import logging
import argparse
import math
import gc
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional
from dataclasses import dataclass, field

import numpy as np
from tqdm.auto import tqdm
from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.utils import set_seed

import transformers
from transformers import (
    AutoTokenizer,
    AutoModel,
    get_scheduler,
    SchedulerType,
)
from datasets import Dataset, load_dataset
from peft import (
    LoraConfig,
    get_peft_model,
    TaskType,
    PeftModel,
)
from torch.utils.data import DataLoader
import torch.nn.functional as F

# 设置日志
logger = get_logger(__name__)

@dataclass
class TrainingArguments:
    """训练参数配置"""
    model_name_or_path: str = field(default="../chatglm3-6b")
    data_path: str = field(default="./data/emotion_chat_data.json")
    output_dir: str = field(default="./accelerate_lora_output")
    
    # 训练参数
    num_train_epochs: int = field(default=3)
    per_device_train_batch_size: int = field(default=2)
    per_device_eval_batch_size: int = field(default=2)
    gradient_accumulation_steps: int = field(default=4)
    learning_rate: float = field(default=2e-4)
    weight_decay: float = field(default=0.01)
    max_grad_norm: float = field(default=1.0)
    
    # 学习率调度
    lr_scheduler_type: SchedulerType = field(default="cosine")
    warmup_ratio: float = field(default=0.1)
    warmup_steps: int = field(default=0)
    
    # LoRA参数
    lora_r: int = field(default=8)
    lora_alpha: int = field(default=32)
    lora_dropout: float = field(default=0.1)
    lora_target_modules: str = field(default="query_key_value,dense,dense_h_to_4h,dense_4h_to_h")
    
    # 数据参数
    max_length: int = field(default=512)
    validation_split: float = field(default=0.1)
    
    # 优化参数
    dataloader_num_workers: int = field(default=4)
    dataloader_pin_memory: bool = field(default=True)
    gradient_checkpointing: bool = field(default=True)
    fp16: bool = field(default=True)
    bf16: bool = field(default=False)
    
    # 日志和保存
    logging_steps: int = field(default=10)
    save_steps: int = field(default=500)
    eval_steps: int = field(default=500)
    save_total_limit: int = field(default=3)
    
    # 其他
    seed: int = field(default=42)
    resume_from_checkpoint: Optional[str] = field(default=None)
    report_to: str = field(default="none")  # 可以设置为"tensorboard", "wandb"等

class EmotionChatDataset:
    """情商聊天数据集处理器"""
    
    def __init__(self, data_path: str, tokenizer, max_length: int = 512):
        self.tokenizer = tokenizer
        self.max_length = max_length
        
        # 加载数据
        with open(data_path, 'r', encoding='utf-8') as f:
            self.raw_data = json.load(f)
        
        logger.info(f"加载了 {len(self.raw_data)} 条训练数据")
        
        # 预处理数据
        self.processed_data = self._preprocess_data()
        
    def _preprocess_data(self):
        """预处理数据"""
        processed = []
        
        for item in tqdm(self.raw_data, desc="预处理数据"):
            input_text = item.get('input', '').strip()
            output_text = item.get('output', '').strip()
            
            if not input_text or not output_text:
                continue
            
            # 构建对话格式
            conversation = f"[用户]: {input_text}\n[助手]: {output_text}"
            
            # 分词
            encoded = self.tokenizer(
                conversation,
                max_length=self.max_length,
                truncation=True,
                padding=False,
                return_tensors=None
            )
            
            # 创建labels（与input_ids相同，用于因果语言建模）
            labels = encoded['input_ids'].copy()
            
            processed.append({
                'input_ids': encoded['input_ids'],
                'attention_mask': encoded['attention_mask'],
                'labels': labels,
                'length': len(encoded['input_ids'])
            })
        
        logger.info(f"预处理完成，有效数据: {len(processed)} 条")
        return processed
    
    def __len__(self):
        return len(self.processed_data)
    
    def __getitem__(self, idx):
        return self.processed_data[idx]

def collate_fn(batch):
    """数据批处理函数"""
    # 找到批次中的最大长度
    max_len = max([len(item['input_ids']) for item in batch])
    
    input_ids = []
    attention_masks = []
    labels = []
    
    for item in batch:
        input_id = item['input_ids']
        attention_mask = item['attention_mask']
        label = item['labels']
        
        # 填充到最大长度
        padding_length = max_len - len(input_id)
        
        # 填充input_ids和attention_mask
        input_id = input_id + [0] * padding_length
        attention_mask = attention_mask + [0] * padding_length
        
        # 填充labels，使用-100忽略填充部分的损失计算
        label = label + [-100] * padding_length
        
        input_ids.append(input_id)
        attention_masks.append(attention_mask)
        labels.append(label)
    
    return {
        'input_ids': torch.tensor(input_ids, dtype=torch.long),
        'attention_mask': torch.tensor(attention_masks, dtype=torch.long),
        'labels': torch.tensor(labels, dtype=torch.long)
    }

def setup_model_and_tokenizer(args):
    """设置模型和分词器"""
    logger.info("加载分词器和模型...")
    
    # 添加模型路径到Python路径，以便直接导入本地模块
    import sys
    model_path = os.path.abspath(args.model_name_or_path)
    if model_path not in sys.path:
        sys.path.insert(0, model_path)
    
    try:
        # 方法1: 直接导入本地类
        logger.info("尝试直接导入本地模块...")
        from configuration_chatglm import ChatGLMConfig
        from modeling_chatglm import ChatGLMForConditionalGeneration
        from tokenization_chatglm import ChatGLMTokenizer
        
        # 加载配置
        config = ChatGLMConfig.from_pretrained(model_path)
        if not hasattr(config, 'num_hidden_layers'):
            config.num_hidden_layers = config.num_layers
        
        # 加载分词器
        tokenizer = ChatGLMTokenizer.from_pretrained(model_path)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        
        # 加载模型
        model = ChatGLMForConditionalGeneration.from_pretrained(
            model_path,
            config=config,
            torch_dtype=torch.float16 if args.fp16 else (torch.bfloat16 if args.bf16 else torch.float32),
            low_cpu_mem_usage=True
        )
        
        logger.info("✅ 使用本地模块加载成功")
        
    except Exception as e:
        logger.info(f"本地模块加载失败: {e}，尝试AutoModel方式...")
        
        # 方法2: 使用transformers但强制本地
        os.environ['HF_HUB_OFFLINE'] = '1'
        os.environ['TRANSFORMERS_OFFLINE'] = '1'
        
        # 加载分词器
        tokenizer = AutoTokenizer.from_pretrained(
            args.model_name_or_path,
            trust_remote_code=True,
            local_files_only=True,
            cache_dir=None
        )
        
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        
        # 加载模型
        model = AutoModel.from_pretrained(
            args.model_name_or_path,
            trust_remote_code=True,
            torch_dtype=torch.float16 if args.fp16 else (torch.bfloat16 if args.bf16 else torch.float32),
            low_cpu_mem_usage=True,
            local_files_only=True,
            cache_dir=None
        )
    
    # 修复配置问题
    if hasattr(model, 'config') and not hasattr(model.config, 'num_hidden_layers'):
        model.config.num_hidden_layers = getattr(model.config, 'num_layers', 28)
        logger.info(f"修复配置: num_hidden_layers = {model.config.num_hidden_layers}")
    
    # 配置LoRA
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=args.lora_target_modules.split(','),
        bias="none"
    )
    
    # 应用LoRA
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    
    # 启用梯度检查点以节省内存
    if args.gradient_checkpointing:
        model.enable_input_require_grads()
        model.gradient_checkpointing_enable()
        logger.info("启用梯度检查点")
    
    return model, tokenizer

def setup_datasets(args, tokenizer):
    """设置数据集"""
    logger.info("准备数据集...")
    
    # 创建数据集
    full_dataset = EmotionChatDataset(args.data_path, tokenizer, args.max_length)
    
    # 分割训练和验证集
    if args.validation_split > 0 and len(full_dataset) > 10:
        val_size = int(len(full_dataset) * args.validation_split)
        train_size = len(full_dataset) - val_size
        
        indices = list(range(len(full_dataset)))
        np.random.shuffle(indices)
        
        train_indices = indices[:train_size]
        val_indices = indices[train_size:]
        
        train_data = [full_dataset[i] for i in train_indices]
        val_data = [full_dataset[i] for i in val_indices]
        
        logger.info(f"训练集: {len(train_data)} 条")
        logger.info(f"验证集: {len(val_data)} 条")
        
        return train_data, val_data
    else:
        logger.info(f"训练集: {len(full_dataset)} 条")
        return full_dataset.processed_data, None

def compute_loss(model, batch):
    """计算损失"""
    outputs = model(
        input_ids=batch['input_ids'],
        attention_mask=batch['attention_mask'],
        labels=batch['labels']
    )
    return outputs.loss

def train_epoch(model, train_dataloader, optimizer, lr_scheduler, accelerator, epoch):
    """训练一个epoch"""
    model.train()
    total_loss = 0
    num_steps = 0
    
    progress_bar = tqdm(
        train_dataloader, 
        desc=f"Epoch {epoch}",
        disable=not accelerator.is_local_main_process
    )
    
    for step, batch in enumerate(progress_bar):
        with accelerator.accumulate(model):
            loss = compute_loss(model, batch)
            
            # 反向传播
            accelerator.backward(loss)
            
            # 梯度裁剪
            if accelerator.sync_gradients:
                accelerator.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()
            lr_scheduler.step()
            optimizer.zero_grad()
            
            # 记录损失
            total_loss += loss.detach().float()
            num_steps += 1
            
            # 更新进度条
            if accelerator.sync_gradients:
                progress_bar.set_postfix({
                    'loss': f'{loss.item():.4f}',
                    'avg_loss': f'{total_loss / num_steps:.4f}',
                    'lr': f'{lr_scheduler.get_last_lr()[0]:.2e}'
                })
            
            # 定期清理GPU缓存
            if step % 100 == 0:
                gc.collect()
                torch.cuda.empty_cache()
    
    return total_loss / num_steps

def evaluate(model, eval_dataloader, accelerator):
    """评估模型"""
    model.eval()
    total_loss = 0
    num_steps = 0
    
    progress_bar = tqdm(
        eval_dataloader, 
        desc="Evaluating",
        disable=not accelerator.is_local_main_process
    )
    
    with torch.no_grad():
        for batch in progress_bar:
            loss = compute_loss(model, batch)
            total_loss += loss.detach().float()
            num_steps += 1
            
            progress_bar.set_postfix({'eval_loss': f'{loss.item():.4f}'})
    
    return total_loss / num_steps

def save_checkpoint(model, tokenizer, accelerator, args, epoch, step):
    """保存检查点"""
    output_dir = Path(args.output_dir) / f"checkpoint-{step}"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 保存模型
    unwrapped_model = accelerator.unwrap_model(model)
    unwrapped_model.save_pretrained(
        output_dir,
        is_main_process=accelerator.is_main_process,
        save_function=accelerator.save
    )
    
    # 保存分词器
    if accelerator.is_main_process:
        tokenizer.save_pretrained(output_dir)
        
        # 保存训练信息
        training_info = {
            "epoch": epoch,
            "step": step,
            "model_name": args.model_name_or_path,
            "lora_config": {
                "r": args.lora_r,
                "alpha": args.lora_alpha,
                "dropout": args.lora_dropout,
                "target_modules": args.lora_target_modules
            }
        }
        
        with open(output_dir / "training_info.json", "w", encoding="utf-8") as f:
            json.dump(training_info, f, indent=2, ensure_ascii=False)
    
    logger.info(f"检查点已保存到: {output_dir}")

def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="Accelerate LoRA训练脚本")
    
    # 添加命令行参数
    parser.add_argument("--model_name_or_path", type=str, default="../chatglm3-6b")
    parser.add_argument("--data_path", type=str, default="./data/emotion_chat_data.json")
    parser.add_argument("--output_dir", type=str, default="./accelerate_lora_output")
    parser.add_argument("--num_train_epochs", type=int, default=3)
    parser.add_argument("--per_device_train_batch_size", type=int, default=2)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=4)
    parser.add_argument("--learning_rate", type=float, default=2e-4)
    parser.add_argument("--lora_r", type=int, default=8)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--resume_from_checkpoint", type=str, default=None)
    
    args = parser.parse_args()
    
    # 创建完整的训练参数对象
    training_args = TrainingArguments()
    
    # 更新参数
    for key, value in vars(args).items():
        if hasattr(training_args, key):
            setattr(training_args, key, value)
    
    # 初始化Accelerator
    accelerator = Accelerator(
        gradient_accumulation_steps=training_args.gradient_accumulation_steps,
        mixed_precision="fp16" if training_args.fp16 else ("bf16" if training_args.bf16 else "no"),
        log_with=training_args.report_to if training_args.report_to != "none" else None,
        project_dir=training_args.output_dir
    )
    
    # 设置日志
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO,
    )
    logger.info(accelerator.state, main_process_only=False)
    
    if accelerator.is_local_main_process:
        transformers.utils.logging.set_verbosity_info()
    else:
        transformers.utils.logging.set_verbosity_error()
    
    # 设置随机种子
    set_seed(training_args.seed)
    
    # 创建输出目录
    if accelerator.is_main_process:
        os.makedirs(training_args.output_dir, exist_ok=True)
    
    # 设置模型和分词器
    model, tokenizer = setup_model_and_tokenizer(training_args)
    
    # 准备数据集
    train_data, eval_data = setup_datasets(training_args, tokenizer)
    
    # 创建数据加载器
    train_dataloader = DataLoader(
        train_data,
        batch_size=training_args.per_device_train_batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=training_args.dataloader_num_workers,
        pin_memory=training_args.dataloader_pin_memory
    )
    
    eval_dataloader = None
    if eval_data:
        eval_dataloader = DataLoader(
            eval_data,
            batch_size=training_args.per_device_eval_batch_size,
            shuffle=False,
            collate_fn=collate_fn,
            num_workers=training_args.dataloader_num_workers,
            pin_memory=training_args.dataloader_pin_memory
        )
    
    # 计算训练步数
    num_update_steps_per_epoch = math.ceil(len(train_dataloader) / training_args.gradient_accumulation_steps)
    max_train_steps = training_args.num_train_epochs * num_update_steps_per_epoch
    
    # 设置优化器
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=training_args.learning_rate,
        weight_decay=training_args.weight_decay
    )
    
    # 设置学习率调度器
    num_warmup_steps = training_args.warmup_steps
    if training_args.warmup_ratio > 0:
        num_warmup_steps = int(max_train_steps * training_args.warmup_ratio)
    
    lr_scheduler = get_scheduler(
        name=training_args.lr_scheduler_type,
        optimizer=optimizer,
        num_warmup_steps=num_warmup_steps,
        num_training_steps=max_train_steps
    )
    
    # 使用Accelerator准备模型、优化器和数据加载器
    model, optimizer, train_dataloader, lr_scheduler = accelerator.prepare(
        model, optimizer, train_dataloader, lr_scheduler
    )
    
    if eval_dataloader:
        eval_dataloader = accelerator.prepare(eval_dataloader)
    
    # 记录训练信息
    logger.info("***** 训练参数 *****")
    logger.info(f"  训练样本数 = {len(train_data)}")
    logger.info(f"  训练轮数 = {training_args.num_train_epochs}")
    logger.info(f"  每设备批大小 = {training_args.per_device_train_batch_size}")
    logger.info(f"  梯度累积步数 = {training_args.gradient_accumulation_steps}")
    logger.info(f"  总批大小 = {training_args.per_device_train_batch_size * accelerator.num_processes * training_args.gradient_accumulation_steps}")
    logger.info(f"  总优化步数 = {max_train_steps}")
    logger.info(f"  学习率 = {training_args.learning_rate}")
    
    # 恢复检查点
    starting_epoch = 0
    if training_args.resume_from_checkpoint:
        accelerator.load_state(training_args.resume_from_checkpoint)
        path = os.path.basename(training_args.resume_from_checkpoint)
        training_difference = os.path.splitext(path)[0]
        resume_step = int(training_difference.replace("checkpoint-", ""))
        starting_epoch = resume_step // num_update_steps_per_epoch
        logger.info(f"从检查点恢复训练: {training_args.resume_from_checkpoint}")
    
    # 开始训练
    logger.info("***** 开始训练 *****")
    
    best_eval_loss = float('inf')
    global_step = 0
    
    for epoch in range(starting_epoch, training_args.num_train_epochs):
        # 训练一个epoch
        train_loss = train_epoch(model, train_dataloader, optimizer, lr_scheduler, accelerator, epoch + 1)
        
        logger.info(f"Epoch {epoch + 1} 训练完成，平均损失: {train_loss:.4f}")
        
        # 评估
        if eval_dataloader and (epoch + 1) % 1 == 0:  # 每个epoch评估一次
            eval_loss = evaluate(model, eval_dataloader, accelerator)
            logger.info(f"Epoch {epoch + 1} 评估损失: {eval_loss:.4f}")
            
            # 保存最佳模型
            if eval_loss < best_eval_loss:
                best_eval_loss = eval_loss
                save_checkpoint(model, tokenizer, accelerator, training_args, epoch + 1, global_step)
                logger.info(f"保存最佳模型，评估损失: {eval_loss:.4f}")
        
        # 定期保存检查点
        global_step = (epoch + 1) * num_update_steps_per_epoch
        if (epoch + 1) % 1 == 0:  # 每个epoch保存一次
            save_checkpoint(model, tokenizer, accelerator, training_args, epoch + 1, global_step)
        
        # 清理内存
        gc.collect()
        torch.cuda.empty_cache()
    
    # 保存最终模型
    final_output_dir = Path(training_args.output_dir) / "final_model"
    final_output_dir.mkdir(parents=True, exist_ok=True)
    
    unwrapped_model = accelerator.unwrap_model(model)
    unwrapped_model.save_pretrained(
        final_output_dir,
        is_main_process=accelerator.is_main_process,
        save_function=accelerator.save
    )
    
    if accelerator.is_main_process:
        tokenizer.save_pretrained(final_output_dir)
    
    logger.info("***** 训练完成 *****")
    logger.info(f"最终模型保存到: {final_output_dir}")

if __name__ == "__main__":
    main()
