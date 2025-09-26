#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
稳定的Accelerate+LoRA训练脚本
基于成功的本地加载方法，确保高效稳定运行
"""

import os
import json
import torch
import logging
import math
import gc
from datetime import datetime
from pathlib import Path
from tqdm.auto import tqdm

from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.utils import set_seed
from transformers import get_scheduler
from datasets import Dataset
from peft import LoraConfig, get_peft_model, TaskType
from torch.utils.data import DataLoader
import torch.nn.functional as F

# 设置日志
logger = get_logger(__name__)

class StableEmotionDataset:
    """稳定的情商数据集处理器"""
    
    def __init__(self, data_path, tokenizer, max_length=512):
        self.tokenizer = tokenizer
        self.max_length = max_length
        
        # 加载数据
        with open(data_path, 'r', encoding='utf-8') as f:
            raw_data = json.load(f)
        
        logger.info(f"原始数据: {len(raw_data)} 条")
        
        # 预处理数据
        self.data = []
        for item in raw_data:
            input_text = item.get('input', '').strip()
            output_text = item.get('output', '').strip()
            
            if input_text and output_text:
                conversation = f"[用户]: {input_text}\n[助手]: {output_text}"
                
                # 分词
                encoded = tokenizer(
                    conversation,
                    max_length=max_length,
                    truncation=True,
                    padding='max_length',
                    return_tensors=None
                )
                
                self.data.append({
                    'input_ids': encoded['input_ids'],
                    'attention_mask': encoded['attention_mask'],
                    'labels': encoded['input_ids'].copy()
                })
        
        logger.info(f"处理后数据: {len(self.data)} 条")
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        item = self.data[idx]
        return {
            'input_ids': torch.tensor(item['input_ids'], dtype=torch.long),
            'attention_mask': torch.tensor(item['attention_mask'], dtype=torch.long),
            'labels': torch.tensor(item['labels'], dtype=torch.long)
        }

def setup_model_tokenizer():
    """设置模型和分词器 - 使用成功的方法"""
    import sys
    import importlib.util
    
    model_path = os.path.abspath("../chatglm3-6b")
    logger.info(f"从路径加载模型: {model_path}")
    
    try:
        # 方法1: 使用importlib直接加载模块
        spec_config = importlib.util.spec_from_file_location(
            "configuration_chatglm", 
            os.path.join(model_path, "configuration_chatglm.py")
        )
        config_module = importlib.util.module_from_spec(spec_config)
        spec_config.loader.exec_module(config_module)
        
        spec_tokenizer = importlib.util.spec_from_file_location(
            "tokenization_chatglm", 
            os.path.join(model_path, "tokenization_chatglm.py")
        )
        tokenizer_module = importlib.util.module_from_spec(spec_tokenizer)
        spec_tokenizer.loader.exec_module(tokenizer_module)
        
        # 获取类
        ChatGLMConfig = config_module.ChatGLMConfig
        ChatGLMTokenizer = tokenizer_module.ChatGLMTokenizer
        
        # 加载配置
        config = ChatGLMConfig.from_pretrained(model_path)
        if not hasattr(config, 'num_hidden_layers'):
            config.num_hidden_layers = config.num_layers
            logger.info(f"修复配置: num_hidden_layers = {config.num_hidden_layers}")
        
        # 加载分词器
        tokenizer = ChatGLMTokenizer.from_pretrained(model_path)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        
        logger.info("✅ 使用importlib加载成功")
        
    except Exception as e:
        logger.info(f"importlib加载失败: {e}，使用transformers AutoModel...")
        
        # 方法2: 回退到transformers，但设置环境变量
        os.environ['HF_HUB_OFFLINE'] = '1'
        os.environ['TRANSFORMERS_OFFLINE'] = '1'
        
        from transformers import AutoTokenizer, AutoModel
        
        tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            trust_remote_code=True,
            local_files_only=True
        )
        
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        
        # 直接返回基础模型和分词器，不加载完整模型
        logger.info("✅ 使用AutoTokenizer加载成功")
        return None, tokenizer  # 返回None表示需要后续处理
    
    # 对于成功的importlib情况，我们需要手动创建一个简单的模型包装器
    # 由于modeling_chatglm.py有复杂的依赖，我们创建一个最小化的包装
    class SimpleModelWrapper:
        def __init__(self, config):
            self.config = config
            # 这里我们实际上会回退到transformers
            from transformers import AutoModel
            os.environ['HF_HUB_OFFLINE'] = '1'
            self.base_model = AutoModel.from_pretrained(
                model_path,
                trust_remote_code=True,
                torch_dtype=torch.float16,
                low_cpu_mem_usage=True,
                local_files_only=True
            )
            # 修复配置
            if not hasattr(self.base_model.config, 'num_hidden_layers'):
                self.base_model.config.num_hidden_layers = getattr(self.base_model.config, 'num_layers', 28)
        
        def __getattr__(self, name):
            return getattr(self.base_model, name)
        
        def __call__(self, *args, **kwargs):
            return self.base_model(*args, **kwargs)
    
    model = SimpleModelWrapper(config)
    logger.info("✅ 模型包装器创建成功")
    return model, tokenizer

def setup_lora(model):
    """设置LoRA"""
    # 如果是包装器，获取基础模型
    if hasattr(model, 'base_model'):
        base_model = model.base_model
    else:
        base_model = model
    
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=8,
        lora_alpha=32,
        lora_dropout=0.1,
        target_modules=["query_key_value", "dense", "dense_h_to_4h", "dense_4h_to_h"],
        bias="none"
    )
    
    model = get_peft_model(base_model, lora_config)
    
    # 安全地打印训练参数
    try:
        model.print_trainable_parameters()
    except ZeroDivisionError:
        # 手动计算和打印参数
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        all_params = sum(p.numel() for p in model.parameters())
        logger.info(f"trainable params: {trainable_params:,d} || all params: {all_params:,d}")
        if all_params > 0:
            logger.info(f"trainable%: {100 * trainable_params / all_params:.4f}")
    
    # 启用梯度检查点
    model.enable_input_require_grads()
    if hasattr(model, 'gradient_checkpointing_enable'):
        model.gradient_checkpointing_enable()
    
    return model

def train_step(model, batch, optimizer, accelerator):
    """单步训练"""
    model.train()
    
    outputs = model(
        input_ids=batch['input_ids'],
        attention_mask=batch['attention_mask'],
        labels=batch['labels']
    )
    
    loss = outputs.loss
    accelerator.backward(loss)
    
    return loss.detach()

def main():
    """主函数"""
    # 训练配置 - 热恋女生角色
    config = {
        'data_path': './data/emotion_chat_data.json',
        'output_dir': './level_5',  # 修改输出目录
        'num_epochs': 5,  # 增加训练轮数以更好地学习角色特征
        'batch_size': 2,  # 稍微增加批大小
        'gradient_accumulation_steps': 4,  # 调整梯度累积
        'learning_rate': 1e-4,  # 稍微降低学习率，更稳定
        'max_length': 256,  # 适合对话长度
        'warmup_ratio': 0.1,
        'save_steps': 100,  # 增加保存间隔
        'logging_steps': 20,
        'max_grad_norm': 1.0,
        'seed': 42
    }
    
    # 初始化Accelerator
    accelerator = Accelerator(
        gradient_accumulation_steps=config['gradient_accumulation_steps'],
        mixed_precision="fp16",
        log_with=None
    )
    
    # 设置日志
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO,
    )
    
    logger.info(accelerator.state, main_process_only=False)
    set_seed(config['seed'])
    
    # 创建输出目录
    if accelerator.is_main_process:
        os.makedirs(config['output_dir'], exist_ok=True)
    
    logger.info("🚀 开始训练热恋中女生角色助手")
    logger.info("💕 角色特征: 开心、耐心、热情、俏皮、有小情绪")
    logger.info(f"📊 训练配置: {config}")
    
    # 加载模型和分词器
    try:
        model, tokenizer = setup_model_tokenizer()
    except Exception as e:
        logger.error(f"❌ 模型加载失败: {e}")
        return
    
    # 设置LoRA
    model = setup_lora(model)
    
    # 准备数据
    dataset = StableEmotionDataset(config['data_path'], tokenizer, config['max_length'])
    
    dataloader = DataLoader(
        dataset,
        batch_size=config['batch_size'],
        shuffle=True,
        num_workers=0,  # 避免多进程问题
        pin_memory=True
    )
    
    # 设置优化器
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config['learning_rate'],
        weight_decay=0.01
    )
    
    # 计算训练步数
    num_update_steps_per_epoch = math.ceil(len(dataloader) / config['gradient_accumulation_steps'])
    max_train_steps = config['num_epochs'] * num_update_steps_per_epoch
    num_warmup_steps = int(max_train_steps * config['warmup_ratio'])
    
    # 设置学习率调度器
    lr_scheduler = get_scheduler(
        name="cosine",
        optimizer=optimizer,
        num_warmup_steps=num_warmup_steps,
        num_training_steps=max_train_steps
    )
    
    # 使用Accelerator准备
    model, optimizer, dataloader, lr_scheduler = accelerator.prepare(
        model, optimizer, dataloader, lr_scheduler
    )
    
    logger.info("***** 训练信息 *****")
    logger.info(f"  数据量: {len(dataset)}")
    logger.info(f"  训练轮数: {config['num_epochs']}")
    logger.info(f"  批大小: {config['batch_size']}")
    logger.info(f"  梯度累积: {config['gradient_accumulation_steps']}")
    logger.info(f"  有效批大小: {config['batch_size'] * config['gradient_accumulation_steps']}")
    logger.info(f"  总训练步数: {max_train_steps}")
    logger.info(f"  学习率: {config['learning_rate']}")
    
    # 开始训练
    logger.info("***** 开始训练 *****")
    
    global_step = 0
    total_loss = 0
    best_loss = float('inf')
    
    for epoch in range(config['num_epochs']):
        model.train()
        epoch_loss = 0
        
        progress_bar = tqdm(
            dataloader,
            desc=f"Epoch {epoch + 1}/{config['num_epochs']}",
            disable=not accelerator.is_local_main_process
        )
        
        for step, batch in enumerate(progress_bar):
            with accelerator.accumulate(model):
                # 前向传播和反向传播
                loss = train_step(model, batch, optimizer, accelerator)
                
                # 梯度裁剪
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(model.parameters(), config['max_grad_norm'])
                
                # 更新参数
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad()
                
                # 记录损失
                total_loss += loss.item()
                epoch_loss += loss.item()
                
                if accelerator.sync_gradients:
                    global_step += 1
                    
                    # 更新进度条
                    avg_loss = total_loss / global_step
                    progress_bar.set_postfix({
                        'loss': f'{loss.item():.4f}',
                        'avg_loss': f'{avg_loss:.4f}',
                        'lr': f'{lr_scheduler.get_last_lr()[0]:.2e}'
                    })
                    
                    # 定期日志
                    if global_step % config['logging_steps'] == 0:
                        logger.info(f"Step {global_step}: loss={loss.item():.4f}, avg_loss={avg_loss:.4f}")
                    
                    # 定期保存
                    if global_step % config['save_steps'] == 0:
                        save_checkpoint(model, tokenizer, accelerator, config, epoch, global_step)
            
            # 定期清理内存
            if step % 20 == 0:
                gc.collect()
                torch.cuda.empty_cache()
        
        # Epoch结束
        epoch_avg_loss = epoch_loss / len(dataloader)
        logger.info(f"Epoch {epoch + 1} 完成，平均损失: {epoch_avg_loss:.4f}")
        
        # 保存最佳模型
        if epoch_avg_loss < best_loss:
            best_loss = epoch_avg_loss
            save_checkpoint(model, tokenizer, accelerator, config, epoch, global_step, is_best=True)
            logger.info(f"保存最佳模型，损失: {best_loss:.4f}")
        
        # 每个epoch后清理内存
        gc.collect()
        torch.cuda.empty_cache()
    
    # 保存最终模型
    final_output_dir = Path(config['output_dir']) / "final_model"
    save_final_model(model, tokenizer, accelerator, final_output_dir)
    
    logger.info("***** 训练完成 *****")
    logger.info(f"最佳损失: {best_loss:.4f}")
    logger.info(f"最终模型保存到: {final_output_dir}")

def save_checkpoint(model, tokenizer, accelerator, config, epoch, step, is_best=False):
    """保存检查点"""
    if is_best:
        output_dir = Path(config['output_dir']) / "best_model"
    else:
        output_dir = Path(config['output_dir']) / f"checkpoint-{step}"
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 保存模型
    unwrapped_model = accelerator.unwrap_model(model)
    unwrapped_model.save_pretrained(
        output_dir,
        is_main_process=accelerator.is_main_process,
        save_function=accelerator.save
    )
    
    # 保存分词器和信息
    if accelerator.is_main_process:
        tokenizer.save_pretrained(output_dir)
        
        training_info = {
            "epoch": epoch,
            "step": step,
            "timestamp": datetime.now().isoformat(),
            "config": config
        }
        
        with open(output_dir / "training_info.json", "w", encoding="utf-8") as f:
            json.dump(training_info, f, indent=2, ensure_ascii=False)

def save_final_model(model, tokenizer, accelerator, output_dir):
    """保存最终模型"""
    output_dir.mkdir(parents=True, exist_ok=True)
    
    unwrapped_model = accelerator.unwrap_model(model)
    unwrapped_model.save_pretrained(
        output_dir,
        is_main_process=accelerator.is_main_process,
        save_function=accelerator.save
    )
    
    if accelerator.is_main_process:
        tokenizer.save_pretrained(output_dir)

if __name__ == "__main__":
    main()
