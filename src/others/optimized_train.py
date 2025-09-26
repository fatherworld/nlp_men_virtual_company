#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
内存优化的LoRA训练脚本
解决内存100%，GPU利用率低的问题
"""

import os
import json
import torch
import logging
import gc
from datetime import datetime

from transformers import (
    AutoTokenizer, 
    AutoModel,
    TrainingArguments,
    Trainer,
    DataCollatorForSeq2Seq
)
from datasets import Dataset
from peft import LoraConfig, get_peft_model, TaskType

# 设置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def clear_memory():
    """清理内存和GPU缓存"""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

def check_memory_usage():
    """检查内存使用情况"""
    import psutil
    
    # 系统内存
    memory = psutil.virtual_memory()
    logger.info(f"💾 系统内存: {memory.used/1024**3:.1f}GB / {memory.total/1024**3:.1f}GB ({memory.percent:.1f}%)")
    
    # GPU内存
    if torch.cuda.is_available():
        gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
        gpu_allocated = torch.cuda.memory_allocated() / 1024**3
        gpu_reserved = torch.cuda.memory_reserved() / 1024**3
        logger.info(f"🖥️  GPU内存: {gpu_allocated:.1f}GB / {gpu_memory:.1f}GB (分配: {gpu_allocated/gpu_memory*100:.1f}%, 保留: {gpu_reserved/gpu_memory*100:.1f}%)")

class MemoryEfficientDataset:
    """内存高效的数据集"""
    
    def __init__(self, data_path, tokenizer, max_length=256):
        self.tokenizer = tokenizer
        self.max_length = max_length
        
        # 只保存文件路径，不预加载数据
        self.data_path = data_path
        self._data = None
        self._processed_data = None
        
    def _load_data(self):
        """延迟加载数据"""
        if self._data is None:
            with open(self.data_path, 'r', encoding='utf-8') as f:
                self._data = json.load(f)
            logger.info(f"加载了 {len(self._data)} 条训练数据")
    
    def _preprocess_data(self):
        """预处理数据"""
        if self._processed_data is None:
            self._load_data()
            
            processed = []
            for item in self._data:
                input_text = item.get('input', '')
                output_text = item.get('output', '')
                
                # 构建对话
                full_text = f"[用户]: {input_text}\n[助手]: {output_text}"
                
                # 分词 - 立即处理，不保存原始文本
                tokens = self.tokenizer(
                    full_text,
                    max_length=self.max_length,
                    truncation=True,
                    padding='max_length',
                    return_tensors=None
                )
                
                processed.append({
                    'input_ids': tokens['input_ids'],
                    'attention_mask': tokens['attention_mask'],
                    'labels': tokens['input_ids'].copy()
                })
            
            self._processed_data = processed
            
            # 清理原始数据以节省内存
            self._data = None
            clear_memory()
            
            logger.info(f"预处理完成，共 {len(self._processed_data)} 条数据")
    
    def __len__(self):
        if self._processed_data is None:
            self._load_data()
            return len(self._data)
        return len(self._processed_data)
    
    def __getitem__(self, idx):
        if self._processed_data is None:
            self._preprocess_data()
        
        item = self._processed_data[idx]
        return {
            'input_ids': torch.tensor(item['input_ids'], dtype=torch.long),
            'attention_mask': torch.tensor(item['attention_mask'], dtype=torch.long),
            'labels': torch.tensor(item['labels'], dtype=torch.long)
        }

def main():
    """主函数"""
    # 内存优化配置
    config = {
        'model_path': '../chatglm3-6b',
        'data_path': './data/emotion_chat_data.json',
        'output_dir': './memory_optimized_output',
        'max_length': 256,  # 进一步减少长度
        'per_device_train_batch_size': 1,  # 减少batch size
        'gradient_accumulation_steps': 8,  # 增加梯度累积
        'num_train_epochs': 2,
        'learning_rate': 3e-4,
        'weight_decay': 0.01,
        'warmup_steps': 3,
        'logging_steps': 1,
        'save_steps': 10,
        'lora_r': 4,  # 减少LoRA rank
        'lora_alpha': 16,
        'lora_dropout': 0.05,
        'fp16': True,
        'dataloader_num_workers': 0,  # 避免多进程内存开销
    }
    
    logger.info("🚀 开始内存优化的LoRA微调训练...")
    
    # 初始内存检查
    check_memory_usage()
    
    # 1. 加载分词器
    logger.info("加载分词器...")
    tokenizer = AutoTokenizer.from_pretrained(
        config['model_path'],
        trust_remote_code=True,
        padding_side="left"
    )
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    clear_memory()
    
    # 2. 加载模型 - 使用更保守的设置
    logger.info("加载模型...")
    model = AutoModel.from_pretrained(
        config['model_path'],
        trust_remote_code=True,
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True,
        # 不使用device_map，让PyTorch自动管理
    )
    
    # 手动移动到GPU
    if torch.cuda.is_available():
        model = model.cuda()
    
    logger.info("模型加载后内存使用:")
    check_memory_usage()
    
    # 3. 配置LoRA - 使用最小配置
    logger.info("配置LoRA...")
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=config['lora_r'],
        lora_alpha=config['lora_alpha'],
        lora_dropout=config['lora_dropout'],
        target_modules=["query_key_value"],  # 只训练最重要的模块
        bias="none",
    )
    
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    
    clear_memory()
    
    # 4. 创建内存高效的数据集
    logger.info("创建数据集...")
    train_dataset = MemoryEfficientDataset(
        config['data_path'], 
        tokenizer, 
        config['max_length']
    )
    
    logger.info(f"训练数据集大小: {len(train_dataset)}")
    
    # 5. 训练参数 - 内存优化
    training_args = TrainingArguments(
        output_dir=config['output_dir'],
        num_train_epochs=config['num_train_epochs'],
        per_device_train_batch_size=config['per_device_train_batch_size'],
        gradient_accumulation_steps=config['gradient_accumulation_steps'],
        learning_rate=config['learning_rate'],
        weight_decay=config['weight_decay'],
        warmup_steps=config['warmup_steps'],
        logging_steps=config['logging_steps'],
        save_steps=config['save_steps'],
        save_total_limit=1,  # 只保留最新的检查点
        fp16=config['fp16'],
        dataloader_num_workers=config['dataloader_num_workers'],
        dataloader_pin_memory=False,  # 关闭pin_memory节省内存
        remove_unused_columns=False,
        report_to=[],
        seed=42,
        # 内存优化选项
        gradient_checkpointing=True,  # 启用梯度检查点
        optim="adamw_torch",
        lr_scheduler_type="linear",
        save_safetensors=True,
        # 禁用一些内存消耗大的功能
        eval_strategy="no",
        save_strategy="steps",
        logging_strategy="steps",
        # 数据加载器优化
        dataloader_drop_last=True,
        skip_memory_metrics=True,  # 跳过内存指标计算
    )
    
    # 6. 数据整理器
    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=model,
        label_pad_token_id=-100,
        pad_to_multiple_of=None,  # 不强制对齐
        return_tensors="pt"
    )
    
    # 7. 创建训练器
    logger.info("创建训练器...")
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        processing_class=tokenizer,
        data_collator=data_collator,
    )
    
    # 8. 开始训练
    logger.info("开始训练...")
    logger.info("训练前内存使用:")
    check_memory_usage()
    
    start_time = datetime.now()
    
    try:
        # 清理内存
        clear_memory()
        
        # 训练
        train_result = trainer.train()
        
        end_time = datetime.now()
        training_time = end_time - start_time
        
        # 保存模型
        trainer.save_model()
        
        # 结果
        metrics = train_result.metrics
        logger.info("🎉 训练完成!")
        logger.info(f"⏱️  训练时间: {training_time}")
        logger.info(f"📊 最终loss: {metrics.get('train_loss', 'N/A'):.4f}")
        logger.info(f"💾 模型已保存到: {config['output_dir']}")
        
        # 最终内存使用
        logger.info("训练完成后内存使用:")
        check_memory_usage()
        
    except Exception as e:
        logger.error(f"❌ 训练过程中出错: {e}")
        import traceback
        traceback.print_exc()
        
        # 错误时也检查内存使用
        logger.info("出错时内存使用:")
        check_memory_usage()

if __name__ == "__main__":
    main()
