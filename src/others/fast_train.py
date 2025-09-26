#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
优化的快速LoRA训练脚本
解决GPU利用率低的问题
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
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling
)
from datasets import Dataset
from peft import LoraConfig, get_peft_model, TaskType

# 设置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def load_and_preprocess_data(data_path, tokenizer, max_length=512):
    """加载并预处理数据"""
    with open(data_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    logger.info(f"加载了 {len(data)} 条训练数据")
    
    def preprocess_function(examples):
        # 构建对话文本
        texts = []
        for i in range(len(examples['input'])):
            input_text = examples['input'][i]
            output_text = examples['output'][i]
            full_text = f"[用户]: {input_text}\n[助手]: {output_text}"
            texts.append(full_text)
        
        # 批量分词
        model_inputs = tokenizer(
            texts,
            max_length=max_length,
            truncation=True,
            padding='max_length',  # 统一padding到最大长度
            return_tensors=None
        )
        
        # 设置labels，确保与input_ids长度一致
        model_inputs["labels"] = [ids.copy() for ids in model_inputs["input_ids"]]
        
        return model_inputs
    
    # 转换为Dataset格式
    dataset = Dataset.from_list(data)
    
    # 应用预处理
    processed_dataset = dataset.map(
        preprocess_function,
        batched=True,
        remove_columns=dataset.column_names,
        desc="预处理数据",
        num_proc=1  # 单进程避免多进程开销
    )
    
    return processed_dataset

def main():
    """主函数"""
    # 优化的配置参数
    config = {
        'model_path': '../chatglm3-6b',
        'data_path': './data/emotion_chat_data.json',
        'output_dir': './fast_output',
        'max_length': 384,  # 减少长度提高速度
        'per_device_train_batch_size': 4,  # 增加batch size
        'gradient_accumulation_steps': 2,
        'num_train_epochs': 2,
        'learning_rate': 3e-4,
        'weight_decay': 0.01,
        'warmup_steps': 5,
        'logging_steps': 2,
        'save_steps': 20,
        'lora_r': 8,
        'lora_alpha': 32,
        'lora_dropout': 0.05,
        'fp16': True,  # 启用混合精度
        'dataloader_num_workers': 0,  # 设为0避免多进程开销
        'dataloader_pin_memory': True,
    }
    
    logger.info("🚀 开始优化的LoRA微调训练...")
    
    # 检查GPU
    if torch.cuda.is_available():
        logger.info(f"使用GPU: {torch.cuda.get_device_name(0)}")
        logger.info(f"GPU内存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    else:
        logger.warning("未检测到GPU，将使用CPU训练")
    
    # 1. 加载分词器
    logger.info("加载分词器...")
    tokenizer = AutoTokenizer.from_pretrained(
        config['model_path'],
        trust_remote_code=True,
        padding_side="left"
    )
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # 2. 加载模型
    logger.info("加载模型...")
    model = AutoModel.from_pretrained(
        config['model_path'],
        trust_remote_code=True,
        torch_dtype=torch.float16 if config['fp16'] else torch.float32,
        low_cpu_mem_usage=True
    )
    
    # 3. 配置LoRA - 使用更激进的配置
    logger.info("配置LoRA...")
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=config['lora_r'],
        lora_alpha=config['lora_alpha'],
        lora_dropout=config['lora_dropout'],
        target_modules=["query_key_value", "dense"],  # 减少目标模块
        bias="none",
        modules_to_save=None,
    )
    
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    
    # 4. 加载和预处理数据
    logger.info("加载和预处理数据...")
    train_dataset = load_and_preprocess_data(
        config['data_path'], 
        tokenizer, 
        config['max_length']
    )
    
    logger.info(f"训练数据集大小: {len(train_dataset)}")
    
    # 5. 设置训练参数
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
        save_total_limit=2,
        fp16=config['fp16'],
        bf16=False,
        dataloader_num_workers=config['dataloader_num_workers'],
        dataloader_pin_memory=config['dataloader_pin_memory'],
        remove_unused_columns=False,
        report_to=[],
        seed=42,
        # 优化选项
        gradient_checkpointing=False,  # 关闭梯度检查点节省时间
        optim="adamw_torch",  # 使用torch原生优化器
        lr_scheduler_type="cosine",
        save_safetensors=True,
        # 性能优化
        torch_compile=False,  # 避免编译开销
        tf32=True if torch.cuda.is_available() else False,  # 启用TF32
    )
    
    # 6. 数据整理器 - 使用更简单的collator
    from transformers import DataCollatorForSeq2Seq
    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=model,
        label_pad_token_id=-100,
        pad_to_multiple_of=8 if config['fp16'] else None,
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
    start_time = datetime.now()
    
    try:
        # 清理GPU缓存
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        train_result = trainer.train()
        
        end_time = datetime.now()
        training_time = end_time - start_time
        
        # 保存模型
        trainer.save_model()
        
        # 打印训练结果
        metrics = train_result.metrics
        logger.info("🎉 训练完成!")
        logger.info(f"⏱️  训练时间: {training_time}")
        logger.info(f"📊 最终loss: {metrics.get('train_loss', 'N/A'):.4f}")
        logger.info(f"💾 模型已保存到: {config['output_dir']}")
        
        # 显示GPU内存使用情况
        if torch.cuda.is_available():
            memory_allocated = torch.cuda.memory_allocated() / 1024**3
            memory_reserved = torch.cuda.memory_reserved() / 1024**3
            logger.info(f"🖥️  GPU内存使用: {memory_allocated:.2f} GB / {memory_reserved:.2f} GB")
        
    except Exception as e:
        logger.error(f"❌ 训练过程中出错: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
