# Accelerate+LoRA训练脚本使用指南

## 特性

✅ **高效GPU利用**: 使用Accelerate优化GPU资源使用  
✅ **稳定训练**: 内存管理和错误处理，支持大数据量训练  
✅ **LoRA微调**: 高效的参数微调技术  
✅ **梯度累积**: 支持大批次训练  
✅ **混合精度**: FP16加速训练  
✅ **检查点恢复**: 支持中断后恢复训练  
✅ **自动保存**: 定期保存最佳模型  

## 快速开始

### 1. 环境准备

```bash
# 确保已激活emotion_ai环境
conda activate emotion_ai

# 安装accelerate（如果未安装）
pip install accelerate
```

### 2. 运行训练

**方法一：使用启动脚本（推荐）**
```bash
python run_accelerate_train.py
```

**方法二：直接运行训练脚本**
```bash
python accelerate_lora_train.py \
    --model_name_or_path ../chatglm3-6b \
    --data_path ./data/emotion_chat_data.json \
    --output_dir ./accelerate_lora_output \
    --num_train_epochs 3 \
    --per_device_train_batch_size 2 \
    --gradient_accumulation_steps 4 \
    --learning_rate 2e-4 \
    --lora_r 8 \
    --lora_alpha 32 \
    --max_length 512 \
    --fp16
```

**方法三：使用Accelerate命令（高级）**
```bash
# 首次使用需要配置
accelerate config

# 启动训练
accelerate launch accelerate_lora_train.py \
    --model_name_or_path ../chatglm3-6b \
    --data_path ./data/emotion_chat_data.json \
    --num_train_epochs 3 \
    --fp16
```

## 参数说明

### 核心参数
- `--model_name_or_path`: 基础模型路径（默认: ../chatglm3-6b）
- `--data_path`: 训练数据路径（默认: ./data/emotion_chat_data.json）
- `--output_dir`: 输出目录（默认: ./accelerate_lora_output）

### 训练参数
- `--num_train_epochs`: 训练轮数（默认: 3）
- `--per_device_train_batch_size`: 每设备批大小（默认: 2）
- `--gradient_accumulation_steps`: 梯度累积步数（默认: 4）
- `--learning_rate`: 学习率（默认: 2e-4）
- `--max_length`: 最大序列长度（默认: 512）

### LoRA参数
- `--lora_r`: LoRA rank（默认: 8）
- `--lora_alpha`: LoRA alpha（默认: 32）
- `--lora_dropout`: LoRA dropout（默认: 0.1）

### 优化参数
- `--fp16`: 启用FP16混合精度
- `--gradient_checkpointing`: 启用梯度检查点（默认: True）
- `--max_grad_norm`: 梯度裁剪阈值（默认: 1.0）

## 性能优化建议

### GPU内存优化
1. **减少批大小**: 如果显存不足，降低`per_device_train_batch_size`
2. **增加梯度累积**: 相应增加`gradient_accumulation_steps`保持有效批大小
3. **启用梯度检查点**: 用计算时间换内存空间
4. **使用FP16**: 减少一半内存占用

### 训练稳定性
1. **梯度裁剪**: 防止梯度爆炸
2. **学习率调度**: 使用余弦退火等策略
3. **定期保存**: 防止训练中断丢失进度
4. **内存清理**: 定期清理GPU缓存

## 监控训练

### 实时监控
训练过程中会显示：
- 当前epoch和step
- 实时loss值
- 平均loss
- 学习率变化
- GPU内存使用

### 检查点
训练会自动保存：
- `checkpoint-{step}/`: 定期检查点
- `final_model/`: 最终模型
- `training_info.json`: 训练信息

### 恢复训练
```bash
python accelerate_lora_train.py \
    --resume_from_checkpoint ./accelerate_lora_output/checkpoint-1000 \
    [其他参数...]
```

## 常见问题

### Q: 显存不足怎么办？
A: 
- 减少`per_device_train_batch_size`到1
- 增加`gradient_accumulation_steps`到8或16
- 减少`max_length`到256或384
- 确保启用`--fp16`

### Q: 训练速度慢怎么办？
A:
- 增加`per_device_train_batch_size`（如果显存允许）
- 减少`gradient_accumulation_steps`
- 增加`dataloader_num_workers`
- 确保启用`--fp16`

### Q: 如何调整LoRA参数？
A:
- 增加`lora_r`提高模型容量（但增加训练时间）
- 调整`lora_alpha`控制LoRA的影响强度
- 通常`lora_alpha = 2 * lora_r`效果较好

### Q: 训练中断了怎么办？
A:
- 使用`--resume_from_checkpoint`恢复最近的检查点
- 检查点目录在`output_dir`中

## 输出文件

训练完成后，输出目录包含：
```
accelerate_lora_output/
├── checkpoint-500/          # 中间检查点
├── checkpoint-1000/
├── final_model/             # 最终模型
│   ├── adapter_config.json
│   ├── adapter_model.safetensors
│   ├── tokenizer.json
│   └── training_info.json
└── runs/                    # 训练日志（如果启用tensorboard）
```

## 使用训练后的模型

```python
from transformers import AutoTokenizer, AutoModel
from peft import PeftModel

# 加载基础模型和分词器
tokenizer = AutoTokenizer.from_pretrained("../chatglm3-6b", trust_remote_code=True)
model = AutoModel.from_pretrained("../chatglm3-6b", trust_remote_code=True, torch_dtype=torch.float16)

# 加载LoRA模型
model = PeftModel.from_pretrained(model, "./accelerate_lora_output/final_model")
model = model.merge_and_unload()

# 使用local_chat.py测试
python local_chat.py
```

## 高级配置

### 多GPU训练
```bash
# 配置多GPU
accelerate config

# 启动多GPU训练
accelerate launch --multi_gpu accelerate_lora_train.py [参数...]
```

### 自定义数据格式
修改`EmotionChatDataset`类以支持不同的数据格式：
```python
# 在accelerate_lora_train.py中修改_preprocess_data方法
def _preprocess_data(self):
    # 自定义数据处理逻辑
    pass
```

### 集成WandB监控
```bash
python accelerate_lora_train.py --report_to wandb [其他参数...]
```
