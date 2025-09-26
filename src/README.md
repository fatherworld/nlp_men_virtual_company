# 情商聊天助手 LoRA 微调项目

基于 ChatGLM3-6B 模型的情商聊天助手，使用 LoRA (Low-Rank Adaptation) 技术进行高效微调。

## 项目结构

```
src/
├── train_lora.py           # LoRA微调训练脚本
├── inference.py            # 模型推理脚本
├── utils.py               # 工具函数模块
├── requirements.txt       # 依赖包列表
├── data/
│   └── emotion_chat_data.json  # 情商聊天训练数据
├── run_training.sh        # Linux/Mac训练脚本
└── run_training.bat       # Windows训练脚本
```

## 快速开始

### 1. 环境准备

```bash
# 安装依赖
pip install -r requirements.txt

# 确保已下载 ChatGLM3-6B 模型到项目根目录
# 模型应该位于 ./chatglm3-6b/ 目录下
```

### 2. 数据准备

训练数据格式示例：
```json
[
  {
    "input": "我今天工作很累，感觉压力很大",
    "output": "我能理解你现在的感受，工作压力确实会让人感到疲惫。不妨先深呼吸几次，让自己放松一下。你想聊聊具体是什么让你感到压力吗？"
  }
]
```

### 3. 开始训练

#### 方法一：使用命令行

```bash
python train_lora.py \
    --model_name_or_path ./chatglm3-6b \
    --data_path ./data/emotion_chat_data.json \
    --output_dir ./output \
    --num_train_epochs 3 \
    --per_device_train_batch_size 4 \
    --gradient_accumulation_steps 4 \
    --learning_rate 2e-4 \
    --lora_r 8 \
    --lora_alpha 32 \
    --lora_dropout 0.1
```

#### 方法二：使用脚本

Linux/Mac:
```bash
chmod +x run_training.sh
./run_training.sh
```

Windows:
```cmd
run_training.bat
```

### 4. 模型推理

#### 交互式聊天
```bash
python inference.py \
    --base_model_path ./chatglm3-6b \
    --lora_model_path ./output \
    --mode interactive
```

#### 批量测试
```bash
python inference.py \
    --base_model_path ./chatglm3-6b \
    --lora_model_path ./output \
    --mode batch \
    --test_data_path ./data/emotion_chat_data.json \
    --output_path ./test_results.json
```

## 主要参数说明

### 训练参数

- `--model_name_or_path`: 基础模型路径
- `--data_path`: 训练数据路径
- `--output_dir`: 模型输出目录
- `--num_train_epochs`: 训练轮数
- `--per_device_train_batch_size`: 每个设备的批次大小
- `--gradient_accumulation_steps`: 梯度累积步数
- `--learning_rate`: 学习率

### LoRA参数

- `--lora_r`: LoRA rank，控制参数量（推荐：4-16）
- `--lora_alpha`: LoRA alpha，控制适应强度（推荐：16-64）
- `--lora_dropout`: LoRA dropout率（推荐：0.1）
- `--lora_target_modules`: 目标模块列表

### 推理参数

- `--max_length`: 最大生成长度
- `--temperature`: 温度参数，控制随机性
- `--top_p`: Top-p采样参数

## 特性

### 🎯 情商对话能力
- 情感识别和理解
- 共情回复生成
- 心理支持和建议

### ⚡ 高效微调
- LoRA技术，显著减少训练参数
- 支持DeepSpeed加速
- 内存优化，支持消费级GPU

### 🛠️ 完整工具链
- 数据预处理和统计
- 训练监控和可视化
- 模型评估和测试

### 📊 详细日志
- 训练过程监控
- GPU内存使用统计
- 模型性能评估

## 数据集说明

项目提供了20条高质量的情商对话示例，涵盖：

- **情感支持**: 压力、焦虑、孤独等负面情绪的疏导
- **积极鼓励**: 成功、快乐等正面情绪的分享
- **人际关系**: 朋友、家人关系问题的建议
- **个人成长**: 迷茫、拖延等个人发展问题

## 训练建议

### 硬件要求
- **最低配置**: GTX 1080 Ti (11GB VRAM)
- **推荐配置**: RTX 3080/4080 (12GB+ VRAM)
- **最佳配置**: RTX 4090/A100 (24GB+ VRAM)

### 参数调优
- 小数据集: `lora_r=4-8`, `learning_rate=1e-4`
- 大数据集: `lora_r=8-16`, `learning_rate=2e-4`
- 显存不足: 减小 `batch_size` 和增大 `gradient_accumulation_steps`

### 训练监控
- 观察训练损失下降趋势
- 定期进行验证集评估
- 使用早停防止过拟合

## 常见问题

### Q: 训练时显存不足怎么办？
A: 
- 减小 `per_device_train_batch_size`
- 增大 `gradient_accumulation_steps`
- 启用 `fp16` 或 `bf16`
- 使用 `gradient_checkpointing`

### Q: 如何提高模型效果？
A:
- 增加高质量训练数据
- 调整LoRA参数 (`r`, `alpha`)
- 优化学习率和训练轮数
- 使用更好的数据预处理

### Q: 支持多GPU训练吗？
A: 支持，使用 `deepspeed` 或 `accelerate` 进行分布式训练。

## 贡献

欢迎提交Issue和Pull Request来改进项目！

## 许可证

本项目遵循 MIT 许可证。
