# CUDA环境配置和DeepSpeed安装指南

## 问题诊断
您遇到的错误是因为系统没有正确配置CUDA环境，DeepSpeed需要CUDA支持来编译CUDA操作。

## 解决方案

### 方案一：完整CUDA安装 (推荐有GPU的情况)

#### 1. 检查GPU信息
```bash
# 检查是否有NVIDIA GPU
nvidia-smi
```

#### 2. 安装CUDA Toolkit
1. 访问 [NVIDIA CUDA官网](https://developer.nvidia.com/cuda-downloads)
2. 选择Windows x86_64平台
3. 下载CUDA Toolkit 11.8 (推荐版本)
4. 运行安装程序，选择"自定义安装"
5. 确保选中以下组件：
   - CUDA Toolkit
   - CUDA Visual Studio Integration
   - CUDA Documentation

#### 3. 设置环境变量
安装完成后，添加以下环境变量：
```
CUDA_HOME = C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.8
CUDA_PATH = C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.8
```

添加到PATH：
```
C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.8\bin
C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.8\libnvvp
```

#### 4. 验证CUDA安装
```bash
nvcc --version
```

### 方案二：轻量级安装 (如果只是开发测试)

#### 1. 安装预编译的DeepSpeed
```bash
# 先安装wandb (不需要CUDA)
pip install wandb

# 安装预编译的DeepSpeed (如果可用)
pip install deepspeed --no-build-isolation
```

#### 2. 如果上面失败，使用CPU版本
```bash
# 安装CPU版本的DeepSpeed
pip install deepspeed --no-cuda-ext
```

### 方案三：跳过DeepSpeed (最简单)

如果您暂时不需要分布式训练，可以先跳过DeepSpeed：

```bash
# 只安装必要的包
pip install wandb
pip install accelerate
pip install peft
```

稍后需要分布式训练时再安装DeepSpeed。

### 方案四：使用conda安装 (推荐)

```bash
# 使用conda安装CUDA相关包
conda install pytorch torchvision torchaudio pytorch-cuda=11.8 -c pytorch -c nvidia
conda install -c conda-forge accelerate
pip install wandb peft

# 然后尝试安装DeepSpeed
pip install deepspeed
```

## 验证安装

### 1. 测试PyTorch CUDA支持
```python
import torch
print(f"PyTorch版本: {torch.__version__}")
print(f"CUDA是否可用: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"CUDA版本: {torch.version.cuda}")
    print(f"GPU数量: {torch.cuda.device_count()}")
    print(f"当前GPU: {torch.cuda.get_device_name(0)}")
```

### 2. 测试DeepSpeed
```python
try:
    import deepspeed
    print(f"DeepSpeed版本: {deepspeed.__version__}")
    print("DeepSpeed安装成功!")
except ImportError as e:
    print(f"DeepSpeed安装失败: {e}")
```

### 3. 测试其他包
```python
import wandb
import accelerate
import peft
print("所有包安装成功!")
```

## 常见问题解决

### 问题1: CUDA版本不匹配
```bash
# 检查CUDA版本
nvcc --version
nvidia-smi

# 确保PyTorch CUDA版本匹配
pip uninstall torch torchvision torchaudio
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

### 问题2: Visual Studio缺失
如果遇到编译错误，需要安装Visual Studio Build Tools：
1. 下载 [Visual Studio Build Tools](https://visualstudio.microsoft.com/downloads/#build-tools-for-visual-studio-2019)
2. 安装时选择"C++ build tools"工作负载

### 问题3: 内存不足
```bash
# 如果编译时内存不足，可以限制并行编译
set MAX_JOBS=1
pip install deepspeed
```

## 推荐的安装顺序

```bash
# 1. 创建新环境
conda create -n emotion_ai python=3.9
conda activate emotion_ai

# 2. 安装PyTorch (CUDA版本)
conda install pytorch torchvision torchaudio pytorch-cuda=11.8 -c pytorch -c nvidia

# 3. 安装基础包
pip install transformers datasets

# 4. 安装训练相关包
pip install accelerate peft wandb

# 5. 最后安装DeepSpeed (可选)
pip install deepspeed
```

## 如果仍然有问题

如果以上方案都不行，可以：

1. **使用Docker**: 使用预配置的CUDA Docker镜像
2. **云服务器**: 使用阿里云/腾讯云的GPU实例，环境已预配置
3. **Colab**: 使用Google Colab进行开发和测试

## Docker方案 (备选)
```dockerfile
# 使用官方CUDA镜像
FROM nvidia/cuda:11.8-devel-ubuntu20.04

RUN apt-get update && apt-get install -y python3 python3-pip
RUN pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
RUN pip3 install deepspeed wandb transformers accelerate peft
```

选择最适合您当前环境的方案即可！

