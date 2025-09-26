#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ChatGLM3-6B模型下载脚本 - 解决SSL连接问题
"""

import os
import subprocess
import sys

def method1_huggingface_hub():
    """方法1: 使用huggingface_hub + 镜像"""
    print("=== 方法1: 使用huggingface_hub + 国内镜像 ===")
    try:
        # 安装huggingface_hub
        print("安装huggingface_hub...")
        subprocess.run([sys.executable, "-m", "pip", "install", "huggingface_hub", "-q"], check=True)
        
        from huggingface_hub import snapshot_download
        
        # 设置国内镜像
        os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
        
        print("开始下载ChatGLM3-6B...")
        print("使用国内镜像，速度会更快...")
        
        snapshot_download(
            repo_id="THUDM/chatglm3-6b",
            local_dir="./chatglm3-6b",
            local_dir_use_symlinks=False,
            resume_download=True
        )
        
        print("✅ 下载成功！")
        return True
        
    except Exception as e:
        print(f"❌ 方法1失败: {e}")
        return False

def method2_git_lfs():
    """方法2: 配置git使用镜像"""
    print("\n=== 方法2: 使用git + 镜像站 ===")
    try:
        # 配置git
        commands = [
            'git config --global http.sslverify false',
            'git lfs install'
        ]
        
        for cmd in commands:
            subprocess.run(cmd, shell=True, check=True)
        
        # 使用镜像站克隆
        mirror_url = "https://hf-mirror.com/THUDM/chatglm3-6b"
        clone_cmd = f'git clone {mirror_url}'
        
        print(f"执行: {clone_cmd}")
        result = subprocess.run(clone_cmd, shell=True)
        
        if result.returncode == 0:
            print("✅ Git克隆成功！")
            return True
        else:
            print("❌ Git克隆失败")
            return False
            
    except Exception as e:
        print(f"❌ 方法2失败: {e}")
        return False

def method3_manual_steps():
    """方法3: 手动下载指导"""
    print("\n=== 方法3: 手动下载步骤 ===")
    print("请按以下步骤手动下载：")
    print()
    print("1. 打开浏览器，访问: https://hf-mirror.com/THUDM/chatglm3-6b")
    print("2. 点击 Files 标签页")
    print("3. 下载以下文件到 ./chatglm3-6b/ 目录：")
    print("   - config.json")
    print("   - generation_config.json") 
    print("   - modeling_chatglm.py")
    print("   - pytorch_model.bin.index.json")
    print("   - tokenization_chatglm.py")
    print("   - tokenizer.model")
    print("   - tokenizer_config.json")
    print("   - 所有 pytorch_model-*.bin 文件 (共7个)")
    print()
    print("4. 创建目录并下载：")
    print("   mkdir chatglm3-6b")
    print("   # 将下载的文件放入此目录")

def test_model():
    """测试模型是否可用"""
    print("\n=== 测试模型 ===")
    
    model_dir = "./chatglm3-6b"
    if not os.path.exists(model_dir):
        print("❌ 模型目录不存在")
        return False
    
    try:
        print("测试模型加载...")
        from transformers import AutoTokenizer, AutoModel
        
        tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
        model = AutoModel.from_pretrained(model_dir, trust_remote_code=True)
        
        print("✅ 模型加载成功！")
        print(f"模型参数量: {model.num_parameters() / 1e9:.1f}B")
        return True
        
    except Exception as e:
        print(f"❌ 模型测试失败: {e}")
        return False

def main():
    print("🚀 ChatGLM3-6B 下载工具")
    print("解决SSL连接问题")
    print("="*50)
    
    # 检查是否已存在
    if os.path.exists("./chatglm3-6b"):
        print("✅ 发现已存在的模型目录")
        if test_model():
            print("模型可用，无需重新下载")
            return
        else:
            print("模型损坏，重新下载...")
    
    # 尝试下载方法
    success = False
    
    # 方法1: huggingface_hub + 镜像
    if method1_huggingface_hub():
        success = True
    
    # 方法2: git + 镜像  
    if not success and method2_git_lfs():
        success = True
    
    # 方法3: 手动指导
    if not success:
        method3_manual_steps()
    
    # 测试结果
    if success:
        test_model()

if __name__ == "__main__":
    main()

