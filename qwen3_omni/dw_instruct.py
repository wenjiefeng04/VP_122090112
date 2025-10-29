from huggingface_hub import snapshot_download
import os

os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com' 
MODEL_NAME = "Qwen/Qwen3-Omni-30B-A3B-Instruct"
LOCAL_DIR = '/122090112/Model/Qwen/Qwen3-Omni-30B-A3B-Instruct'

print(f"开始从 {os.environ['HF_ENDPOINT']} 下载模型 {MODEL_NAME} 到 {LOCAL_DIR}...")

snapshot_download(
    repo_id=MODEL_NAME,
    local_dir=LOCAL_DIR,
    local_dir_use_symlinks=False,  # 避免符号链接，便于直接使用
    resume_download=True,          # 支持断点续传
    cache_dir="./cache",           # 可选：指定缓存目录
    revision="main",               # 指定分支
    ignore_patterns=["*.bin", "*.pt"],  # 可选：跳过某些大文件（不推荐用于完整模型）
)

print("✅ 模型下载完成！")
