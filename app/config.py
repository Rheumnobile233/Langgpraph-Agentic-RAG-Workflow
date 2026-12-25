import os
from pathlib import Path
from dotenv import load_dotenv

# 用绝对路径找项目根目录的 .env，避免在别的目录运行 start.py 时读不到
ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env", encoding="utf-8")

def require_env(name: str) -> str:
    value = os.getenv(name)
    if not value:
        raise RuntimeError(f"缺少环境变量 {name}，请在 {ROOT / '.env'} 中设置")
    return value

DEEPSEEK_API_KEY = require_env("DEEPSEEK_API_KEY")
DEEPSEEK_BASE_URL = os.getenv("DEEPSEEK_BASE_URL") or "https://api.deepseek.com"
DEEPSEEK_MODEL = os.getenv("DEEPSEEK_MODEL") or "deepseek-chat"

EMBEDDING_API_KEY = os.getenv("EMBEDDING_API_KEY") or ""
EMBEDDING_BASE_URL = os.getenv("EMBEDDING_BASE_URL") or "https://api.siliconflow.cn/v1"
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL") or "BAAI/bge-m3"
