"""Legacy-compatible runtime configuration for SECSA.

Secrets must come from environment variables. Keep this module importable for
older call sites that still read KG_CONFIG directly.
"""

import os

from secsa.env import load_project_env
from secsa.paths import (
    DEFAULT_DBE_GRAPH_PATH,
    DEFAULT_EMBEDDING_CACHE_DIR,
    DEFAULT_LEGACY_PHYSICS_DATA_PATH,
)


load_project_env()


def _env(*keys: str, default: str = "") -> str:
    for key in keys:
        value = os.environ.get(key)
        if value:
            return value
    return default


def _env_float(*keys: str, default: float) -> float:
    value = _env(*keys, default=str(default))
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _env_int(*keys: str, default: int) -> int:
    value = _env(*keys, default=str(default))
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


KG_CONFIG = {
    # === 基础设施 ===
    "llm_provider": _env("SECSA_LLM_PROVIDER", default="deepseek"),
    "llm_model": _env("SECSA_LLM_MODEL", "DEEPSEEK_MODEL", default="deepseek-v4-flash"),
    "llm_api_key": _env("SECSA_LLM_API_KEY", "SECSA_DEEPSEEK_API_KEY", "DEEPSEEK_API_KEY"),
    "llm_temperature": _env_float("SECSA_LLM_TEMPERATURE", default=0.3),
    "llm_reasoning_effort": _env("SECSA_LLM_REASONING_EFFORT", "DEEPSEEK_REASONING_EFFORT"),
    "llm_thinking": _env("SECSA_LLM_THINKING", "DEEPSEEK_THINKING"),
    "llm_timeout_seconds": _env_float("SECSA_LLM_TIMEOUT_SECONDS", "DEEPSEEK_TIMEOUT_SECONDS", default=60.0),
    "llm_max_retries": _env_int("SECSA_LLM_MAX_RETRIES", "DEEPSEEK_MAX_RETRIES", default=1),
    "deepseek_api_key": _env("SECSA_DEEPSEEK_API_KEY", "DEEPSEEK_API_KEY"),
    "base_url": _env("SECSA_LLM_BASE_URL", "DEEPSEEK_BASE_URL", default="https://api.deepseek.com"),
    "embedding_model": _env("SECSA_EMBEDDING_MODEL", default="all-MiniLM-L6-v2"),
    "cache_dir": _env("SECSA_CACHE_DIR", default=DEFAULT_EMBEDDING_CACHE_DIR),
    
    # === 数据路径 ===
    "data_file": _env("SECSA_PHYSICS_DATA_PATH", default=DEFAULT_LEGACY_PHYSICS_DATA_PATH),
    "output_file": _env("SECSA_GRAPH_OUTPUT", default=DEFAULT_DBE_GRAPH_PATH),
    
    # === 构建参数 ===
    "l1_cluster_threshold": 0.55,
    "min_cluster_size": 1,         # 改为1，确保每道题都能找到归宿
    "l0_l1_mapping_threshold": 0.40,
    
    # === Agent 初始状态 ===
    # 注意：现在这些值将根据 score 动态计算，而不是写死
    "base_mastery_correct": 0.8,   # 答对时的初始掌握度
    "base_mastery_wrong": 0.1      # 答错时的初始掌握度
}
