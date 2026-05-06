# -*- coding: utf-8 -*-
"""
统一配置模块（Pydantic + 环境变量版）
兼容原有 from config import XXX 的调用方式
"""

import os
from pydantic_settings import BaseSettings
from typing import Optional


class Settings(BaseSettings):
    # Milvus 向量数据库
    MILVUS_HOST: str = "61.172.179.77"
    MILVUS_PORT: str = "30030"

    # 应用配置
    APP_HOST: str = "127.0.0.1"
    APP_PORT: str = "8009"
    DATA_ROOT_PATH: str = "../tests/制度汇编（2024版）电子版定稿.pdf"

    # API 路由
    @property
    def QUESTION_API_URL(self) -> str:
        return f"http://localhost:{self.APP_PORT}/query"

    @property
    def INGEST_API_URL(self) -> str:
        return f"http://localhost:{self.APP_PORT}/ingest"

    # LLM 配置
    LLM_MODEL: str = "deepseek-r1-0528"
    LLM_API_KEY: str = "sk-fafb56d330544679aba317315d773631"
    LLM_BASE_URL: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"

    # Embedding 模型
    EMBEDDING_MODEL: str = "text-embedding-v4"
    EMBEDDING_API_KEY: str = "sk-fafb56d330544679aba317315d773631"
    EMBEDDING_BASE_URL: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"

    # 支持图片的大模型API配置
    LLM_OPENAI_MODEL: str = "qwen2.5-vl-72b-instruct"
    LLM_OPENAI_API_KEY: str = "sk-fafb56d330544679aba317315d773631"
    LLM_OPENAI_BASE_URL: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"

    # DocumentParser 配置
    PDF_IMAGE_RESOLUTION: int = 150
    MULTIMODAL_MAX_TOKENS: int = 4096
    MULTIMODAL_TEMPERATURE: float = 0.1

    # Neo4j 图数据库
    NEO4J_URI: str = "bolt://61.172.179.77:30029"
    NEO4J_USER: str = "neo4j"
    NEO4J_PASSWORD: str = "1qaz!#WSX"
    NEO4J_DATABASE: str = "neo4j"

    # PostgreSQL
    POSTGRESQL_HOST: str = "61.172.179.77"
    POSTGRESQL_PORT: str = "30040"
    POSTGRESQL_USER: str = "username"
    POSTGRESQL_PASSWORD: str = "password"
    POSTGRESQL_DATABASE: str = "DRSFS_DB"

    # LLM 重试配置
    LLM_RETRY_COUNT: int = 3
    LLM_RETRY_DELAY_MS: int = 200

    class Config:
        env_file = ".env"  # 自动加载 .env
        env_file_encoding = "utf-8"


# 全局单例
settings = Settings()

# 为了兼容旧代码，将所有配置项暴露为模块级变量
MILVUS_HOST = settings.MILVUS_HOST
MILVUS_PORT = settings.MILVUS_PORT
DATA_ROOT_PATH = settings.DATA_ROOT_PATH
APP_HOST = settings.APP_HOST
APP_PORT = settings.APP_PORT
QUESTION_API_URL = settings.QUESTION_API_URL
INGEST_API_URL = settings.INGEST_API_URL
LLM_MODEL = settings.LLM_MODEL
LLM_API_KEY = settings.LLM_API_KEY
LLM_BASE_URL = settings.LLM_BASE_URL
EMBEDDING_MODEL = settings.EMBEDDING_MODEL
EMBEDDING_API_KEY = settings.EMBEDDING_API_KEY
EMBEDDING_BASE_URL = settings.EMBEDDING_BASE_URL
LLM_OPENAI_MODEL = settings.LLM_OPENAI_MODEL
LLM_OPENAI_API_KEY = settings.LLM_OPENAI_API_KEY
LLM_OPENAI_BASE_URL = settings.LLM_OPENAI_BASE_URL
PDF_IMAGE_RESOLUTION = settings.PDF_IMAGE_RESOLUTION
MULTIMODAL_MAX_TOKENS = settings.MULTIMODAL_MAX_TOKENS
MULTIMODAL_TEMPERATURE = settings.MULTIMODAL_TEMPERATURE
NEO4J_URI = settings.NEO4J_URI
NEO4J_USER = settings.NEO4J_USER
NEO4J_PASSWORD = settings.NEO4J_PASSWORD
NEO4J_DATABASE = settings.NEO4J_DATABASE
POSTGRESQL_HOST = settings.POSTGRESQL_HOST
POSTGRESQL_PORT = settings.POSTGRESQL_PORT
POSTGRESQL_USER = settings.POSTGRESQL_USER
POSTGRESQL_PASSWORD = settings.POSTGRESQL_PASSWORD
POSTGRESQL_DATABASE = settings.POSTGRESQL_DATABASE
LLM_RETRY_COUNT = settings.LLM_RETRY_COUNT
LLM_RETRY_DELAY_MS = settings.LLM_RETRY_DELAY_MS