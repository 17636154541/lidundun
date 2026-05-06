import os
import json
import time
import requests
import openai
from typing import Dict, Any, Union, List
from pydantic import ValidationError
from loguru import logger
from threading import Semaphore

from models.schemas import VectorEnrichmentRule, GraphEnrichmentRule
from config import (
    LLM_MODEL, LLM_API_KEY, LLM_BASE_URL,
    EMBEDDING_MODEL, EMBEDDING_API_KEY, EMBEDDING_BASE_URL,
    LLM_RETRY_COUNT, LLM_RETRY_DELAY_MS
)

class LLMProcessor:
    """
    大语言模型处理器
    """

    def __init__(self, rule: Union[VectorEnrichmentRule, GraphEnrichmentRule],
                 model:str=LLM_MODEL,api_key: str = LLM_API_KEY, base_url: str = LLM_BASE_URL):
        """
        使用特定的富化规则初始化LLM处理器
        """
        self.rule = rule
        self.api_key = api_key
        self.base_url = base_url
        self.model = model # 默认模型，规则中可以覆盖
        
    def _call_llm_api(self, messages: list, max_tokens: int = 4096) -> str:
        """
        调用大模型API，使用官方openai库并增加了重试机制。
        """
        # 在方法内部初始化客户端，确保每次调用都使用最新的配置
        client = openai.OpenAI(api_key=self.api_key, base_url=self.base_url)
        llm_timeout = float(os.getenv("LLM_TIMEOUT", "60"))
        llm_concurrency = int(os.getenv("LLM_CONCURRENCY", "3"))
        sem = getattr(self, "_llm_sem", None)
        if sem is None or not isinstance(sem, Semaphore) or sem._value != llm_concurrency:
            sem = Semaphore(llm_concurrency)
            self._llm_sem = sem
        for attempt in range(LLM_RETRY_COUNT):
            try:
                logger.info(f"发送API请求 (第 {attempt + 1} 次): 模型={self.model}")
                sem.acquire()
                try:
                    response = client.chat.completions.create(
                        model=self.model,
                        messages=messages,
                        temperature=0.1,
                        max_tokens=max_tokens,
                        timeout=llm_timeout
                    )
                finally:
                    sem.release()
                
                content = response.choices[0].message.content
                logger.debug(f"API响应内容: {content}")

                if "没有访问模型" in content or "权限" in content:
                    logger.warning(f"检测到权限错误响应: {content}")
                    return content
                
                content = content.replace("``", "").replace("plaintext", "")
                return content

            except (openai.APIConnectionError, openai.APITimeoutError, openai.RateLimitError, openai.APIStatusError) as e:
                logger.warning(f"调用LLM API时发生可重试错误: {e}")
                if attempt < LLM_RETRY_COUNT - 1:
                    # 指数退避策略
                    delay = (LLM_RETRY_DELAY_MS / 1000) * (2 ** attempt)
                    logger.info(f"等待 {delay:.2f} 秒后重试...")
                    time.sleep(delay)
                else:
                    logger.error("已达到最大重试次数，LLM调用失败。")
                    return ""
            except Exception as e:
                logger.error(f"处理LLM响应时出错: {e}", exc_info=True)
                return ""

        return ""

    def get_embedding(self, text: str) -> List[float]:
        """
        获取给定文本的 embedding，使用官方openai库并增加了重试机制
        """
        embedding_client = openai.OpenAI(api_key=EMBEDDING_API_KEY, base_url=EMBEDDING_BASE_URL)
        emb_timeout = float(os.getenv("EMB_TIMEOUT", "30"))
        llm_concurrency = int(os.getenv("LLM_CONCURRENCY", "3"))
        sem = getattr(self, "_emb_sem", None)
        if sem is None or not isinstance(sem, Semaphore) or sem._value != llm_concurrency:
            sem = Semaphore(llm_concurrency)
            self._emb_sem = sem
        
        for attempt in range(LLM_RETRY_COUNT):
            try:
                logger.info(f"发送嵌入API请求 (第 {attempt + 1} 次): 模型={EMBEDDING_MODEL}")
                sem.acquire()
                try:
                    response = embedding_client.embeddings.create(
                        model=EMBEDDING_MODEL,
                        input=text,
                        timeout=emb_timeout
                    )
                finally:
                    sem.release()
                
                embedding = response.data[0].embedding
                if embedding:
                    return embedding
                else:
                    raise Exception("嵌入API未返回有效向量")

            except (openai.APIConnectionError, openai.APITimeoutError, openai.RateLimitError, openai.APIStatusError) as e:
                logger.warning(f"调用嵌入API时发生可重试错误: {e}")
                if attempt < LLM_RETRY_COUNT - 1:
                    delay = (LLM_RETRY_DELAY_MS / 1000) * (2 ** attempt)
                    logger.info(f"等待 {delay:.2f} 秒后重试...")
                    time.sleep(delay)
                else:
                    if isinstance(e, openai.APITimeoutError):
                        logger.error("嵌入API超时达到最大重试次数，执行降级返回零向量以继续线程。")
                        return [0.0] * 1024
                    logger.error("已达到最大重试次数，嵌入向量生成失败。")
                    raise
            except Exception as e:
                logger.error(f"处理嵌入API响应时出错: {e}", exc_info=True)
                raise

        raise Exception("嵌入向量生成在所有重试后仍然失败")

    # 保留_call_volces_api方法以保持向后兼容性
    def _call_volces_api(self, messages: list) -> str:
        """
        调用大模型API（兼容旧版本的方法名）
        """
        return self._call_llm_api(messages)

    def _validate_output(self, data: Dict[str, Any]) -> None:
        """
        验证LLM输出是否符合预期模式
        提供容错处理，当缺少字段时自动添加默认值
        
        Args:
            data: LLM输出的数据
            
        Raises:
            ValueError: 当输出不符合预期模式且无法自动修复时抛出
        """
        # 检查输出是否包含模式中的所有键
        for key, expected_type in self.rule.output_schema.items():
            if key not in data:
                logger.warning(f"输出缺少字段 {key}，将添加默认值")
                # 根据类型添加默认值
                if expected_type == "array":
                    data[key] = []
                elif expected_type == "string":
                    data[key] = ""
                elif expected_type == "object":
                    data[key] = {}
                else:
                    data[key] = None
            else:
                # 检查类型是否匹配，如果不匹配则尝试转换
                actual_value = data[key]
                if expected_type == "array" and not isinstance(actual_value, list):
                    logger.warning(f"字段 {key} 类型不匹配，期望数组，实际是 {type(actual_value)}，将尝试转换")
                    try:
                        # 尝试将非列表类型转换为列表
                        data[key] = [actual_value]
                    except Exception:
                        data[key] = []
                elif expected_type == "string" and not isinstance(actual_value, str):
                    logger.warning(f"字段 {key} 类型不匹配，期望字符串，实际是 {type(actual_value)}，将尝试转换")
                    try:
                        # 尝试将非字符串类型转换为字符串
                        data[key] = str(actual_value)
                    except Exception:
                        data[key] = ""

    def process(self, chunk_content: str) -> Dict[str, Any]:
        """
        使用配置的LLM提示词和模式处理单个文本分片
        
        处理流程：
        1. 构建完整的提示词，包含模式定义
        2. 调用LLM API获取响应
        3. 解析JSON响应
        4. 验证输出数据是否符合预期模式
        
        Args:
            chunk_content: 需要处理的文本分片内容

        Returns:
            包含LLM提取的结构化数据的字典
            
        Raises:
            ValueError: 当LLM响应不是有效JSON或不匹配模式时抛出
        """
        
        # 构建完整的提示词，包含模式定义
        # 这样设计确保LLM能够理解期望的输出格式
        full_prompt = f"""
        {self.rule.prompt}

        需要处理的文本是：
        ---
        {chunk_content}
        ---

        请用中文返回一个单一的、有效的JSON对象，严格遵守下面的模式。不要包含任何解释性文本或Markdown格式。

        JSON Schema:
        ```json
        {json.dumps(self.rule.output_schema, indent=2)}
        ```
        """

        try:
            messages = [
                # 系统消息：定义AI助手的角色和行为
                {"role": "system", "content": "You are a highly intelligent assistant that processes text and returns structured JSON data according to a specified schema."},
                # 用户消息：包含具体的处理任务和文本内容
                {"role": "user", "content": full_prompt}
            ]
            
            # 调用大语言模型API
            response_content = self._call_llm_api(messages)

            logger.debug(f"提示词响应: {response_content}")
            # 健壮的响应处理
            if not response_content or not response_content.strip():
                return {key: [] if schema_type == "array" else "" for key, schema_type in self.rule.output_schema.items()}
            
            # 检查是否有访问权限错误
            if "没有访问模型" in response_content or "权限" in response_content:
                logger.warning(f"检测到权限错误消息，跳过JSON解析")
                # 返回一个默认的空数据结构，避免后续处理失败
                default_data = {key: [] if schema_type == "array" else "" for key, schema_type in self.rule.output_schema.items()}
                logger.warning(f"使用默认数据结构: {default_data}")
                return default_data

            # 清理响应内容，移除可能的Markdown代码块标记和其他干扰字符
            
            # 处理多种可能的代码块格式
            
            # 1. 处理 ```json 和 ``` 代码块标记
            if response_content.startswith('```json') and '```' in response_content[7:]:
                start_idx = 7  # len('```json')
                end_idx = response_content.find('```', start_idx)
                if end_idx != -1:
                    response_content = response_content[start_idx:end_idx].strip()
            # 2. 处理只有 ``` 的代码块标记
            elif response_content.startswith('```') and '```' in response_content[3:]:
                start_idx = 3  # len('```')
                end_idx = response_content.find('```', start_idx)
                if end_idx != -1:
                    response_content = response_content[start_idx:end_idx].strip()
            # 3. 处理 `json 和 ` 代码块标记（单引号）
            elif response_content.startswith('`json') and '`' in response_content[5:]:
                start_idx = 5  # len('`json')
                end_idx = response_content.find('`', start_idx)
                if end_idx != -1:
                    response_content = response_content[start_idx:end_idx].strip()
            # 4. 处理只有 ` 的代码块标记（单引号）
            elif response_content.startswith('`') and '`' in response_content[1:]:
                start_idx = 1  # len('`')
                end_idx = response_content.find('`', start_idx)
                if end_idx != -1:
                    response_content = response_content[start_idx:end_idx].strip()
            
            # 5. 移除可能的转义字符和其他干扰
            response_content = response_content.strip()


            try:
                if not response_content or not response_content.strip():
                    logger.warning("尝试解析空响应内容，返回默认数据结构。")
                    return {key: [] if schema_type == "array" else "" for key, schema_type in self.rule.output_schema.items()}
                
                extracted_data = json.loads(response_content)
                self._validate_output(extracted_data)
                return extracted_data
                
            except json.JSONDecodeError as e:
                logger.error(f"LLM响应JSON解析错误: {e}. 原始响应: {response_content}", exc_info=True)
                logger.warning("尝试恢复失败，返回默认数据结构。")
                return {key: [] if schema_type == "array" else "" for key, schema_type in self.rule.output_schema.items()}
            except Exception as e:
                logger.error(f"LLM处理过程中发生意外错误: {e}", exc_info=True)
                raise
        
        except Exception as e:
            logger.error(f"处理文本时发生意外错误: {e}", exc_info=True)
            return {key: [] if schema_type == "array" else "" for key, schema_type in self.rule.output_schema.items()}
