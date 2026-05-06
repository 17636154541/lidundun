import time
import uuid
from contextvars import ContextVar
from functools import wraps

# Import the loguru logger. It's pre-configured and ready to use.
# We will configure it centrally in the application's entry point (api/main.py).
from loguru import logger

# Context variable for storing the trace ID remains the same.
# Loguru integrates with contextvars seamlessly.
trace_id_var: ContextVar[str] = ContextVar('trace_id', default=None)

# The custom filter is no longer needed. Loguru handles this with a "patcher".

# The setup function is no longer needed here. It's now centralized in main.py.

class CLog:
    """
    A context manager for structured, detailed logging of processing stages, now using Loguru.
    It automatically logs the start, end, duration, and outcome of a code block.
    """
    def __init__(self, stage_name: str, item_count: int = 0, content_overview: str = ""):
        self.stage_name = stage_name
        self.item_count = item_count
        self.content_overview = content_overview
        self.start_time = None
        self.end_time = None

    def __enter__(self):
        self.start_time = time.time()
        log_message = f"[{self.stage_name}] 开始执行"
        if self.content_overview:
            log_message += f" | 内容: {self.content_overview}"
        if self.item_count:
            log_message += f" | 数量: {self.item_count}"
        logger.info(log_message)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.end_time = time.time()
        duration = self.end_time - self.start_time
        
        if exc_type:
            # Loguru automatically captures exception info when exc_info=True
            logger.opt(exception=True).error(
                f"[{self.stage_name}] 执行失败 | 耗时: {duration:.4f}秒 | 错误: {exc_val}"
            )
        else:
            log_message = f"[{self.stage_name}] 执行完成 | 耗时: {duration:.4f}秒"
            logger.info(log_message)

def generate_trace_id():
    """Generates a new unique trace ID."""
    return str(uuid.uuid4())
