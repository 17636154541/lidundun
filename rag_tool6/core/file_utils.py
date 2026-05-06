#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
文件工具模块

本模块提供文件处理相关的工具函数，包括:
1. 从MinIO获取文件内容
2. 解析文档内容
"""
import os
from typing import Dict, Any, Optional
import logging

logger = logging.getLogger(__name__)


def get_file_content_from_minio(file_path: str) -> Optional[bytes]:
    """
    从MinIO获取文件内容

    Args:
        file_path: MinIO中的文件路径

    Returns:
        bytes: 文件内容的字节数组，如果获取失败则返回None
    """
    try:
        # 避免循环导入，在函数内部导入
        from core.pg_retrieve_metadata import get_minio_client

        minio_client = get_minio_client()
        if not minio_client:
            logger.error("无法连接到MinIO服务")
            return None

        # 确保存储桶存在
        if not minio_client.bucket_exists('file'):
            logger.error("存储桶 'file' 不存在")
            return None

        # 获取对象
        response = minio_client.get_object('file', file_path)
        content = response.read()
        response.close()
        response.release_conn()

        logger.info(f"成功从MinIO获取文件内容，文件大小: {len(content)} 字节")
        return content

    except Exception as e:
        logger.error(f"从MinIO获取文件内容时出错: {str(e)}")
        return None


def parse_document_content(file_name: str, file_content: bytes) -> Dict[str, Any]:
    """
    解析文档内容

    Args:
        file_name: 文件名
        file_content: 文件内容的字节数组

    Returns:
        Dict: 包含文档内容和结构的字典
    """
    try:
        # 避免循环导入，在函数内部导入
        from core.document_parser import LegalDocParser, StructerType

        # 初始化文档解析器
        parser = LegalDocParser()

        # 根据文件扩展名选择解析方法
        # 对于PDF文件，我们使用parse_file方法
        temp_file_path = os.path.join(os.path.dirname(__file__), file_name)
        try:
            # 将字节内容写入临时文件
            with open(temp_file_path, 'wb') as f:
                f.write(file_content)

            # 解析文件
            parse_result = parser.parse_file(
                structer_type=StructerType.GENERAL,
                doc_name=file_name,
                file_path=temp_file_path
            )

            logger.info(f"文档解析成功。内容长度: {len(parse_result.get('source_content', ''))} 字符")
            return parse_result

        finally:
            # 清理临时文件
            if os.path.exists(temp_file_path):
                try:
                    os.remove(temp_file_path)
                except Exception as e:
                    logger.warning(f"清理临时文件时出错: {str(e)}")

    except Exception as e:
        logger.error(f"文件解析失败: {str(e)}")
        raise


if __name__ == "__main__":
    # 配置日志
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    logger.info("文件工具模块")