#!/usr/bin/env python3
"""
境外差旅费发票识别系统 - HiAgent版
使用原生requests调用HiAgent API
"""
import os
import sys
import json
import base64
import logging
import requests
from datetime import datetime
from typing import Dict, Any, Union, List
from pathlib import Path

from PIL import Image
import fitz


# ------------------------------
# 配置区
# ------------------------------
class Config:
    # === HiAgent 平台凭证 ===
    # API地址（不要以斜杠结尾，不要包含chat/completions）
    LLM_API_URL = "https://open.feedcoopapi.com/agent_api/agent/chat/completion"
    LLM_API_KEY = "d7iph3l4shhckkmu07o0"
    LLM_APP_ID = "d7ip28t4shh09qif1krg"

    # === 图片处理配置 ===
    MAX_IMAGE_SIZE = 2048
    PDF_DPI = 200


# ------------------------------
# 日志设置
# ------------------------------
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger("InvoiceAI")


# ------------------------------
# 工具函数：图像预处理
# ------------------------------
def image_to_base64(image_path: str, max_size: int = Config.MAX_IMAGE_SIZE) -> str:
    with Image.open(image_path) as img:
        if img.mode in ('RGBA', 'P'):
            img = img.convert('RGB')
        img.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
        from io import BytesIO
        buffer = BytesIO()
        img.save(buffer, format='JPEG', quality=85)
        img_bytes = buffer.getvalue()
        return base64.b64encode(img_bytes).decode('utf-8')


def pdf_to_base64_images(pdf_path: str, dpi: int = Config.PDF_DPI) -> List[str]:
    base64_list = []
    try:
        doc = fitz.open(pdf_path)
    except Exception as e:
        logger.error(f"无法打开 PDF 文件: {e}")
        raise

    zoom = dpi / 72
    mat = fitz.Matrix(zoom, zoom)

    for page_num in range(len(doc)):
        page = doc.load_page(page_num)
        pix = page.get_pixmap(matrix=mat)
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        img.thumbnail((Config.MAX_IMAGE_SIZE, Config.MAX_IMAGE_SIZE), Image.Resampling.LANCZOS)
        from io import BytesIO
        buffer = BytesIO()
        img.save(buffer, format='JPEG', quality=85)
        img_bytes = buffer.getvalue()
        base64_list.append(base64.b64encode(img_bytes).decode('utf-8'))
    doc.close()
    return base64_list


def load_file_as_base64(file_path: str) -> Union[str, List[str]]:
    ext = Path(file_path).suffix.lower()
    if ext in ('.png', '.jpg', '.jpeg', '.bmp', '.tiff'):
        return image_to_base64(file_path)
    elif ext == '.pdf':
        return pdf_to_base64_images(file_path)
    else:
        raise ValueError(f"不支持的文件格式: {ext}")


# ------------------------------
# HiAgent API 客户端（使用原生requests）
# ------------------------------
class HiAgentClient:
    def __init__(self):
        self.api_url = Config.LLM_API_URL
        self.api_key = Config.LLM_API_KEY
        self.app_id = Config.LLM_APP_ID

    def extract(self, image_input: Union[str, List[str]]) -> Dict[str, Any]:
        if isinstance(image_input, str):
            image_list = [image_input]
        else:
            image_list = image_input

        # 构造消息内容：先放文本指令（如需要），再放图片
        content = []
        # 可选：添加文本提示（由于智能体已有系统提示词，这里可加简单指令）
        content.append({
            "type": "text",
            "text": "请提取这张发票/账单的结构化信息，并严格按JSON格式输出。"
        })
        for img_content in image_list:
            content.append({
                "type": "image_url",
                "image_url": {
                    "url": f"data:image/jpeg;base64,{img_content}"
                }
            })

        # HiAgent API 请求体格式（根据常见智能体API设计）
        payload = {
            "app_id": self.app_id,
            "messages": [
                {
                    "role": "user",
                    "content": content
                }
            ],
            "stream": False,
            "temperature": 0.0,
            "max_tokens": 2048
        }

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }

        try:
            logger.info(f"正在调用HiAgent API (App ID: {self.app_id}) ...")
            response = requests.post(self.api_url, json=payload, headers=headers, timeout=60)
            response.raise_for_status()  # 检查HTTP错误

            # 解析响应
            resp_data = response.json()
            logger.debug(f"API原始响应: {json.dumps(resp_data, ensure_ascii=False)}")

            # 提取回复文本（常见路径：data.content 或 choices[0].message.content）
            # 这里兼容多种可能的返回格式
            raw_text = None
            if "data" in resp_data and "content" in resp_data["data"]:
                raw_text = resp_data["data"]["content"]
            elif "choices" in resp_data and len(resp_data["choices"]) > 0:
                raw_text = resp_data["choices"][0].get("message", {}).get("content", "")
            elif "content" in resp_data:
                raw_text = resp_data["content"]
            else:
                # 如果都不匹配，将整个响应转为字符串，便于调试
                raw_text = json.dumps(resp_data, ensure_ascii=False)

            logger.debug(f"提取到的文本: {raw_text}")

            # 清洗输出：提取纯JSON部分
            json_str = raw_text.strip()
            if json_str.startswith("```json"):
                json_str = json_str[7:]
            elif json_str.startswith("```"):
                json_str = json_str[3:]
            if json_str.endswith("```"):
                json_str = json_str[:-3]
            json_str = json_str.strip()

            data = json.loads(json_str)
            return data

        except json.JSONDecodeError as e:
            logger.error(f"JSON解析失败，原始文本: {raw_text}")
            logger.error(f"错误详情: {e}")
            return {}
        except requests.exceptions.RequestException as e:
            logger.error(f"HTTP请求失败: {e}")
            raise
        except Exception as e:
            logger.error(f"API调用失败: {e}")
            raise


# ------------------------------
# 后处理与字段补全
# ------------------------------
class PostProcessor:
    @staticmethod
    def generate_bill_number(date_str: str, amount_str: str) -> str:
        if date_str:
            try:
                dt = datetime.strptime(date_str, "%Y-%m-%d")
            except ValueError:
                dt = datetime.now()
        else:
            dt = datetime.now()
        time_part = dt.strftime("%Y%m%d%H%M%S")
        try:
            amount_float = float(amount_str) if amount_str else 0.0
            amount_int = int(amount_float)
        except (ValueError, TypeError):
            amount_int = 0
        return f"{time_part}+{amount_int}"

    @staticmethod
    def map_consumption_type(kind_raw: str) -> str:
        if not kind_raw:
            return "其他类型"
        kind_lower = kind_raw.lower()
        if "交通" in kind_raw or "transport" in kind_lower or "taxi" in kind_lower:
            return "交通"
        elif "住宿" in kind_raw or "hotel" in kind_lower or "宿泊" in kind_lower:
            return "住宿"
        else:
            return "其他类型"

    @staticmethod
    def process(raw_data: Dict[str, Any]) -> Dict[str, Any]:
        result = {
            "invoice_type": raw_data.get("invoice_type", "20100"),
            "bill_number": raw_data.get("bill_number", ""),
            "bill_date": raw_data.get("bill_date", ""),
            "issuer_name": raw_data.get("issuer_name", ""),
            "issuer_tax_id": raw_data.get("issuer_tax_id", ""),
            "issuer_address": raw_data.get("issuer_address", ""),
            "gross_amount": raw_data.get("gross_amount", ""),
            "total_tax": raw_data.get("total_tax", ""),
            "tip_amount": raw_data.get("tip_amount", ""),
            "discount_amount": raw_data.get("discount_amount", ""),
            "currency_code": raw_data.get("currency_code", ""),
            "Kind": raw_data.get("Kind", raw_data.get("kind", ""))
        }

        result["Kind"] = PostProcessor.map_consumption_type(result["Kind"])

        if not result["bill_number"]:
            result["bill_number"] = PostProcessor.generate_bill_number(
                result["bill_date"],
                result["gross_amount"]
            )
            logger.info(f"自动生成账单号码: {result['bill_number']}")

        for field in ["gross_amount", "total_tax", "tip_amount", "discount_amount"]:
            if result[field] is not None:
                result[field] = str(result[field])
            else:
                result[field] = ""

        if not result["gross_amount"]:
            logger.warning("未识别到总金额")
        if not result["currency_code"]:
            logger.warning("未识别到币种")

        return result


# ------------------------------
# 主识别流水线
# ------------------------------
class InvoiceRecognizer:
    def __init__(self):
        self.llm_client = HiAgentClient()
        self.processor = PostProcessor()

    def recognize(self, file_path: str) -> Dict[str, Any]:
        logger.info(f"开始处理文件: {file_path}")
        try:
            base64_input = load_file_as_base64(file_path)
        except Exception as e:
            logger.error(f"文件加载失败: {e}")
            raise

        raw_data = self.llm_client.extract(base64_input)
        logger.info("API识别完成")

        final_data = self.processor.process(raw_data)
        logger.info("后处理完成")
        return final_data


# ------------------------------
# 测试入口
# ------------------------------
def main():
    test_file = r"D:\WORK_temporary_file\境外样例票据\交通\日本\杨松 0426 城市间交通 东京-京都.pdf"

    if not os.path.exists(test_file):
        logger.error(f"测试文件不存在: {test_file}")
        sys.exit(1)

    recognizer = InvoiceRecognizer()
    try:
        result = recognizer.recognize(test_file)
        print("\n" + "=" * 50)
        print("识别结果 (JSON):")
        print("=" * 50)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        print("=" * 50)
    except Exception as e:
        logger.exception("识别过程发生异常")
        sys.exit(1)


if __name__ == "__main__":
    main()