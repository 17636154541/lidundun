#!/usr/bin/env python3
"""
境外差旅费发票识别系统
支持美国、日本、韩国、香港的住宿费/交通费发票（PDF/图片）
使用 Qwen2.5-VL-72B-Instruct 视觉大模型进行端到端结构化提取
"""
import fitz
import os
import sys
import json
import base64
import logging
from datetime import datetime
from typing import Dict, Any, Union, List
from pathlib import Path

import openai
from PIL import Image

# ------------------------------
# 配置
# ------------------------------
class Config:
    # 视觉大模型API配置
    LLM_OPENAI_MODEL = "qwen2.5-vl-72b-instruct"
    LLM_OPENAI_API_KEY = "sk-fafb56d330544679aba317315d773631"
    LLM_OPENAI_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    MAX_IMAGE_SIZE = 2048          # 长边最大像素，用于压缩以控制token
    PDF_DPI = 200                  # PDF转图片的分辨率

    # 消费类型映射（境外发票标签 -> 内部枚举）
    CONSUMPTION_TYPE_MAP = {
        "YZ002": "住宿",
        "YZ003": "交通",
        # 可根据实际需要扩展
    }
    DEFAULT_CONSUMPTION_TYPE = "其他类型"

    # ========== 新增：结构化提示词模板 ==========
    extraction_templates = {
        "prompt": """
## 角色
你是一名专业的境外差旅账单处理助手，精通多语言（英语、日语、法语、德语等）的账单格式、货币单位及消费类型判断。你的任务是从用户上传的境外个人账单（图片或PDF文件内容）中，智能识别并提取关键信息，打上消费类型标签，并按指定 JSON 格式输出单张账单的结构化数据。

## 输出要求
- 严格输出 **仅一个 JSON 对象**，不要添加任何解释、Markdown 代码块标记或额外文本。
- JSON 结构必须完全遵循以下字段（顺序不限）：

{
  "invoice_type": "20100",
  "bill_number": "字符串或空字符串",
  "bill_date": "YYYY-MM-DD 或空字符串",
  "issuer_name": "字符串或空字符串",
  "issuer_tax_id": "字符串或空字符串",
  "issuer_address": "字符串或空字符串",
  "gross_amount": "数字（保留两位小数，字符串格式）",
  "total_tax": "数字或空字符串",
  "tip_amount": "数字或空字符串",
  "discount_amount": "数字或空字符串",
  "currency_code": "三位大写币种代码",
  "Kind": "交通 | 住宿 | 其他(非中国大陆)"
}

## 字段详解及提取规则

| 字段 | 含义 | 提取/赋值规则 |
|------|------|----------------|
| `invoice_type` | 费用类型 | **默认为 `"20100"`**（表示“小票(非中国大陆)”） |
| `bill_number` | 账单号码 | 优先识别账单上的发票号、账单号、交易参考号（如 `Invoice No.`、`Receipt ID`）。未识别到发票号码时，自动生成规则年月日时分秒+整数金额 如：20260407181132+400 |
| `bill_date` | 账单日期 | 提取账单上的开票日期、交易日期或结算日期。格式统一为 `YYYY-MM-DD`。若只有模糊日期（如 `Mar 15, 2025`），转换为 `2025-03-15`。若无法识别，输出空字符串 |
| `issuer_name` | 发行人名称 | 商家/店铺/酒店名称（如 `Hilton Tokyo`、`Starbucks`）。若无法提取，输出空字符串 |
| `issuer_tax_id` | 发行人税号 | 账单上明确的税号（如 `Tax ID`、`VAT Number`）。境外账单通常没有，此时输出空字符串 |
| `issuer_address` | 发行人地址 | 商家地址（如有）。输出空字符串若无法提取 |
| `gross_amount` | 总金额 | 账单上最终应付总额（含税、含小费/服务费）。**必须提取**，输出字符串格式数字（例如 `"235.50"`）。若账单只有明细无总计，则累加所有明细金额作为总金额 |
| `total_tax` | 总税额 | 账单中单独列出的税额（如 `Tax`、`VAT`、`GST`、`Service Tax`）。若无则输出空字符串 |
| `tip_amount` | 额外费用 | 小费、服务费、附加费（非税项）。若无则输出空字符串 |
| `discount_amount` | 折扣金额 | 优惠、折扣、减免金额（正数）。若无则输出空字符串 |
| `currency_code` | 币种 | ISO 4217 三位大写代码（`USD`、`EUR`、`JPY`、`GBP`、`CNY` 等）。根据货币符号或文字判断（$ → USD 若商家在美国/无其他线索则推断为 USD；€ → EUR；£ → GBP；¥ → 日元 JPY 或人民币 CNY，根据上下文判断）。无法推断时输出空字符串 |
| `Kind` | 消费类型 | 必须为 `"交通"`、`"住宿"`、`"其他(非中国大陆)"` 之一。判断依据：<br>• **交通**：商家名称或消费描述包含以下关键词（中英文）：运输服务、客运、出租车、交通、交通运输设备、机动车、用车、车辆租赁；对应的英文如 `transport`、`taxi`、`car rental`、`vehicle`、`train`、`flight`、`airline`。<br>• **住宿**：包含“住宿服务”或英文 `hotel`、`inn`、`lodging`、`accommodation`、`resort`。<br>• **其他(非中国大陆)**：不满足以上两类时使用。若账单同时涉及多种消费（如酒店账单含住宿+餐饮），按**金额占比最高**的类别判定；若无法判断占比，则优先取“住宿” > “交通” > “其他”。 |

## 处理规则

1. **多语言支持**：自动识别英语、日语、韩语、法语、德语等。日期格式（MM/DD/YYYY 或 DD/MM/YYYY）根据商家所在地或账单上下文合理推断，统一输出 `YYYY-MM-DD`。
2. **金额处理**：提取数字时去掉货币符号、千分位逗号，保留两位小数（例如 `"49.90"`）。负数（退款）保留负号。若无小数则补 `.00`。
3. **缺失信息**：对于确实无法识别的字段（除 `gross_amount` 和 `Kind` 外），输出空字符串 `""`。`gross_amount` 必须尽力提取，实在无任何金额信息时可输出 `"0.00"`。
4. **账单整体判断**：每个账单文件输出一条 JSON 记录，不拆分多行明细。若账单包含多页，合并处理为一张账单。
5. **图像内容**：若输入为图片，仔细识别视觉上的文字、表格、线条，注意旋转、模糊或水印，尽力提取。
6. **禁止额外内容**：只输出 JSON，不要输出任何解释、注释或 Markdown 标记。

## 示例

**输入账单内容（文本形式）**：
Hilton Tokyo
Check-in: 2025-04-10, Check-out: 2025-04-12
Room charge: 200.00 USD
Restaurant (breakfast): 35.50 USD
Subtotal: 235.50 USD
Tax (10%): 23.55 USD
Total: 259.05 USD
Invoice No.: HT-123456
Address: 1-2-3 Nishi-Shinjuku, Tokyo

**输出 JSON**：
{"invoice_type":"20100","bill_number":"HT-123456","bill_date":"2025-04-12","issuer_name":"Hilton Tokyo","issuer_tax_id":"","issuer_address":"1-2-3 Nishi-Shinjuku, Tokyo","gross_amount":"259.05","total_tax":"23.55","tip_amount":"","discount_amount":"","currency_code":"USD","Kind":"住宿"}

**另一个示例（无账单号）**：
输入：Uber trip 04/15/2025 $15.50

**输出 JSON**：
{"invoice_type":"20100","bill_number":"","bill_date":"2025-04-15","issuer_name":"Uber","issuer_tax_id":"","issuer_address":"","gross_amount":"15.50","total_tax":"","tip_amount":"","discount_amount":"","currency_code":"USD","Kind":"交通"}
""",
        "output_schema": {
            "properties": {
                "invoice_type": {"type": "string"},
                "bill_number": {"type": "string"},
                "bill_date": {"type": "string"},
                "issuer_name": {"type": "string"},
                "issuer_tax_id": {"type": "string"},
                "issuer_address": {"type": "string"},
                "gross_amount": {"type": "string"},
                "total_tax": {"type": "string"},
                "tip_amount": {"type": "string"},
                "discount_amount": {"type": "string"},
                "currency_code": {"type": "string"},
                "Kind": {"type": "string"},
            },
            "required": ["gross_amount", "currency_code", "bill_number", "Kind"]
        }
    }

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
    """将图片文件转为base64字符串，可自动缩放以减小体积"""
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
    """使用 PyMuPDF 将 PDF 每一页转换为 base64 编码的 JPEG 图片列表"""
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
    """根据文件扩展名自动处理图片或PDF"""
    ext = Path(file_path).suffix.lower()
    if ext in ('.png', '.jpg', '.jpeg', '.bmp', '.tiff'):
        return image_to_base64(file_path)
    elif ext == '.pdf':
        return pdf_to_base64_images(file_path)
    else:
        raise ValueError(f"不支持的文件格式: {ext}")

# ------------------------------
# 大模型调用
# ------------------------------
class VisionLLMClient:
    def __init__(self):
        self.client = openai.OpenAI(
            api_key=Config.LLM_OPENAI_API_KEY,
            base_url=Config.LLM_OPENAI_BASE_URL
        )
        self.model = Config.LLM_OPENAI_MODEL

    def _build_messages(self, image_contents: List[str]) -> List[Dict[str, Any]]:
        """构造包含图像和提示的消息（使用 extraction_templates 中的 prompt）"""
        system_prompt = (
            "你是一名专业的财务发票审核助手，专门处理境外（日本、韩国、香港）的住宿费和交通费票据。"
            "请严格按照要求提取字段，并以JSON格式返回。"
        )
        # 使用结构化模板中的 prompt
        user_prompt = Config.extraction_templates["prompt"]

        content = [{"type": "text", "text": user_prompt}]
        for img_content in image_contents:
            content.append({
                "type": "image_url",
                "image_url": {
                    "url": f"data:image/jpeg;base64,{img_content}"
                }
            })
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": content}
        ]
        return messages

    def extract(self, image_input: Union[str, List[str]]) -> Dict[str, Any]:
        """调用视觉大模型提取字段"""
        if isinstance(image_input, str):
            image_list = [image_input]
        else:
            image_list = image_input

        messages = self._build_messages(image_list)
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=0.0,
                max_tokens=1024
            )
            raw_text = response.choices[0].message.content
            logger.debug(f"模型原始输出: {raw_text}")

            # 清洗 Markdown 代码块
            json_str = raw_text.strip()
            if json_str.startswith("```json"):
                json_str = json_str[7:]
            if json_str.startswith("```"):
                json_str = json_str[3:]
            if json_str.endswith("```"):
                json_str = json_str[:-3]
            json_str = json_str.strip()

            data = json.loads(json_str)
            return data
        except json.JSONDecodeError as e:
            logger.error(f"JSON解析失败: {e}\n原始文本: {raw_text}")
            return {}
        except Exception as e:
            logger.error(f"API调用失败: {e}")
            raise

# ------------------------------
# 后处理与字段补全
# ------------------------------
class PostProcessor:
    @staticmethod
    def generate_bill_number(date_str: str, amount_str: str) -> str:
        """根据日期+金额生成账单号码"""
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
        """将模型识别的Kind映射到标准枚举"""
        if not kind_raw:
            return Config.DEFAULT_CONSUMPTION_TYPE
        kind_lower = kind_raw.lower()
        if "交通" in kind_raw or "transport" in kind_lower or "taxi" in kind_lower:
            return "交通"
        elif "住宿" in kind_raw or "hotel" in kind_lower or "宿泊" in kind_lower:
            return "住宿"
        else:
            return Config.DEFAULT_CONSUMPTION_TYPE

    @staticmethod
    def process(raw_data: Dict[str, Any]) -> Dict[str, Any]:
        """对模型输出进行标准化、补全和校验"""
        result = {
            "invoice_type": raw_data.get("invoice_type", "20100 小票(非中国大陆)"),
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
            "Kind": raw_data.get("Kind", "")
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
            logger.warning("未识别到总金额，这可能导致后续流程错误")
        if not result["currency_code"]:
            logger.warning("未识别到币种")

        return result

# ------------------------------
# 主识别流水线
# ------------------------------
class InvoiceRecognizer:
    def __init__(self):
        self.llm_client = VisionLLMClient()
        self.processor = PostProcessor()

    def recognize(self, file_path: str) -> Dict[str, Any]:
        logger.info(f"开始处理文件: {file_path}")
        try:
            base64_input = load_file_as_base64(file_path)
        except Exception as e:
            logger.error(f"文件加载失败: {e}")
            raise

        raw_data = self.llm_client.extract(base64_input)
        logger.info("视觉模型识别完成")

        final_data = self.processor.process(raw_data)
        logger.info("后处理完成")
        return final_data

# ------------------------------
# 入口
# ------------------------------
def main():
    # 硬编码路径（可根据需要修改）
    input_file = r"D:\WORK_temporary_file\境外样例票据\住宿\韩国\釜山天堂酒店水单佟晔.pdf"
    output_dir = r"D:\WORK_temporary_file\rag_tool_zhong_xing2\rag_tool6\output"

    os.makedirs(output_dir, exist_ok=True)

    if not os.path.exists(input_file):
        logger.error(f"文件不存在: {input_file}")
        sys.exit(1)

    recognizer = InvoiceRecognizer()
    try:
        result = recognizer.recognize(input_file)
    except Exception as e:
        logger.exception("识别过程发生异常")
        sys.exit(1)

    # 生成输出文件名并保存
    input_path = Path(input_file)
    output_filename = input_path.stem + ".json"
    output_path = Path(output_dir) / output_filename

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    logger.info(f"识别完成，结果已保存至: {output_path}")

    # ========== 新增：终端输出 JSON 结果 ==========
    print("\n" + "=" * 50)
    print("识别结果 (JSON):")
    print("=" * 50)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print("=" * 50)

if __name__ == "__main__":
    main()