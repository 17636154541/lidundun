import os
import json
import base64
import tempfile
import shutil
from typing import Tuple
from pathlib import Path
import fitz

# ==================== 配置参数 ====================
# --- 文件支持 ---
SUPPORTED_EXTENSIONS = {
    "pdf": [".pdf"],
    "word": [".doc", ".docx"],
    "image": [".jpg", ".jpeg", ".png"],
    "excel": [".xls", ".xlsx"],
}

# --- 视觉模型配置（用于图片理解与 PDF 识别） ---
LLM_OPENAI_MODEL: str = "qwen-vl-ocr"
LLM_OPENAI_API_KEY: str = "sk-fafb56d330544679aba317315d773631"
LLM_OPENAI_BASE_URL: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"

# --- 纯文本大模型配置（用于最终分类） ---
LLM_MODEL: str = "deepseek-r1-0528"
LLM_API_KEY: str = "sk-fafb56d330544679aba317315d773631"
LLM_BASE_URL: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"

# --- 分类枚举值（仅用于校验，不再出现在提示词中） ---
CATEGORIES: list = [
    "索赔资料类", "查勘资料类", "事故证明", "身份证明类", "直接理赔费用",
    "外币支付材料", "银行回单", "客户上传资料", "共保临分摊赔",
    "临分签回账单", "追偿与诉讼案例资料", "打印单证存档", "重案通报",
    "其它资料类",
]

# --- 提示词模板（已内置所有类别的详细定义） ---
CLASSIFICATION_PROMPT_TEMPLATE = """你是一个专业的保险理赔文档分类专家。
请仔细阅读下面的文档内容，并对照【类别定义】选择最匹配的类别。

【类别定义】
1. 索赔资料类：直接用于索赔处理的各类文件，如索赔申请书、损失清单、赔款计算书、理算报告、公估报告、赔付协议、索赔通知书等。
2. 查勘资料类：现场查勘过程中产生的资料，如现场查勘记录、查勘照片、调查报告、事故现场草图、询问笔录、查勘报告等。
3. 事故证明：由第三方权威机构或部门出具的、用以证明事故真实性和性质的官方文件，如交警事故认定书、消防部门火灾证明、气象证明、安监证明、医院死亡证明等。
4. 身份证明类：涉及人员或企业身份、资格、授权的证明文件，如身份证、驾驶证、行驶证、营业执照、授权委托书、法定代表人证明书等。
5. 直接理赔费用：与理赔案件直接相关的费用凭证，如公估费发票、查勘费清单、鉴定费收据、律师费账单、诉讼费票据等。
6. 外币支付材料：涉及外币赔款支付时产生的专门材料，如购汇申请书、外汇牌价截图、汇率换算说明、SWIFT汇款单等。
7. 银行回单：赔款支付完成后银行出具或显示的转账回执、网银转账成功截图等支付凭证。
8. 客户上传资料：由客户通过在线平台、APP等渠道自行上传的、未经我方分类整理的原始材料，如门诊病历、医药费发票、修理费票据、小额损失自拍照等。
9. 共保临分摊赔：共保业务中主承保方向共保人发出的临分赔款分摊通知、分摊表、账单等。
10. 临分签回账单：临时分保业务中再保险公司签回给分出公司的账单（含赔款账单、保费账单等）。
11. 追偿与诉讼案例资料：涉及追偿（代位求偿）或诉讼程序的文件，如追偿函、律师函、起诉状、判决书、调解书、应诉通知书等。
12. 打印单证存档：需要打印归档的保险单/批单复印件、保险凭证、投保单等打印版或电子打印件。
13. 重案通报：针对重大案件的内部通报、重案跟踪报告、特大案件上报材料等。
14. 其它资料类：无法明确归入以上任何一类，但与理赔工作相关的其他材料。

【分类要求】
- 如果文档同时涉及多个类别，选择其核心目的（文件产生的真正用途）对应的类别。
- 若确实无法匹配任何明确类别，则归为“其它资料类”。
- 直接输出一个标准 JSON，包含两个字段：
  - "type": 类别名称（必须是上述定义中的一个）
  - "reason": 简要说明判断依据，引用文档中的具体线索

【文档内容】
{content}
"""

# ==================== 依赖导入与检查 ====================
try:
    import openai
except ImportError:
    raise ImportError("请安装 openai 库: pip install openai")

try:
    from PIL import Image
except ImportError:
    raise ImportError("请安装 Pillow 库: pip install pillow")

try:
    import fitz  # PyMuPDF，用于渲染 PDF 页面，无需 Poppler
except ImportError:
    raise ImportError("请安装 PyMuPDF: pip install PyMuPDF")

try:
    import openpyxl
except ImportError:
    raise ImportError("请安装 openpyxl 库: pip install openpyxl")

try:
    import docx
except ImportError:
    raise ImportError("请安装 python-docx 库: pip install python-docx")

# ==================== 工具函数 ====================

def detect_file_type(file_path: str) -> str:
    """根据后缀名判断文件类型"""
    ext = Path(file_path).suffix.lower()
    for file_type, exts in SUPPORTED_EXTENSIONS.items():
        if ext in exts:
            return file_type
    raise ValueError(f"不支持的文件格式: {ext}，仅支持 {SUPPORTED_EXTENSIONS}")


def convert_word_via_win32com(word_path: str, output_dir: str) -> str:
    """使用本机 Microsoft Word COM 自动化导出 PDF。"""
    try:
        import pythoncom
        import win32com.client
    except ImportError as e:
        raise RuntimeError(f"未安装 pywin32，无法调用 Microsoft Word 自动化: {e}") from e

    source_path = str(Path(word_path).resolve())
    pdf_path = os.path.join(str(Path(output_dir).resolve()), f"{Path(word_path).stem}.pdf")

    pythoncom.CoInitialize()
    word = None
    doc = None
    try:
        word = win32com.client.DispatchEx("Word.Application")
        word.Visible = False
        word.DisplayAlerts = 0
        doc = word.Documents.Open(source_path, ReadOnly=True)
        doc.ExportAsFixedFormat(
            OutputFileName=pdf_path,
            ExportFormat=17,  # PDF
        )
    finally:
        if doc is not None:
            try:
                doc.Close(False)
            except Exception:
                pass
        if word is not None:
            try:
                word.Quit()
            except Exception:
                pass
        pythoncom.CoUninitialize()

    if not os.path.exists(pdf_path):
        raise RuntimeError("Microsoft Word 自动化执行后未生成 PDF 文件")

    return pdf_path


def convert_word_to_pdf(word_path: str) -> str:
    """
    将 Word 文档转换为 PDF，返回生成的临时 PDF 路径。
    仅使用 Microsoft Word COM 自动化导出 PDF。
    """
    output_dir = tempfile.mkdtemp(prefix="word2pdf_")

    try:
        pdf_path = convert_word_via_win32com(word_path, output_dir)
        print(f"Microsoft Word COM 转换成功: {pdf_path}")
        return pdf_path
    except Exception:
        try:
            os.rmdir(output_dir)
        except Exception:
            pass
        raise


def encode_image_to_base64(image: Image.Image) -> str:
    """将 PIL Image 编码为 base64 字符串"""
    from io import BytesIO
    buffer = BytesIO()
    image.save(buffer, format="JPEG")
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def call_vision_model(image: Image.Image) -> str:
    """
    调用多模态视觉模型理解图片内容，返回文本描述/识别结果。
    """
    client = openai.OpenAI(
        api_key=LLM_OPENAI_API_KEY,
        base_url=LLM_OPENAI_BASE_URL,
    )
    base64_img = encode_image_to_base64(image)

    response = client.chat.completions.create(
        model=LLM_OPENAI_MODEL,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "请详细识别并提取图片中的所有文字内容，不要遗漏任何细节。"},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base64_img}"}},
                ]
            }
        ],
        max_tokens=2000,
    )
    return response.choices[0].message.content.strip()


def process_pdf_pages(pdf_path: str) -> str:
    """
    处理 PDF 文件：每一页渲染为图像，直接使用视觉模型提取文字内容。
    各页内容用特殊分隔符 [PAGE_BREAK] 分隔，方便后续按页截取。
    """
    doc = fitz.open(pdf_path)
    all_texts = []

    for page_num in range(len(doc)):
        page = doc.load_page(page_num)
        # 渲染为图像（dpi=200 保证清晰度）
        pix = page.get_pixmap(dpi=200)
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)

        print(f"第 {page_num + 1} 页：调用视觉模型识别 ...")
        text = call_vision_model(img)
        all_texts.append(text)

    doc.close()
    # 使用明确的分页标记
    return "\n\n[PAGE_BREAK]\n\n".join(all_texts)


def process_image_file(image_path: str) -> str:
    """直接调用视觉模型理解图片，返回理解内容"""
    image = Image.open(image_path)
    return call_vision_model(image)


def excel_to_markdown(excel_path: str) -> str:
    """
    读取 Excel 的每个 Sheet，转成 Markdown 格式的表格文本。
    """
    wb = openpyxl.load_workbook(excel_path, data_only=True)
    all_md_parts = []
    for sheet_name in wb.sheetnames:
        ws = wb[sheet_name]
        lines = []
        for row in ws.iter_rows(values_only=True):
            lines.append("| " + " | ".join([str(cell) if cell is not None else "" for cell in row]) + " |")
        if lines:
            md = f"## Sheet: {sheet_name}\n\n" + "\n".join(lines)
            all_md_parts.append(md)
    wb.close()
    return "\n\n".join(all_md_parts)


def classify_content(content: str, use_first_two_pages: bool = False) -> Tuple[str, str]:
    """
    调用纯文本大模型进行分类，返回 (分类, 理由)
    若 use_first_two_pages 为 True，则只取前两页的内容（使用 [PAGE_BREAK] 分隔）。
    """
    if use_first_two_pages:
        # 按特殊标记分割页面
        pages = content.split("[PAGE_BREAK]")
        # 取前两页，去除首尾空白，跳过可能的空页
        first_two = [p.strip() for p in pages[:2] if p.strip()]
        input_content = "\n\n".join(first_two) if first_two else content
    else:
        input_content = content

    # 提示词模板中已包含类别定义，只需要格式化 content
    prompt = CLASSIFICATION_PROMPT_TEMPLATE.format(
        content=input_content[:8000]
    )

    client = openai.OpenAI(
        api_key=LLM_API_KEY,
        base_url=LLM_BASE_URL,
    )
    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.1,
    )
    raw_answer = response.choices[0].message.content.strip()

    # 尝试解析 JSON，兼容模型前后可能带有的说明文字
    try:
        start = raw_answer.find('{')
        end = raw_answer.rfind('}')
        if start != -1 and end != -1:
            json_str = raw_answer[start:end + 1]
            result = json.loads(json_str)
            return result.get("type", "其它资料类"), result.get("reason", "未提供理由")
    except json.JSONDecodeError:
        pass

    return "其它资料类", f"自动解析失败，模型原始输出: {raw_answer[:200]}"


# ==================== 主流程 ====================

def process_file(file_path: str) -> dict:
    """
    对外暴露的统一处理函数。
    根据文件类型自动执行识别与分类，返回：
    {
        "content": "...",
        "type": "单据分类之一",
        "reason": "判断理由"
    }
    """
    file_type = detect_file_type(file_path)
    print(f"检测到文件类型: {file_type}")

    content = ""
    is_pdf_origin = False  # 标记是否需要取前两页分类

    # --- 1. 处理不同文件类型，获得文本内容 ---
    if file_type == "pdf":
        content = process_pdf_pages(file_path)
        is_pdf_origin = True

    elif file_type == "word":
        print("正在将 Word 转换为临时 PDF...")
        temp_pdf = convert_word_to_pdf(file_path)
        try:
            content = process_pdf_pages(temp_pdf)
            is_pdf_origin = True
        finally:
            # 清理临时 PDF 和目录
            try:
                os.remove(temp_pdf)
                os.rmdir(os.path.dirname(temp_pdf))
            except Exception:
                pass

    elif file_type == "image":
        content = process_image_file(file_path)
        # 图片不拆分页，直接使用全部内容分类

    elif file_type == "excel":
        content = excel_to_markdown(file_path)
        # Excel 也直接使用全部 markdown 内容分类

    else:
        raise RuntimeError("不支持的文件类型")

    print("内容提取完成，长度:", len(content))

    # --- 2. 调用纯文本大模型分类 ---
    print("正在分类...")
    doc_type, reason = classify_content(content, use_first_two_pages=is_pdf_origin)

    # --- 3. 返回 ---
    return {
        "content": content,
        "type": doc_type,
        "reason": reason
    }


def classify_and_copy(file_path: str, output_dir: str) -> dict:
    """
    分类文件，并将结果保存到指定输出目录。
    文件将被复制到 output_dir/<类别>/ 下，
    同时生成与原文件同名的 .txt 文件，内容为完整的分类结果 JSON。

    Args:
        file_path: 要分类的文件路径
        output_dir: 输出根目录（如 .../文件分类结果）

    Returns:
        分类结果字典
    """
    # 1. 分类
    result = process_file(file_path)
    category = result["type"]

    # 2. 准备目标文件夹
    dest_folder = Path(output_dir) / category
    dest_folder.mkdir(parents=True, exist_ok=True)

    # 3. 复制原文件（保留原始文件名）
    src_path = Path(file_path)
    shutil.copy2(str(src_path), str(dest_folder / src_path.name))

    # 4. 写入 JSON 结果到同名 .txt 文件
    txt_path = dest_folder / (src_path.stem + ".txt")
    with open(txt_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print(f"已保存至: {dest_folder}")
    return result


# ==================== 入口示例 ====================
if __name__ == "__main__":
    # 输入文件
    file_path = r"D:\WORK_temporary_file\POC材料\团客理赔-影像分类及自动归档\20251025京AWS136交通事故案\宁德时代托运单.pdf"
    # 输出根目录
    output_base = r"D:\WORK_temporary_file\POC材料\团客理赔-影像分类及自动归档\20251025京AWS136交通事故案\文件分类结果"

    try:
        final_result = classify_and_copy(file_path, output_base)
        print("\n===== 处理完成，JSON 结果 =====")
        print(json.dumps(final_result, ensure_ascii=False, indent=2))
    except Exception as e:
        print(f"处理失败: {e}")