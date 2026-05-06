#修改文件提取过程，先用ocr进行提取。改多模态提取为大语言提取

import os
import io
import sys
# Add the project root to the Python path for robust module resolution
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)
    

# 尝试导入 PaddleOCR，处理可能的 OSError（如 DLL 加载错误）
try:
    from paddleocr import PaddleOCR
except (ImportError, OSError):
    PaddleOCR = None
import json
import base64
from PIL import Image
import re
import time
from enum import Enum
from collections import defaultdict
from typing import List, Dict, Optional
import pandas as pd
import numpy as np
from docx2pdf import convert
from docx import Document
import pdfplumber
from config import (
    LLM_OPENAI_MODEL, LLM_OPENAI_API_KEY, LLM_OPENAI_BASE_URL,
    EMBEDDING_MODEL, EMBEDDING_API_KEY, EMBEDDING_BASE_URL,
    LLM_RETRY_COUNT, LLM_RETRY_DELAY_MS,MULTIMODAL_MAX_TOKENS
)


# 大模型API配置
from core.llm_processor import LLMProcessor
from models.schemas import VectorEnrichmentRule



# 示例文件路径（可修改为实际需要解析的文件）
DEFAULT_FILE_PATH = ""  # 留空，使用时设置

class StructerType(Enum):
   REGULATION=1
   INTERNAL_POLICY=2
   INTERNAL_POLICY2=6
   ACADEMIC_PAPER=3
   REPORT=4
   GENERAL=5
   IMAGE=7
   FINREPORT=8

# --- 类表格检测的下限，即多少行多少列存在特征就判定为类表格文本 ---
MIN_MULTI_COLUMN_LINES_THRESHOLD = 2
MIN_COLUMNS_PER_LINE_THRESHOLD = 2
# -------------------------------------------

class LegalDocParser:
    def __init__(self, api_key=LLM_OPENAI_API_KEY, base_url=LLM_OPENAI_BASE_URL, model=LLM_OPENAI_MODEL):
        if PaddleOCR is not None:
            self.ocr = PaddleOCR(use_angle_cls=True, lang='ch', 
                                 ocr_version='PP-OCRv3')
        else:
            self.ocr = None
            print("警告: 无法加载 PaddleOCR，图像和复杂PDF的OCR功能将不可用。")
        # 初始化一个通用的LLM处理器实例，用于本类中的所有LLM调用
        # 注意：这里我们传入一个虚拟的、空的rule，因为解析器中的调用不依赖特定的提取规则
        dummy_rule = VectorEnrichmentRule(prompt="", output_schema={"type": "object"}, vectorize_fields=[])
        self.llm_processor = LLMProcessor(rule=dummy_rule, api_key=api_key, base_url=base_url, model=model)

    def parse_file(self, structer_type, doc_name, file_path=None):
        """
        解析文件，支持PDF、Word、Excel和图片格式
        :param structer_type: 文档结构类型，使用StructerType枚举
        :param doc_name: 文档名称
        :param file_path: 文件路径，如果为None则使用默认文件路径
        :return: 解析结果
        """
        # 使用默认文件路径或传入的文件路径
        if file_path is None:
            file_path = DEFAULT_FILE_PATH
            if not file_path:
                raise ValueError("未提供文件路径，且默认文件路径为空")

        if not os.path.exists(file_path):
            raise FileNotFoundError(f"文件不存在: {file_path}")

        ext = str(os.path.splitext(file_path)[1]).lower()
        
        if ext == '.pdf':
            return self.parse_pdf(structer_type, doc_name, file_path)
        elif ext in ['.docx', '.doc']:
            return self.parse_word(structer_type, doc_name, file_path)
        elif ext in ['.xlsx', '.xls']:
            return self.parse_excel(structer_type, doc_name, file_path)
        elif ext in ['.png', '.jpg', '.jpeg']:
            return self.parse_image(structer_type, doc_name, file_path)
        elif ext == '.txt':
            return self.parse_txt(structer_type, doc_name, file_path)
        else:
            raise ValueError(f"不支持的文件类型: {ext}")

    def _get_null_structure_data(self):
        return {"structure": [], "pages": {}, "source_content": ""}

    def is_contains_txt_table(self, text: str) -> bool:
        """
        判断文本中是否存在空格区分的类表格数据
        :param text: 输入文本
        :return: 是否包含类表格数据
        """
        # 预处理行：去除空白并移除空行
        # 同时，明确从每行中移除前导BOM（如果存在），因为它会干扰锚定在行首的正则表达式(^)
        processed_lines = []
        for l in text.splitlines():
            line_content = l.strip()
            if line_content.startswith('\ufeff'): # 检查并移除前导BOM
                line_content = line_content[1:]
            if line_content: # 剥离和移除BOM后如果不为空则添加
                processed_lines.append(line_content)

        lines = processed_lines # 使用完全清理过的行

        if not lines:
            return False

        # --- 主要启发式：检查是否有足够的多列行 ---
        # 这种启发式方法假设列由两个或多个空格分隔
        multi_column_line_count = 0
        for line in lines:
            parts = re.split(r'\s{2,}', line)
            if len(parts) >= MIN_COLUMNS_PER_LINE_THRESHOLD:
                multi_column_line_count += 1
        
        if multi_column_line_count >= MIN_MULTI_COLUMN_LINES_THRESHOLD:
            return True

        # --- 次要启发式：特定日期模式的后备检查 ---
        # 如果主要结构检查失败，则应用此检查
        # 对主要是日期列表或有突出日期行的表格很有用
        if len(lines) >= 2: 
            date_pat = re.compile(r'^\d{4}\s*年.*月.*日')
            date_line_count = 0
            for l_for_date_check in lines: # 行已经清理过（剥离，移除BOM）
                if date_pat.match(l_for_date_check):
                    date_line_count += 1
            
            if date_line_count >= 2:
                return True

        return False

    def parse_txttable_llm(self, table_content):
        """
        使用LLM解析文本中的表格
        :param table_content: 包含表格的文本内容
        :return: 转换为Markdown格式的表格
        """
        messages=[
            {"role": "system", "content": "你是一名擅长识别文本内容的助手，能够提取文本中的各种内容及表格信息。"},
            {
                "role": "user",
                "content": f"请注意判断和识别给定文本中是否存在一个或多个表格，那些可能没有明显外部或内部边框线，但通过内容对齐和固定间距形成逻辑表格结构这些也应被视为表格。如果存在请用markdown格式替换表格及表格内容，其它内容不变，尤其注意多个表格情况下的表格划分，最终返回所有内容的markdown格式文本:``` {table_content} ```"
            }
        ]
        
        result_content = self.llm_processor._call_llm_api(messages, max_tokens=MULTIMODAL_MAX_TOKENS)
        # 替换掉开始结束标记```markdown和```
        result_content = result_content.replace("```markdown", "")
        result_content = result_content.replace("```", "")
        return result_content

    def parse_image_llm(self, image_base64):
        """
        使用LLM解析图片内容，特别是表格
        :param image_base64: 图片的base64编码
        :return: 转换为Markdown格式的图片内容
        """
        messages=[
            {"role": "system", "content": "你是一名擅长识别图片内容的助手，能够提取图片中的文本和表格信息。"},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "请仔细阅读和解析图片，并将内容输出为markdown格式的文本，解析时请参考如下要求：1、图片中可能存在一个或多个表格，表格可能有旋转情况，识别时请确保按照正常的阅读方向输出。2、请注意识别图片中那些可能没有明显外部或内部边框线，但存在通过内容对齐和固定间距形成逻辑表格结构且表格列数超过2列的区域这种情况，这些也应被视为表格。3、对于图片中的表格，必须完整保留其结构，包括所有边框和单元格。4、尤其注意如果存在多个表格的情况下的表格划分。5、返回的内容必须是纯粹的Markdown文本，不应包含任何额外的说明、注释、代码块标记（例如 ```markdown 或 ```） "},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{image_base64}"
                        }
                    }
                ]
            }
        ]
        
        image_text = self.llm_processor._call_llm_api(messages, max_tokens=MULTIMODAL_MAX_TOKENS)
        # 替换掉开始结束标记```markdown和```
        image_text = image_text.replace("```markdown", "")
        image_text = image_text.replace("```", "")
        return image_text

    def parse_pdf(self, structure_type, doc_name, file_path):
        """
        解析PDF文件内容，提取文本和表格
        :param structure_type: 文档结构类型
        :param doc_name: 文档名称
        :param file_path: 文件路径
        :return: 解析结果
        """
        all_text = ""
        structured_items = [] # 保留原始项目供参考
        page_char_spans = []
        current_char_offset = 0

        with pdfplumber.open(file_path) as pdf:
            for page_num, page in enumerate(pdf.pages, start=1):
                print(f"处理页面:{page_num}-{len(pdf.pages)}")
                finish_percent = (page_num/len(pdf.pages)) * 0.9
                print(f"处理进度：{finish_percent:.0%}")
                page_content_added_length = 0

                # 页面文本
                text_content = page.extract_text()

                # 如果存在文本
                if text_content:
                    # 如果不是pdf表格，不是图片表格，则用大模型文本类表格处理
                    if(self.is_contains_txt_table(text_content)):
                        text_content = self.parse_txttable_llm(text_content)
                    chunk_to_add = text_content + "\n"
                    all_text += chunk_to_add
                    structured_items.append({'type': 'text', 'content': text_content, 'page': page_num, 'start_offset': current_char_offset, 'end_offset': current_char_offset + len(chunk_to_add) -1 })
                    page_content_added_length += len(chunk_to_add)

                # 页面表格


                tables = page.extract_tables()
                if tables:
                    for table_idx, table_data in enumerate(tables):
                        processed_table = []
                        if table_data: # 检查table_data（行列表）是否非空
                            for row in table_data:
                                if row: # 检查row（单元格列表）是否非空
                                    processed_row = [str(cell) if cell is not None else "" for cell in row]
                                    processed_table.append(processed_row)
                                # else: 行为空或None，跳过
                        
                        if processed_table: # 检查processed_table是否有内容
                            df = pd.DataFrame(processed_table)
                            table_markdown = df.to_markdown(index=False) 
                            if table_markdown.strip(): # 确保markdown不仅仅是空白
                                chunk_to_add = table_markdown + "\n"
                                all_text += chunk_to_add
                                structured_items.append({
                                    'type': 'table', 
                                    'content': table_markdown, 
                                    'page': page_num, 
                                    'table_idx': table_idx, 
                                    'start_offset': current_char_offset + page_content_added_length, 
                                    'end_offset': current_char_offset + page_content_added_length + len(chunk_to_add) -1
                                })
                                page_content_added_length += len(chunk_to_add)
                
                # 页面图片（使用LLM进行OCR以识别表格）
                if hasattr(page, 'images') and page.images:
                    if hasattr(page, 'to_image'):
                        # 将页面转换为图像
                        img = page.to_image(resolution=300).original
                        # 将图像转换为base64以便LLM处理
                        img_buffer = io.BytesIO()
                        img.save(img_buffer, format="JPEG")
                        img_buffer.seek(0)
                        image_base64 = base64.b64encode(img_buffer.read()).decode("utf-8")
                        
                        # 使用基于LLM的图像解析以更好地识别表格
                        ocr_text = self.parse_image_llm(image_base64)
                        if ocr_text:
                            chunk_to_add = ocr_text + "\n"
                            all_text += chunk_to_add
                            structured_items.append({'type': 'image_llm', 'content': ocr_text, 'page': page_num, 'start_offset': current_char_offset + page_content_added_length, 'end_offset': current_char_offset + page_content_added_length + len(chunk_to_add) -1})
                            page_content_added_length += len(chunk_to_add)
                
                if page_content_added_length > 0:
                    page_char_spans.append({
                        'page': page_num,
                        'start': current_char_offset,
                        'end': current_char_offset + page_content_added_length - 1
                    })
                    current_char_offset += page_content_added_length
            
            # --- 在处理完一页后增加1秒延时，以降低API调用频率，缓解超时问题 ---
            time.sleep(5)
        
        return self._determine_document_type(structure_type, doc_name, all_text, structured_items, page_char_spans)

    def word_to_pdf(self, input_docx, output_pdf=None):
        """
        将 Word 文档转换为 PDF
        :param input_docx: 输入的 Word 文件路径
        :param output_pdf: 输出的 PDF 文件路径（默认为同目录同名文件）
        :return: 转换后的PDF文件路径
        """
        try:
            if not os.path.exists(input_docx):
                raise FileNotFoundError(f"Word 文件不存在: {input_docx}")

            # 如果未指定输出路径，默认生成到同目录
            if output_pdf is None:
                output_dir = os.path.dirname(input_docx)
                output_name = os.path.splitext(os.path.basename(input_docx))[0] + ".pdf"
                output_pdf = os.path.join(output_dir, output_name)

            # 调用 docx2pdf 执行转换
            convert(input_docx, output_pdf)
            print(f"转换成功！PDF 已保存至: {output_pdf}")
            return output_pdf

        except Exception as e:
            print(f"转换失败: {str(e)}")
            return ''

    def parse_word(self, structure_type, doc_name, file_path):
        """
        解析Word文件内容
        :param structure_type: 文档结构类型
        :param doc_name: 文档名称
        :param file_path: 文件路径
        :return: 解析结果
        """
        # 如果是word则转换为pdf再处理
        pdf_file_path = self.word_to_pdf(file_path)
        
        if pdf_file_path != '':
            result = self.parse_pdf(structure_type, doc_name, pdf_file_path)
            # 可选：转换后删除临时PDF文件
            # os.remove(pdf_file_path)
            return result
        else:
            return self._get_null_structure_data()

    def parse_txt(self, structure_type, doc_name, file_path):
        """
        解析纯文本文件内容
        :param structure_type: 文档结构类型
        :param doc_name: 文档名称
        :param file_path: 文件路径
        :return: 解析结果
        """
        with open(file_path, 'r', encoding='utf-8') as f:
            all_text = f.read()
        
        # 对于纯文本，我们假设没有复杂的表格或图片，所有的内容都是文本。
        # 结构化项目可以简化为一个代表整个文档的文本块。
        structured_items = [{
            'type': 'text',
            'content': all_text,
            'page': 1,
            'start_offset': 0,
            'end_offset': len(all_text) - 1
        }]
        
        # 页面跨度也简化为单个页面
        page_char_spans = [{
            'page': 1,
            'start': 0,
            'end': len(all_text) - 1
        }]
        
        return self._determine_document_type(structure_type, doc_name, all_text, structured_items, page_char_spans)

    def parse_excel(self, structure_type, doc_name, file_path):
        """
        解析Excel文件内容
        :param structure_type: 文档结构类型
        :param doc_name: 文档名称
        :param file_path: 文件路径
        :return: 解析结果
        """
        all_text = ""
        structured_items = []
        xls = pd.ExcelFile(file_path)
        
        for sheet_name in xls.sheet_names:
            df = pd.read_excel(xls, sheet_name)
            # 转换DataFrame为Markdown表格
            table_markdown = df.to_markdown(index=False)
            # 添加表格标题
            all_text += f"# 工作表: {sheet_name}\n"
            all_text += table_markdown + "\n\n"
            structured_items.append({
                'type': 'table',
                'content': table_markdown,
                'sheet_name': sheet_name,
                'start_offset': len(all_text) - len(table_markdown) - 2,
                'end_offset': len(all_text) - 2
            })
        
        page_char_spans = [{
            'page': 1,
            'start': 0,
            'end': len(all_text) - 1
        }]
        
        return self._determine_document_type(structure_type, doc_name, all_text, structured_items, page_char_spans)

    def parse_image(self, structure_type, doc_name, file_path):
        """
        解析图片文件内容
        :param structure_type: 文档结构类型
        :param doc_name: 文档名称
        :param file_path: 文件路径
        :return: 解析结果
        """
        all_text = ""
        structured_items = []
        
        try:
            # 读取图片
            with open(file_path, 'rb') as img_file:
                image_data = img_file.read()
                image_base64 = base64.b64encode(image_data).decode("utf-8")
            
            # 使用LLM解析图片
            ocr_text = self.parse_image_llm(image_base64)
            if ocr_text:
                all_text = ocr_text + "\n"
                structured_items.append({
                    'type': 'image_llm', 
                    'content': ocr_text,
                    'page': 1,
                    'start_offset': 0,
                    'end_offset': len(all_text) - 1
                })
        except Exception as e:
            print(f"图片解析错误: {str(e)}")
        
        page_char_spans = [{
            'page': 1,
            'start': 0,
            'end': len(all_text) - 1
        }]
        
        return self._determine_document_type(structure_type, doc_name, all_text, structured_items, page_char_spans)

    def _determine_document_type(self, structure_type, doc_name, all_text, structured_items, page_char_spans):
        """
        根据文档类型进行结构分析
        :param structure_type: 文档结构类型
        :param doc_name: 文档名称
        :param all_text: 全部文本内容
        :param structured_items: 结构化项目
        :param page_char_spans: 页面字符跨度
        :return: 结构分析结果
        """
        # 移除了所有特定于文档类型的结构分析。
        # 现在的职责是提供纯粹的文本和最基础的结构（例如，页、表格）。
        # 所有高级、语义的切片都由下游的Chunker根据ProcessingRule来完成。
        
        # 默认为通用结构分析
        structure_data = self._structure_analysis_general(all_text, structured_items, page_char_spans)
        
        # 添加文档信息
        structure_data["doc_name"] = doc_name
        structure_data["structure_type"] = structure_type.value
        structure_data["source_content"] = all_text
        
        return structure_data

    def _structure_analysis_general(self, all_text, structured_items, page_char_spans):
        """
        通用文档结构分析，仅提取原始文本块。
        :param all_text: 全部文本内容
        :param structured_items: 原始解析出的项目（文本、表格等）
        :param page_char_spans: 页面字符跨度
        :return: 包含基础结构信息的字典
        """
        structure_data = self._get_null_structure_data()
        structure_data["pages"] = {span["page"]: {"start": span["start"], "end": span["end"]} for span in page_char_spans}
        
        # 将原始项目转换为一个简单的、扁平的结构列表。
        # Chunker将使用这个列表和all_text来执行规则驱动的切片。
        nodes = []
        for item in structured_items:
            nodes.append({
                "type": item["type"],
                "content": item["content"],
                "start": item["start_offset"],
                "end": item["end_offset"],
                "page": item.get("page")
            })
        
        structure_data["structure"] = nodes
        return structure_data

# 示例使用代码（如果直接运行此文件）
if __name__ == "__main__":
    # 创建解析器实例
    parser = LegalDocParser()
    
    # 如果设置了默认文件路径，则尝试解析
    if DEFAULT_FILE_PATH and os.path.exists(DEFAULT_FILE_PATH):
        try:
            # 使用REGULATION类型进行解析（可根据实际情况调整）
            result = parser.parse_file(StructerType.REGULATION, "示例文档", DEFAULT_FILE_PATH)
            
            # 打印解析结果的简要信息
            print(f"解析成功，结构节点数: {len(result.get('structure', []))}")
            print(f"文档页数: {len(result.get('pages', {}))}")
            
            # 可选：将结果保存为JSON文件
            # with open("解析结果.json", "w", encoding="utf-8") as f:
            #     json.dump(result, f, ensure_ascii=False, indent=2)
            # print("解析结果已保存到解析结果.json")
            
        except Exception as e:
            print(f"解析出错: {str(e)}")
    else:
        print("请设置有效的DEFAULT_FILE_PATH以测试解析功能")
