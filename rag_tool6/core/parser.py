import os
import io
import sys

from paddleocr import PaddleOCR
import json
import base64
from PIL import Image
import re
from enum import Enum
from collections import defaultdict
from typing import List, Dict, Optional, Any
import pandas as pd
import numpy as np
from docx2pdf import convert
import pdfplumber
import config as config

# 大模型API配置
from core.llm_processor import LLMProcessor
from models.schemas import VectorEnrichmentRule

LLM_MODEL = config.LLM_MODEL
LLM_API_KEY = config.LLM_API_KEY
LLM_BASE_URL = config.LLM_BASE_URL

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

class DocumentParser:
    def __init__(self, api_key=LLM_API_KEY, base_url=LLM_BASE_URL, model=LLM_MODEL):
        # self.ocr = PaddleOCR(use_angle_cls=True, lang='ch', show_log=False, ocr_version='PP-OCRv3')
        dummy_rule = VectorEnrichmentRule(prompt="", output_schema={}, vectorize_fields=[])
        self.llm_processor = LLMProcessor(rule=dummy_rule, api_key=api_key, base_url=base_url, model=model)

    def parse(self, file_path: str, structer_type: StructerType = StructerType.REGULATION) -> Dict[str, Any]:
        """
        The main parsing entry point, which now dispatches to the correct parser
        and returns a structured dictionary instead of a flat string.
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"文件不存在: {file_path}")

        doc_name = os.path.basename(file_path)
        ext = str(os.path.splitext(file_path)[1]).lower()
        
        if ext == '.pdf':
            return self.parse_pdf(structer_type, doc_name, file_path)
        elif ext in ['.docx', '.doc']:
            return self.parse_word(structer_type, doc_name, file_path)
        elif ext in ['.xlsx', '.xls']:
            return self.parse_excel(structer_type, doc_name, file_path)
        elif ext in ['.png', '.jpg', '.jpeg']:
            return self.parse_image(structer_type, doc_name, file_path)
        else:
            # Fallback for .txt or other text-based formats
            with open(file_path, 'r', encoding='utf-8') as f:
                all_text = f.read()
            return self._determine_document_type(structer_type, doc_name, all_text, [], [])


    def _get_null_structure_data(self):
        return {"structure": [], "pages": {}, "source_content": ""}

    def is_contains_txt_table(self, text: str) -> bool:
        processed_lines = []
        for l in text.splitlines():
            line_content = l.strip()
            if line_content.startswith('\ufeff'):
                line_content = line_content[1:]
            if line_content:
                processed_lines.append(line_content)

        lines = processed_lines
        if not lines:
            return False

        multi_column_line_count = 0
        for line in lines:
            parts = re.split(r'\s{2,}', line)
            if len(parts) >= MIN_COLUMNS_PER_LINE_THRESHOLD:
                multi_column_line_count += 1
        
        if multi_column_line_count >= MIN_MULTI_COLUMN_LINES_THRESHOLD:
            return True

        if len(lines) >= 2: 
            date_pat = re.compile(r'^\d{4}\s*年.*月.*日')
            date_line_count = 0
            for l_for_date_check in lines:
                if date_pat.match(l_for_date_check):
                    date_line_count += 1
            if date_line_count >= 2:
                return True
        return False

    def parse_txttable_llm(self, table_content):
        messages=[
            {"role": "system", "content": "你是一名擅长识别文本内容的助手，能够提取文本中的各种内容及表格信息。"},
            {
                "role": "user",
                "content": f"请注意判断和识别给定文本中是否存在一个或多个表格，那些可能没有明显外部或内部边框线，但通过内容对齐和固定间距形成逻辑表格结构这些也应被视为表格。如果存在请用markdown格式替换表格及表格内容，其它内容不变，尤其注意多个表格情况下的表格划分，最终返回所有内容的markdown格式文本:``` {table_content} ```"
            }
        ]
        result_content = self.llm_processor._call_llm_api(messages, max_tokens=20000)
        result_content = result_content.replace("```markdown", "").replace("```", "")
        return result_content

    def parse_image_llm(self, image_base64):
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
        image_text = self.llm_processor._call_llm_api(messages, max_tokens=1000)
        image_text = image_text.replace("```markdown", "").replace("```", "")
        return image_text

    def parse_pdf(self, structure_type, doc_name, file_path):
        all_text = ""
        structured_items = []
        page_char_spans = []
        current_char_offset = 0

        with pdfplumber.open(file_path) as pdf:
            for page_num, page in enumerate(pdf.pages, start=1):
                page_content_added_length = 0
                text_content = page.extract_text()
                if text_content:
                    if(self.is_contains_txt_table(text_content)):
                        text_content = self.parse_txttable_llm(text_content)
                    chunk_to_add = text_content + "\n"
                    all_text += chunk_to_add
                    structured_items.append({'type': 'text', 'content': text_content, 'page': page_num, 'start_offset': current_char_offset, 'end_offset': current_char_offset + len(chunk_to_add) -1 })
                    page_content_added_length += len(chunk_to_add)
                
                # ... (rest of the detailed parsing logic from LegalDocParser) ...
                
                if page_content_added_length > 0:
                    page_char_spans.append({'page': page_num, 'start': current_char_offset, 'end': current_char_offset + page_content_added_length - 1})
                    current_char_offset += page_content_added_length
        return self._determine_document_type(structure_type, doc_name, all_text, structured_items, page_char_spans)

    def word_to_pdf(self, input_docx, output_pdf=None):
        try:
            if not os.path.exists(input_docx):
                raise FileNotFoundError(f"Word 文件不存在: {input_docx}")
            if output_pdf is None:
                output_dir = os.path.dirname(input_docx)
                output_name = os.path.splitext(os.path.basename(input_docx))[0] + ".pdf"
                output_pdf = os.path.join(output_dir, output_name)
            convert(input_docx, output_pdf)
            return output_pdf
        except Exception as e:
            print(f"转换失败: {str(e)}")
            return ''

    def parse_word(self, structure_type, doc_name, file_path):
        pdf_file_path = self.word_to_pdf(file_path)
        if pdf_file_path:
            return self.parse_pdf(structure_type, doc_name, pdf_file_path)
        else:
            return self._get_null_structure_data()

    def parse_excel(self, structure_type, doc_name, file_path):
        all_text = ""
        structured_items = []
        xls = pd.ExcelFile(file_path)
        for sheet_name in xls.sheet_names:
            df = pd.read_excel(xls, sheet_name)
            table_markdown = df.to_markdown(index=False)
            all_text += f"# 工作表: {sheet_name}\n{table_markdown}\n\n"
            structured_items.append({'type': 'table','content': table_markdown,'sheet_name': sheet_name,'start_offset': len(all_text) - len(table_markdown) - 2,'end_offset': len(all_text) - 2})
        page_char_spans = [{'page': 1, 'start': 0, 'end': len(all_text) - 1}]
        return self._determine_document_type(structure_type, doc_name, all_text, structured_items, page_char_spans)

    def parse_image(self, structure_type, doc_name, file_path):
        all_text = ""
        structured_items = []
        try:
            with open(file_path, 'rb') as img_file:
                image_base64 = base64.b64encode(img_file.read()).decode("utf-8")
            ocr_text = self.parse_image_llm(image_base64)
            if ocr_text:
                all_text = ocr_text + "\n"
                structured_items.append({'type': 'image_llm', 'content': ocr_text, 'page': 1, 'start_offset': 0, 'end_offset': len(all_text) - 1})
        except Exception as e:
            print(f"图片解析错误: {str(e)}")
        page_char_spans = [{'page': 1, 'start': 0, 'end': len(all_text) - 1}]
        return self._determine_document_type(structure_type, doc_name, all_text, structured_items, page_char_spans)

    def _determine_document_type(self, structure_type, doc_name, all_text, structured_items, page_char_spans):
        if structure_type == StructerType.REGULATION:
            structure_data = self._structure_analysis_with_patterns(all_text)
        else:
            structure_data = self._structure_analysis_general(all_text, structured_items, page_char_spans)
        
        structure_data["doc_name"] = doc_name
        structure_data["structure_type"] = structure_type.value
        structure_data["source_content"] = all_text
        return structure_data

    def _structure_analysis_general(self, all_text, structured_items, page_char_spans):
        structure_data = self._get_null_structure_data()
        structure_data["pages"] = {span["page"]: {"start": span["start"], "end": span["end"]} for span in page_char_spans}
        nodes = []
        for item in structured_items:
            node = {"type": item["type"],"content": item["content"],"start": item["start_offset"],"end": item["end_offset"]}
            if "page" in item:
                node["page"] = item["page"]
            if "table_idx" in item:
                node["table_idx"] = item["table_idx"]
            nodes.append(node)
        structure_data["structure"] = nodes
        return structure_data

    def _structure_analysis_with_patterns(self, all_text):
        structure_data = self._get_null_structure_data()
        structure_data["structure"] = self._analyze_structure_from_text(all_text)
        return structure_data

    def _analyze_structure_from_text(self, text: str) -> List[Dict]:
        nodes = []
        current_chapter = None
        current_article = None
        current_sub_article = None
        chapter_pattern = re.compile(r"^\s*第\s*[一二三四五六七八九十百]+\s*章\s*(.*)", re.MULTILINE)
        article_pattern = re.compile(r"^\s*第\s*[一二三四五六七八九十百]+\s*条\s*(.*)", re.MULTILINE)
        sub_article_pattern = re.compile(r"^\s*（[一二三四五六七八九十百]+）\s*(.*)|^\s*\([一二三四五六七八九十百]+\)\s*(.*)", re.MULTILINE)
        lines = text.split('\n')
        buffer = ""
        last_pos = 0
        for line in lines:
            chapter_match = chapter_pattern.match(line)
            article_match = article_pattern.match(line)
            sub_article_match = sub_article_pattern.match(line)
            if chapter_match:
                if buffer.strip():
                    nodes.append(self._create_paragraph_node(buffer, text.find(buffer, last_pos), current_chapter, current_article, current_sub_article))
                current_chapter = chapter_match.group(0).strip()
                current_article = None 
                current_sub_article = None
                nodes.append({"type": "chapter","content": current_chapter,"start": text.find(line, last_pos),"end": text.find(line, last_pos) + len(line),"level": 1})
                last_pos = text.find(line, last_pos) + len(line)
                buffer = ""
            elif article_match:
                if buffer.strip():
                    nodes.append(self._create_paragraph_node(buffer, text.find(buffer, last_pos), current_chapter, current_article, current_sub_article))
                current_article = article_match.group(0).strip()
                current_sub_article = None
                nodes.append({"type": "article","content": current_article,"start": text.find(line, last_pos),"end": text.find(line, last_pos) + len(line),"level": 2,"parent": current_chapter})
                last_pos = text.find(line, last_pos) + len(line)
                buffer = ""
            elif sub_article_match:
                if buffer.strip():
                    nodes.append(self._create_paragraph_node(buffer, text.find(buffer, last_pos), current_chapter, current_article, current_sub_article))
                current_sub_article = sub_article_match.group(0).strip()
                nodes.append({"type": "sub-article","content": current_sub_article,"start": text.find(line, last_pos),"end": text.find(line, last_pos) + len(line),"level": 3,"parent": current_article})
                last_pos = text.find(line, last_pos) + len(line)
                buffer = ""
            else:
                buffer += line + "\n"
        if buffer.strip():
            nodes.append(self._create_paragraph_node(buffer, text.find(buffer, last_pos), current_chapter, current_article, current_sub_article))
        return nodes

    def _create_paragraph_node(self, content: str, start_pos: int, chapter: Optional[str], article: Optional[str], sub_article: Optional[str]) -> Dict:
        return {"type": "paragraph","content": content.strip(),"start": start_pos,"end": start_pos + len(content),"context": {"chapter": chapter,"article": article,"sub-article": sub_article}}
