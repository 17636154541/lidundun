#!/usr/bin/env python3
"""
PDF 关键字检索脚本（返回页+句子）
功能：读取 PDF 文字内容，分页再分句，模糊匹配关键字，
      打印总句子数，并输出每个匹配所在的页全文与匹配句子。
"""

import re
import sys

try:
    import fitz  # PyMuPDF
except ImportError:
    print("请先安装 PyMuPDF: pip install PyMuPDF")
    sys.exit(1)


def extract_text_from_pdf(pdf_path: str) -> str:
    """从 PDF 文件中提取全部文字，保留换行以辅助页分割。"""
    doc = fitz.open(pdf_path)
    full_text = []
    for page in doc:
        text = page.get_text("text")
        if text:
            full_text.append(text)
    doc.close()
    return "\n".join(full_text)


def split_into_paragraphs(text: str) -> list[str]:
    """
    将文本分割为页。
    优先按连续空行分割；若只得到一个大段，则按句子标点进一步切分。
    """
    paragraphs = re.split(r"\n\s*\n", text)
    paragraphs = [p.strip() for p in paragraphs if p.strip()]

    if len(paragraphs) <= 1 and text.strip():
        raw_sentences = re.split(r"(?<=[。！？；\n])\s*", text)
        paragraphs = [s.strip() for s in raw_sentences if s.strip()]

    return paragraphs


def split_into_sentences(paragraph: str) -> list[str]:
    """
    将页文本分割为句子。
    以句号、问号、感叹号、分号作为句子边界，
    并处理引号、括号等，避免断在右引号前。
    """
    text = paragraph.replace('\n', ' ').replace('\r', ' ')
    sentences = re.split(r'(?<=[。！？；])(?![”\'）\)])\s*', text)
    return [s.strip() for s in sentences if s.strip()]


def search_keyword_in_sentences(paragraphs: list[str], keyword: str) -> list[dict]:
    """
    在每个页中分句，模糊匹配关键字。
    返回匹配结果列表，每个元素包含：
        para_index : 页序号
        para_text  : 页完整文本
        sent_index : 页内句子序号
        sent_text  : 匹配到的句子
    """
    escaped = re.escape(keyword)
    pattern = re.compile(f".*{escaped}.*", re.IGNORECASE)

    results = []
    for p_idx, para in enumerate(paragraphs):
        sentences = split_into_sentences(para)
        for s_idx, sent in enumerate(sentences):
            if pattern.search(sent):
                results.append({
                    "para_index": p_idx,
                    "para_text": para,
                    "sent_index": s_idx,
                    "sent_text": sent
                })
    return results


def main():
    # ====== 在此处修改文件路径和关键字 ======
    file_path = r"D:\WORK_temporary_file\同花顺：董事监事和高级管理人员所持本公司股份及其变动管理制度.pdf"
    keyword = "股份管理"
    # =====================================

    print(f"正在读取 PDF: {file_path}")
    try:
        full_text = extract_text_from_pdf(file_path)
    except Exception as e:
        print(f"读取 PDF 失败: {e}")
        sys.exit(1)

    if not full_text.strip():
        print("警告：PDF 中未提取到任何文字内容（可能是扫描版图片PDF）。")
        sys.exit(0)

    paragraphs = split_into_paragraphs(full_text)

    # 统计总句子数
    total_sentences = 0
    for para in paragraphs:
        total_sentences += len(split_into_sentences(para))

    print(f"共分割为 {len(paragraphs)} 个页，{total_sentences} 个句子")

    print(f"搜索关键字: {keyword}（模糊匹配）")
    results = search_keyword_in_sentences(paragraphs, keyword)

    if not results:
        print("未找到匹配内容。")
        return

    print(f"\n找到 {len(results)} 处匹配：\n")
    for i, r in enumerate(results, 1):
        print(f"{'='*60}")
        print(f"匹配 {i}：")
        print(f"所在页 {r['para_index']} ：")
        print(r["para_text"])
        print(f"\n匹配句子 (句子 {r['sent_index']})：>>> {r['sent_text']}")
        print()


if __name__ == "__main__":
    main()