import re
import uuid
from typing import List, Dict, Optional, Any
from models.schemas import ChunkingRule, ChunkResult, SourceMetadata


class Document:
    """A simple class to represent a document to be chunked."""

    def __init__(self, doc_id: str, file_name: str, content: str, structure: List[Dict] = None):
        self.doc_id = doc_id
        self.file_name = file_name
        self.content = content
        self.structure = structure if structure else []


class Chunker:
    """
    文本分片器
    """

    def __init__(self, rule: ChunkingRule):
        self.rule = rule

    def chunk(self, document: Document) -> List[ChunkResult]:
        strategy_method = getattr(self, f"_chunk_by_{self.rule.strategy}", None)
        if not strategy_method:
            raise ValueError(f"不支持的分片策略: {self.rule.strategy}")

        return strategy_method(document, **self.rule.params)

    def _create_chunk_result(self, document: Document, text: str, metadata: dict) -> ChunkResult:
        """Universal helper to create a ChunkResult."""
        # 将元数据中的相关字段传递给 SourceMetadata
        source_metadata = SourceMetadata(
            file_name=document.file_name,
            doc_name=document.doc_id,  # Or a more descriptive name if available
            title_path=metadata.get("title_path"),
            chunkid_path=metadata.get("chunkid_path"),
            level=metadata.get("level"),
            level_name=metadata.get("level_name"),
            title=metadata.get("title")
        )

        return ChunkResult(
            chunk_id=metadata.get("chunk_id", str(uuid.uuid4())),
            source_document_id=document.doc_id,
            text=text,
            metadata=metadata,  # Keep the original metadata for other uses
            source_metadata=source_metadata
        )

    def _chunk_by_paragraph(self, document: Document, **params) -> List[ChunkResult]:
        paragraphs = re.split(r'\n{2,}', document.content)
        chunks = []
        for p in paragraphs:
            if p.strip():
                metadata = {"title": p.strip().split('\n', 1)[0]}
                chunks.append(self._create_chunk_result(document, p.strip(), metadata))
        return chunks

    def _chunk_by_hierarchical_regex(self, document: Document, **params) -> List[ChunkResult]:
        """
        Chunks a document based on a hierarchy of regular expressions.
        This final version builds paths during the tree traversal, as per user feedback.
        """
        hierarchy_levels = params.get('hierarchy_levels', [])
        skip_patterns_raw = params.get('skip_patterns', []) or []
        min_chunk_length = params.get('min_chunk_length')
        max_chunk_length = params.get('max_chunk_length')
        preserve_table_blocks = bool(params.get('preserve_table_blocks', False))
        skip_regexes = []
        for pat in skip_patterns_raw:
            try:
                skip_regexes.append(re.compile(pat))
            except Exception:
                continue
        if not hierarchy_levels:
            raise ValueError("Hierarchical regex strategy requires 'hierarchy_levels' in params.")

        hierarchy_levels.sort(key=lambda x: x['level'])
        compiled_levels: List[Dict[str, Any]] = []
        for lc in hierarchy_levels:
            rgx = lc.get('regex')
            try:
                creg = re.compile(rgx)
                compiled_levels.append({**lc, 'compiled_regex': creg})
            except Exception:
                continue

        class TempNode:
            def __init__(self, line: str, level: int, level_name: str, title: str):
                self.id = str(uuid.uuid4())
                self.line = line
                self.level = level
                self.level_name = level_name
                self.title = title
                self.children: List['TempNode'] = []
                self.parent: Optional['TempNode'] = None

            def get_full_text(self) -> str:
                child_texts = [child.get_full_text() for child in self.children]
                return "\n".join([self.line] + child_texts)

        lines = []
        for l in document.content.splitlines():
            s = l.strip()
            if s.startswith('\ufeff'):
                s = s[1:]
            if not s:
                continue
            if skip_regexes and any(r.match(s) for r in skip_regexes):
                continue
            lines.append(s)
        root_nodes: List[TempNode] = []
        parent_stack: List[TempNode] = []
        CONTENT_LEVEL = (max(h['level'] for h in compiled_levels) + 1) if compiled_levels else 1

        for line in lines:
            line_stripped = line.strip()
            if not line_stripped:
                continue

            matched_level = -1
            clean_title = ""
            level_name = ""

            for level_config in compiled_levels:
                match = level_config['compiled_regex'].match(line_stripped)
                if match:
                    matched_level = level_config['level']
                    level_name = level_config['name']
                    clean_title = next((g for g in match.groups() if g is not None), "").strip()
                    break

            current_level = matched_level if matched_level != -1 else CONTENT_LEVEL
            node = TempNode(line=line_stripped, level=current_level, level_name=level_name, title=clean_title)

            while parent_stack and parent_stack[-1].level >= current_level:
                parent_stack.pop()

            if parent_stack:
                parent = parent_stack[-1]
                parent.children.append(node)
                node.parent = parent
            else:
                root_nodes.append(node)

            parent_stack.append(node)

        final_chunks: List[ChunkResult] = []

        def create_chunks_from_tree(nodes: List[TempNode], parent_title_path: str = "", parent_chunkid_path: str = ""):
            for node in nodes:
                if node.level != CONTENT_LEVEL:
                    title_path = f"{parent_title_path}/{node.line}" if parent_title_path else node.line
                    chunkid_path = f"{parent_chunkid_path}/{node.id}" if parent_chunkid_path else node.id

                    metadata = {
                        "chunk_id": node.id,
                        "title": node.line,
                        "clean_title": node.title,
                        "level": node.level,
                        "level_name": node.level_name,
                        "parent_id": node.parent.id if node.parent else None,
                        "title_path": title_path,
                        "chunkid_path": chunkid_path
                    }
                    final_chunks.append(self._create_chunk_result(
                        document,
                        text=node.get_full_text(),
                        metadata=metadata
                    ))
                    create_chunks_from_tree(node.children, title_path, chunkid_path)
                else:  # Content nodes pass their parent's path down
                    create_chunks_from_tree(node.children, parent_title_path, parent_chunkid_path)

        create_chunks_from_tree(root_nodes)

        # Post-process for min/max chunk length and table preservation
        def _is_table_line(s: str) -> bool:
            if not s:
                return False
            if s.lstrip().startswith('|'):
                return True
            # header separator like |---|---|
            if '|' in s and set(s.strip('-:| ')) == set():
                return True
            return False

        def _split_text_respecting_tables(text: str, limit: int) -> List[str]:
            if not isinstance(limit, int) or limit <= 0 or len(text) <= limit:
                return [text]
            out: List[str] = []
            start = 0
            while start < len(text):
                end = min(start + limit, len(text))
                # choose a split at nearest newline
                slice_ = text[start:end]
                nl = slice_.rfind('\n')
                split_at = end
                if nl != -1:
                    candidate = start + nl
                    # avoid splitting inside table blocks
                    # look at the line around candidate
                    prev_line_start = text.rfind('\n', 0, candidate) + 1
                    line = text[prev_line_start:candidate].strip()
                    if not _is_table_line(line):
                        split_at = candidate
                # fallback forward search if previous was table line
                if split_at == end and end < len(text):
                    nl_forward = text.find('\n', end)
                    if nl_forward != -1:
                        line = text[end:nl_forward].strip()
                        if not _is_table_line(line):
                            split_at = nl_forward
                if split_at <= start:
                    split_at = end
                out.append(text[start:split_at])
                start = split_at
            return out

        # merge small chunks under same parent
        if isinstance(min_chunk_length, int) and min_chunk_length > 0 and len(final_chunks) > 1:
            merged: List[ChunkResult] = []
            i = 0
            while i < len(final_chunks):
                curr = final_chunks[i]
                if len(curr.text) >= min_chunk_length or i == len(final_chunks) - 1:
                    merged.append(curr)
                    i += 1
                    continue
                # attempt merge with next chunk if same parent
                next_chunk = final_chunks[i + 1]
                curr_parent = curr.metadata.get('parent_id')
                next_parent = next_chunk.metadata.get('parent_id')
                if curr_parent == next_parent:
                    combined_text = curr.text + "\n" + next_chunk.text
                    curr.text = combined_text
                    # keep metadata from curr; advance by skipping next
                    i += 2
                    merged.append(curr)
                else:
                    merged.append(curr)
                    i += 1
            final_chunks = merged

        # split oversized chunks respecting tables when requested
        if isinstance(max_chunk_length, int) and max_chunk_length > 0:
            adjusted: List[ChunkResult] = []
            for ch in final_chunks:
                parts = _split_text_respecting_tables(ch.text, max_chunk_length) if preserve_table_blocks else (
                    [ch.text] if len(ch.text) <= max_chunk_length else _split_text_respecting_tables(ch.text, max_chunk_length)
                )
                if len(parts) == 1:
                    adjusted.append(ch)
                else:
                    for idx, t in enumerate(parts):
                        new_md = dict(ch.metadata)
                        new_md['chunk_id'] = f"{ch.metadata.get('chunk_id','')}_{idx+1}"
                        adjusted.append(self._create_chunk_result(document, t, new_md))
            final_chunks = adjusted

        return final_chunks

    def _chunk_by_fixed_length(self, document: Document, **params) -> List[ChunkResult]:
        """
        按固定长度切分文本，支持重叠参数。

        Args:
            document: 待切分的文档
            **params: 切分参数
                - length: 每个块的字符数（必须大于0）
                - overlap: 相邻块之间的重叠字符数（默认为0，必须大于等于0且小于length）

        Returns:
            切分后的分块列表

        Raises:
            ValueError: 当参数无效时
        """
        # 获取参数并验证
        length = params.get('length')
        overlap = params.get('overlap', 0)

        if length is None or length <= 0:
            raise ValueError("'length' 参数必须大于0")
        if overlap < 0 or overlap >= length:
            raise ValueError("'overlap' 参数必须大于等于0且小于'length'")

        content = document.content
        chunks = []
        start_idx = 0
        chunk_num = 1

        # 当起始位置加上块长度小于等于内容长度时，继续切分
        while start_idx < len(content):
            # 计算当前块的结束位置
            end_idx = start_idx + length

            # 提取当前块文本
            chunk_text = content[start_idx:end_idx]

            # 创建元数据
            metadata = {
                "chunk_number": chunk_num,
                "start_index": start_idx,
                "end_index": end_idx,
                "length": len(chunk_text)
            }

            # 如果不是第一个块，添加前一个块的重叠信息
            if start_idx > 0:
                metadata["overlap_with_previous"] = overlap

            # 创建分块结果
            chunks.append(self._create_chunk_result(document, chunk_text, metadata))

            # 更新下一个块的起始位置
            start_idx += length - overlap
            chunk_num += 1

        return chunks
