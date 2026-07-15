#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文档读取模块 - 支持多种格式文档读取

支持读取：
  - .txt 纯文本
  - .md   Markdown
  - .pdf  PDF
  - .docx Word文档
"""

import re
import logging
from pathlib import Path
from typing import Tuple, Optional, List, Dict, Any

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def read_text_file(file_path: str) -> str:
    """
    读取文本文件

    Args:
        file_path: 文件路径

    Returns:
        文件内容
    """
    with open(file_path, 'r', encoding='utf-8') as f:
        return f.read()


def read_markdown_file(file_path: str) -> Tuple[str, List[Dict[str, Any]]]:
    """
    读取Markdown文件，保留结构信息

    Args:
        file_path: 文件路径

    Returns:
        Tuple[内容, 标题列表]
    """
    with open(file_path, 'r', encoding='utf-8') as f:
        content = f.read()

    # 提取所有标题
    headers: List[Dict[str, Any]] = []
    MARKDOWN_HEADER_PATTERN = re.compile(r'^(#{1,6})\s+(.+)', re.MULTILINE)

    for match in MARKDOWN_HEADER_PATTERN.finditer(content):
        level = len(match.group(1))
        title = match.group(2).strip()
        headers.append({
            'level': level,
            'title': title,
            'position': match.start()
        })

    return content, headers


def read_pdf_file(file_path: str) -> Tuple[Optional[str], List]:
    """
    读取PDF文件

    Args:
        file_path: 文件路径

    Returns:
        Tuple[内容, 附件列表]
    """
    try:
        from pypdf import PdfReader

        reader = PdfReader(file_path)
        text_parts: List[str] = []
        total_pages = len(reader.pages)
        logger.info(f"PDF文件共 {total_pages} 页")

        for i, page in enumerate(reader.pages):
            try:
                text = page.extract_text()
                if text:
                    # 清理空白
                    text = re.sub(r'\n{3,}', '\n\n', text)
                    text = text.strip()
                    if text:
                        text_parts.append(f"[Page {i + 1}]\n{text}")
            except Exception as e:
                logger.warning(f"读取第 {i + 1} 页时出错: {e}")
                continue

        full_text = '\n\n'.join(text_parts)

        if not full_text:
            logger.warning(f"PDF文件 {file_path} 未提取到文本内容")
            return None, []

        return full_text, []

    except ImportError:
        print("⚠️  需要安装 pypdf: pip install pypdf")
        return None, []
    except Exception as e:
        logger.error(f"读取PDF文件失败: {e}")
        return None, []


def read_docx_file(file_path: str) -> Optional[str]:
    """
    读取Word文档

    Args:
        file_path: 文件路径

    Returns:
        文档内容，如果失败返回None
    """
    try:
        from docx import Document

        doc = Document(file_path)
        text_parts: List[str] = []

        for para in doc.paragraphs:
            if para.text:
                text_parts.append(para.text)

        return '\n'.join(text_parts)

    except ImportError:
        print("⚠️  需要安装 python-docx: pip install python-docx")
        return None
    except Exception as e:
        logger.error(f"读取Word文件失败: {e}")
        return None


def read_document(file_path: str) -> Tuple[Optional[str], str, List]:
    """
    根据文件扩展名读取文档内容

    Args:
        file_path: 文件路径

    Returns:
        Tuple[内容, 扩展名, 附件信息/标题列表]
    """
    ext = Path(file_path).suffix.lower()

    readers: Dict[str, Any] = {
        '.txt': read_text_file,
        '.md': read_markdown_file,
        '.pdf': read_pdf_file,
        '.docx': read_docx_file,
    }

    if ext not in readers:
        print(f"⚠️  不支持的格式: {ext}")
        return None, ext, []

    # 对于markdown
    if ext == '.md':
        content, headers = readers[ext](file_path)
        return content, ext, headers

    # 对于txt/pdf/docx
    content = readers[ext](file_path)
    if content is None:
        return None, ext, []

    return content, ext, []
