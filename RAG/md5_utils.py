#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MD5校验模块 - 文件完整性验证

提供文件的MD5值计算、存储和验证功能，用于避免重复上传文档
"""

import os
from hashlib import md5
from typing import Set
from config import md5_path


def get_file_md5(file_path: str) -> str:
    """
    获取文件的MD5值

    Args:
        file_path: 文件路径

    Returns:
        MD5哈希值（十六进制字符串）
    """
    md5_obj = md5()
    with open(file_path, 'rb') as f:
        md5_obj.update(f.read())
    return md5_obj.hexdigest()


def check_md5(md5_hash: str) -> bool:
    """
    检查MD5是否已存在于记录中

    Args:
        md5_hash: MD5哈希值

    Returns:
        如果已存在返回True，否则返回False
    """
    if not os.path.exists(md5_path):
        return False

    with open(md5_path, 'r', encoding='utf-8') as f:
        for line in f.readlines():
            if line.strip() == md5_hash:
                return True

    return False


def save_md5(md5_hash: str) -> None:
    """
    保存MD5到记录文件

    Args:
        md5_hash: MD5哈希值
    """
    with open(md5_path, 'a', encoding='utf-8') as f:
        f.write(md5_hash + '\n')


def load_existing_md5s() -> Set[str]:
    """
    加载所有已存在的MD5值

    Returns:
        MD5值集合
    """
    if not os.path.exists(md5_path):
        return set()

    with open(md5_path, 'r', encoding='utf-8') as f:
        return {line.strip() for line in f if line.strip()}


def clear_md5_record() -> None:
    """清除MD5记录文件"""
    if os.path.exists(md5_path):
        os.remove(md5_path)
