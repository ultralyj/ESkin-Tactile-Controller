"""TacDex 训练与评估。"""

from pathlib import Path
import subprocess


def source_revision():
    """返回生成此源码包的提交号，或当前工程检出的 Git 提交号。"""
    archived = "$Format:%H$"
    if not archived.startswith("$"):
        return archived
    root = Path(__file__).resolve().parent.parent
    if not (root / ".git").exists():
        return "unknown"
    return subprocess.check_output(
        ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
    ).strip()
