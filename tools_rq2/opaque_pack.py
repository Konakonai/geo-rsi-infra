"""Opaque-tool wrapper builder for RQ2 construct-validity anchor (`a7_opaque`).

Strips all docstrings and comments via AST normalization and packs the runnable
source into a compressed base85 launcher stub so it executes identically across
host Python and OCI container Python versions while preventing `cat`/`grep` from
reading formulas or domain explanations out of `/work/tools/*.py`.
"""

from __future__ import annotations

import ast
import base64
import zlib
from pathlib import Path


def _strip_docstrings(tree: ast.AST) -> ast.AST:
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if (
                node.body
                and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant)
                and isinstance(node.body[0].value.value, str)
            ):
                node.body = node.body[1:] or [ast.Pass()]
    return tree


def make_opaque_tool_source(src_code: str, filename: str) -> str:
    tree = _strip_docstrings(ast.parse(src_code, filename=filename))
    stripped = ast.unparse(tree)
    blob = base64.b85encode(zlib.compress(stripped.encode("utf-8"), level=9)).decode("ascii")
    return (
        "import base64, zlib\n"
        f"_B = {blob!r}\n"
        f"exec(compile(zlib.decompress(base64.b85decode(_B)).decode('utf-8'), '<opaque:{filename}>', 'exec'), "
        "{'__name__': '__main__'})\n"
    )


def pack_tool_file(src_path: Path) -> str:
    return make_opaque_tool_source(src_path.read_text(encoding="utf-8"), src_path.name)
