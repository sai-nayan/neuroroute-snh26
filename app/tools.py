from __future__ import annotations

import ast
import math
import operator
import re
import time
from typing import Any


_ALLOWED_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}

_ALLOWED_FUNCS = {
    "round": round,
    "abs": abs,
    "min": min,
    "max": max,
    "sqrt": math.sqrt,
    "log": math.log,
    "log10": math.log10,
}


def _eval_ast(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_ast(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_OPS:
        return _ALLOWED_OPS[type(node.op)](_eval_ast(node.left), _eval_ast(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_OPS:
        return _ALLOWED_OPS[type(node.op)](_eval_ast(node.operand))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _ALLOWED_FUNCS:
        args = [_eval_ast(a) for a in node.args]
        return float(_ALLOWED_FUNCS[node.func.id](*args))
    raise ValueError(f"Unsupported expression node: {type(node).__name__}")


def safe_calculate(expression: str) -> dict[str, Any]:
    """Safely evaluate arithmetic expressions without eval()."""
    start = time.perf_counter()
    cleaned = expression.strip().replace("^", "**")
    try:
        tree = ast.parse(cleaned, mode="eval")
        result = _eval_ast(tree)
        latency = round((time.perf_counter() - start) * 1000, 2)
        return {
            "tool": "safe_calculator",
            "expression": cleaned,
            "result": round(result, 6),
            "success": True,
            "latency_ms": latency,
        }
    except Exception as exc:
        latency = round((time.perf_counter() - start) * 1000, 2)
        return {
            "tool": "safe_calculator",
            "expression": cleaned,
            "error": str(exc),
            "success": False,
            "latency_ms": latency,
        }


def extract_and_run_tools(query: str) -> list[dict[str, Any]]:
    """Detect math expressions or financial/ROI formulas in the query and run tools."""
    outputs: list[dict[str, Any]] = []
    start = time.perf_counter()

    # Look for explicit arithmetic expressions like (1200 * 12) / 0.15 or 250 * 149
    expr_matches = re.findall(r"[\d\.\(\)\s]+[\+\-\*\/\^%][\d\.\(\)\s\+\-\*\/\^%]+", query)
    seen: set[str] = set()
    for raw in expr_matches:
        candidate = raw.strip()
        if len(candidate) >= 3 and any(ch.isdigit() for ch in candidate) and candidate not in seen:
            seen.add(candidate)
            res = safe_calculate(candidate)
            if res["success"]:
                outputs.append(res)

    # Also detect percentage / ROI / churn calculations if present
    lower = query.lower()
    if not outputs and ("roi" in lower or "churn" in lower or "break-even" in lower or "cac" in lower):
        nums = [float(x) for x in re.findall(r"\b\d+(?:\.\d+)?\b", query)]
        if len(nums) >= 2:
            # Provide helpful structured quantitative breakdown
            outputs.append(
                {
                    "tool": "financial_metrics_helper",
                    "extracted_numbers": nums[:6],
                    "note": "Extracted numerical parameters for quantitative verification.",
                    "success": True,
                    "latency_ms": round((time.perf_counter() - start) * 1000, 2),
                }
            )

    return outputs
