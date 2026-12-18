import os
import re
import sys
import sympy as sp
from sympy.parsing.sympy_parser import (
    parse_expr,
    standard_transformations,
    implicit_multiplication_application,
    convert_xor,
)
from google import genai
from google.genai import types

TRANSFORMATIONS = standard_transformations + (
    implicit_multiplication_application,
    convert_xor,
)

SAFE_LOCALS = {
    "sin": sp.sin,
    "cos": sp.cos,
    "tan": sp.tan,
    "cot": sp.cot,
    "asin": sp.asin,
    "acos": sp.acos,
    "atan": sp.atan,
    "sinh": sp.sinh,
    "cosh": sp.cosh,
    "tanh": sp.tanh,
    "exp": sp.exp,
    "log": sp.log,
    "ln": sp.log,
    "sqrt": sp.sqrt,
    "Abs": sp.Abs,
    "abs": sp.Abs,
    "pi": sp.pi,
    "E": sp.E,
    "e": sp.E,
    "oo": sp.oo,
    "inf": sp.oo,
}


def _safe_parse(text: str, local_vars: dict) -> sp.Expr:
    cleaned = text.strip().replace("^", "**")
    if "__" in cleaned or "import" in cleaned or "lambda" in cleaned:
        raise ValueError("Недопустимые конструкции во входной строке.")
    allowed = {**SAFE_LOCALS, **local_vars}
    return parse_expr(
        cleaned,
        local_dict=allowed,
        global_dict={"__builtins__": {}},
        transformations=TRANSFORMATIONS,
        evaluate=True,
    )


def _format_limit_value(val: sp.Expr) -> str:
    if isinstance(val, sp.AccumBounds) or val.has(sp.AccumBounds):
        return "does not exist (oscillates / bounded oscillation)"
    if val is sp.nan:
        return "does not exist (undefined)"
    return str(val)


def verify_limit(
    expr_str: str,
    var_name: str = "x",
    point_str: str = "oo",
    direction: str = "+-",
    is_sequence: bool = False,
) -> dict:
    """Вычисляет и проверяет предел функции или числовой последовательности через SymPy."""
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", var_name):
        return {"status": "error", "error": f"Некорректное имя переменной: {var_name}"}

    try:
        seq_mode = is_sequence or (var_name == "n" and point_str.strip() in ("oo", "+oo", "inf"))
        var = sp.Symbol(var_name, integer=True, positive=True) if seq_mode else sp.Symbol(var_name, real=True)

        expr = _safe_parse(expr_str, {var_name: var})
        point = _safe_parse(point_str, {var_name: var})

        result = {
            "status": "ok",
            "expr": str(expr),
            "var": var_name,
            "point": str(point),
            "is_sequence": seq_mode,
        }

        if seq_mode and point == sp.oo:
            lim_val = sp.limit_seq(expr, var)
            if lim_val is None or lim_val.has(sp.Limit):
                lim_val = sp.limit(expr, var, sp.oo)
            result["limit"] = _format_limit_value(lim_val)
            return result

        if point in (sp.oo, -sp.oo):
            lim_val = sp.limit(expr, var, point)
            result["limit"] = _format_limit_value(lim_val)
            return result

        if direction in ("+", "-"):
            lim_val = sp.limit(expr, var, point, dir=direction)
            result["direction"] = direction
            result["limit"] = _format_limit_value(lim_val)
            return result

        left = sp.limit(expr, var, point, dir="-")
        right = sp.limit(expr, var, point, dir="+")
        left_str = _format_limit_value(left)
        right_str = _format_limit_value(right)
        result["left"] = left_str
        result["right"] = right_str

        if "does not exist" in left_str or "does not exist" in right_str:
            result["limit"] = "does not exist (one-sided limit does not exist)"
        elif left == right:
            result["limit"] = left_str
        else:
            result["limit"] = "does not exist (one-sided limits differ)"

        return result

    except Exception as exc:
        return {"status": "error", "error": str(exc)}


def solve_limit(task: str, max_retries: int = 2) -> dict:
    """Решает задачу на предел с обязательной символьной верификацией через SymPy."""
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("Set the GEMINI_API_KEY environment variable before running.")

    client = genai.Client(api_key=api_key)
    system_prompt = (
        "Ты ИИ-агент по математическому анализу. "
        "Твоя задача — строго вычислить и объяснить предел. "
        "ПРАВИЛО 1: Ты ОБЯЗАН вызвать инструмент verify_limit перед формулировкой ответа. "
        "Если задача про числовую последовательность (например, n -> oo), передай is_sequence=True. "
        "ПРАВИЛО 2: В ответе укажи: 1) исходное условие, 2) тип неопределённости (если есть), "
        "3) пошаговое аналитическое решение, 4) итоговый ответ, строго совпадающий с verify_limit. "
        "Если verify_limit вернул 'does not exist', объясни причину расходимости."
    )

    last_error = None
    for attempt in range(max_retries + 1):
        try:
            prompt = task
            if attempt > 0:
                prompt += "\n[Системное напоминание: обязательно вызови функцию verify_limit для проверки!]"

            response = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    tools=[verify_limit],
                    automatic_function_calling=types.AutomaticFunctionCallingConfig(
                        disable=False,
                        maximum_remote_calls=3,
                    ),
                    temperature=0.1,
                ),
            )

            called_verify = False
            if response.automatic_function_calling_history:
                for item in response.automatic_function_calling_history:
                    for part in getattr(item, "parts", []) or []:
                        fn_call = getattr(part, "function_call", None)
                        if fn_call and fn_call.name == "verify_limit":
                            called_verify = True

            if called_verify and response.text:
                return {
                    "verified": True,
                    "attempts": attempt + 1,
                    "answer": response.text,
                }
            last_error = "Модель не вызвала инструмент verify_limit."

        except Exception as exc:
            last_error = f"Ошибка API: {exc}"

    return {
        "verified": False,
        "attempts": max_retries + 1,
        "answer": f"Не удалось получить верифицированный ответ. Причина: {last_error}",
    }


if __name__ == "__main__":
    default_task = "Вычисли предел при x -> 0 выражения (sin(3*x)) / x"
    query = " ".join(sys.argv[1:]).strip() or default_task
    res = solve_limit(query)
    print(f"[Verified: {res['verified']}, Attempts: {res['attempts']}]\n")
    print(res["answer"])
