import os
import sys
import sympy as sp
from google import genai
from google.genai import types

x, n = sp.symbols("x n", real=True)


def verify_limit(
    expr_str: str,
    var_name: str = "x",
    point_str: str = "oo",
    direction: str = "+-",
) -> dict:
    var = sp.Symbol(var_name, real=True)
    expr = sp.sympify(expr_str, locals={"x": x, "n": n})
    point = sp.sympify(point_str)

    result = {"expr": str(expr), "var": var_name, "point": str(point)}
    if point in (sp.oo, -sp.oo):
        result["limit"] = str(sp.limit(expr, var, point))
    elif direction in ("+", "-"):
        result["limit"] = str(sp.limit(expr, var, point, dir=direction))
    else:
        left = sp.limit(expr, var, point, dir="-")
        right = sp.limit(expr, var, point, dir="+")
        result["left"] = str(left)
        result["right"] = str(right)
        result["limit"] = (
            str(left) if left == right else "does not exist (one-sided limits differ)"
        )
    return result


def solve_limit(task: str) -> str:
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("Set the GEMINI_API_KEY environment variable before running.")

    client = genai.Client(api_key=api_key)
    system_prompt = (
        "Ты ИИ-агент по математическому анализу. "
        "Перед тем как дать ответ, обязательно вызови инструмент verify_limit. "
        "Затем перепиши условие без изменений, укажи тип неопределённости, "
        "распиши понятное пошаговое решение и сверь финал с выводом SymPy."
    )

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=task,
        config=types.GenerateContentConfig(
            system_instruction=system_prompt,
            tools=[verify_limit],
            temperature=0.1,
        ),
    )
    return response.text


if __name__ == "__main__":
    default_task = "Вычисли предел при x -> 0 выражения (sin(3*x)) / x"
    query = " ".join(sys.argv[1:]).strip() or default_task
    print(solve_limit(query))
