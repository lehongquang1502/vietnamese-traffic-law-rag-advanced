import os
import re

from src.generation.prompts import SYSTEM, prompt

UNKNOWN = "Chưa đủ căn cứ trong tài liệu để trả lời câu hỏi này."


def citation(match: dict) -> str:
    meta = match["child"]["metadata"]
    parts = [meta["document_id"], f"Điều {meta['article_id']}"]
    for label, key in (("Khoản", "clause_id"), ("Điểm", "point_id")):
        if meta[key]:
            parts.append(f"{label} {meta[key]}")
    return ", ".join(parts)


def answer(query: str, matches: list[dict], use_llm: bool = False) -> str:
    if not matches:
        return UNKNOWN
    if not use_llm:
        best = matches[0]
        return f"Trích văn bản — {citation(best)}\n\n{best['parent']['text']}"
    from google import genai
    from google.genai import types

    key = os.getenv("GEMINI_API_KEY")
    if not key:
        raise ValueError("Set GEMINI_API_KEY to enable Gemini")
    client = genai.Client(api_key=key)
    result = client.models.generate_content(
        model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
        contents=prompt(query, matches),
        config=types.GenerateContentConfig(system_instruction=SYSTEM, temperature=0),
    )
    text = result.text or ""
    sources = list(dict.fromkeys(int(n) for n in re.findall(r"\[(\d+)\]", text)))
    if not sources or any(n < 1 or n > len(matches) for n in sources):
        return UNKNOWN
    references = []
    for n in sources:
        meta = matches[n - 1]["parent"]["metadata"]
        label = f"{meta['document_id']}, Điều {meta['article_id']}"
        if meta["clause_id"]:
            label += f", Khoản {meta['clause_id']}"
        references.append(f"[{n}] {label}")
    return text + "\n\n" + "\n".join(references)
