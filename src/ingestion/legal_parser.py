import json
import re
from pathlib import Path

from pypdf import PdfReader

LINE_PATTERNS = {
    "chapter": re.compile(r"Chương[ \t]+([IVXLCDM]+)(?=[ \t]|$)"),
    "section": re.compile(r"Mục[ \t]+([0-9]+)\.?(?=[ \t]|$)"),
    "article": re.compile(r"Điều[ \t]+([0-9]+)\.(?=[ \t]|$)"),
    "clause": re.compile(r"([0-9]+)\.(?=[ \t]|$)"),
    "point": re.compile(r"([a-zđ])\)(?=[ \t]|$)"),
}


def classify_line(line: str) -> tuple[str, str | None, str]:
    """Return the line type, unit identifier, and content."""
    line = line.strip(" \t")
    for line_type, pattern in LINE_PATTERNS.items():
        match = pattern.match(line)
        if match:
            content = line[match.end() :].lstrip(" \t")

            if line_type == "section" and LINE_PATTERNS["chapter"].match(content):
                return "text", None, line
            return line_type, match.group(1), content

    return "text", None, line


def parse_lines(lines: list[str]) -> list[dict]:
    """Build chapters, their section labels, and the article trees."""
    chapters = []
    current_chapter = None
    current_section = None
    current_article = None
    current_clause = None
    current_point = None

    for line in lines:
        line_type, unit_id, content = classify_line(line)

        if current_chapter is None and line_type in ("section", "article"):
            current_chapter = {"id": "", "text": "", "sections": [], "articles": []}
            chapters.append(current_chapter)
        if line_type == "clause" and current_article is None:
            raise ValueError(f"Clause without an article: {line}")
        if line_type == "point" and current_clause is None:
            raise ValueError(f"Point without a clause: {line}")

        if line_type == "chapter":
            current_chapter = {
                "id": unit_id,
                "text": content,
                "sections": [],
                "articles": [],
            }
            chapters.append(current_chapter)
            current_article = current_section = current_clause = current_point = None
        elif line_type == "section":
            current_section = {"id": unit_id, "text": content}
            current_chapter["sections"].append(current_section)
            current_article = current_clause = current_point = None
        elif line_type == "article":
            current_article = {
                "id": unit_id,
                "text": content,
                "clauses": [],
                "section_id": (current_section or {}).get("id", ""),
            }
            current_chapter["articles"].append(current_article)
            current_clause = current_point = None
        elif line_type == "clause":
            current_clause = {"id": unit_id, "text": content, "points": []}
            current_article["clauses"].append(current_clause)
            current_point = None
        elif line_type == "point":
            current_point = {"id": unit_id, "text": content}
            current_clause["points"].append(current_point)
        else:
            target = (
                current_point
                or current_clause
                or current_article
                or current_section
                or current_chapter
            )
            if target is None or not content:
                continue

            if target["text"]:
                target["text"] += "\n" + content
            else:
                target["text"] = content

    return chapters


def strip_recipient_footer(page_lines: list[str], previous_text: str) -> list[str]:

    for index, line in enumerate(page_lines):
        text = line.strip()
        if not text:
            continue

        if text == "Nơi nhận:" and previous_text.endswith("."):
            return page_lines[:index]

        previous_text = text

    return page_lines


def parse_file(path: str | Path) -> list[dict]:
    reader = PdfReader(path)
    lines = []

    for page_number, page in enumerate(reader.pages, start=1):
        page_text = page.extract_text() or ""
        page_lines = page_text.splitlines()

        if page_number == len(reader.pages):
            previous_text = next(
                (line.strip() for line in reversed(lines) if line.strip()), ""
            )
            page_lines = strip_recipient_footer(page_lines, previous_text)

        if page_lines and page_lines[0].strip() == str(page_number):
            page_lines = page_lines[1:]
        lines.extend(page_lines)

    if not lines:
        raise ValueError(
            "The PDF has no extractable text. Use a text PDF or OCR first."
        )
    return parse_lines(lines)


def export_document(
    source_path: str | Path, output_path: str | Path, document_id: str
) -> Path:
    chapters = parse_file(source_path)
    if not chapters:
        raise ValueError("Không tìm thấy nội dung để xuất")
    document = {
        "document_id": document_id,
        "source_file": Path(source_path).name,
        "chapters": chapters,
    }

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as f:
        json.dump(document, f, ensure_ascii=False, indent=2)
    return output_path
