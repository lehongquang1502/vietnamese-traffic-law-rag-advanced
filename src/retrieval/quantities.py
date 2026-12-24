"""Compare speed and blood-alcohol quantities against explicit intervals in a leaf."""

import re

UNITS = r"km\s*/\s*h|(?:mg|miligam)\s*/\s*100\s*(?:ml|mililít)"
NUMBER = r"\d+(?:[.,]\d+)?"
VALUES = re.compile(rf"({NUMBER})(?:\s+và\s+({NUMBER}))?\s*({UNITS})", re.IGNORECASE)
INTERVAL = re.compile(
    rf"(từ|trên|vượt quá|chưa vượt quá|dưới)\s+({NUMBER})\s*({UNITS})"
    rf"(?:\s+đến\s+(dưới\s+)?({NUMBER})\s*({UNITS}))?",
    re.IGNORECASE,
)


def quantities(query: str) -> list[tuple[str, float]]:
    result = []
    for first, second, unit in VALUES.findall(query):
        for value in (first, second):
            if value:
                kind = "km" if unit.lower().startswith("km") else "mg"
                result.append((kind, float(value.replace(",", "."))))
    return result


def covers(text: str, values: list[tuple[str, float]]) -> bool:
    for match in INTERVAL.finditer(" ".join(text.casefold().split())):
        bound, low, unit, exclusive, high, _ = match.groups()
        lower = float(low.replace(",", "."))
        for kind, number in values:
            if kind != ("km" if unit.startswith("km") else "mg"):
                continue
            if bound == "chưa vượt quá" and number <= lower:
                return True
            if bound == "dưới" and number < lower:
                return True
            if (
                bound in ("dưới", "chưa vượt quá")
                or number < lower
                or (number == lower and bound != "từ")
            ):
                continue
            if high is None:
                return True
            upper = float(high.replace(",", "."))
            if number < upper or (number == upper and not exclusive):
                return True
    return False
