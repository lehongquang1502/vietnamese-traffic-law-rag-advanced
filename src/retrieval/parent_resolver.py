def resolve(indices: list[int], children: list[dict], parents: dict) -> list[dict]:
    """Preserve the best child for each parent in fusion order."""
    matches = {}
    for index in indices:
        child = children[index]
        key = child["parent_id"]
        if key not in matches:
            matches[key] = {"parent": parents[key], "child": child, "index": index}
    return list(matches.values())
