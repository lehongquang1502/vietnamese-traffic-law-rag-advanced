"""Build searchable leaves and the legal context each leaf resolves to."""


def build_chunks(document: dict) -> tuple[list[dict], list[dict]]:
    parents, children = [], []
    document_id = document["document_id"].strip()
    if not document_id:
        raise ValueError("A document ID is required")
    for chapter in document["chapters"]:
        for article in chapter["articles"]:
            article_id = article["id"]
            heading = f"Điều {article_id}. {article['text']}"
            article_key = f"{document_id}:article:{article_id}"
            for clause in article["clauses"] or [None]:
                clause_id = clause["id"] if clause else ""
                parent_id = (
                    f"{article_key}:clause:{clause_id}" if clause else article_key
                )
                metadata = {
                    "document_id": document_id,
                    "source_file": document["source_file"],
                    "chapter_id": chapter["id"],
                    "section_id": article.get("section_id", ""),
                    "article_id": article_id,
                    "clause_id": clause_id,
                    "point_id": "",
                }
                points = clause["points"] if clause else []
                lines = [heading]
                if clause:
                    lines.append(f"{clause_id}. {clause['text']}")
                lines.extend(f"{point['id']}) {point['text']}" for point in points)
                parents.append(
                    {"id": parent_id, "text": "\n".join(lines), "metadata": metadata}
                )
                for leaf in points or [clause or article]:
                    point_id = leaf["id"] if points else ""
                    suffix = f"point:{point_id}" if points else "child"
                    children.append(
                        {
                            "id": f"{parent_id}:{suffix}",
                            "parent_id": parent_id,
                            "text": leaf["text"],
                            "metadata": {**metadata, "point_id": point_id},
                        }
                    )
    for chunks in (parents, children):
        if len({chunk["id"] for chunk in chunks}) != len(chunks):
            raise ValueError(f"Duplicate legal identifiers in {document_id}")
    return parents, children
