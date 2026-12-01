"""Splits documents into chunks. Each chunk keeps its own text and a copy of the document's metadata."""
from dataclasses import dataclass

from rag.loader import Doc


@dataclass
class Chunk:
    id: str            # "<doc id>#<number>", e.g. "of-210-city#2"
    doc_id: str
    text: str          # the original text, exactly as it will be shown to the model
    meta: dict


def chunk_fixed(doc: Doc, size: int = 350, overlap: int = 50) -> list[Chunk]:
    """Baseline: cut every `size` characters, with `overlap` characters repeated between neighbours."""
    chunks = []
    step = size - overlap
    for start in range(0, max(len(doc.text), 1), step):
        piece = doc.text[start:start + size]
        if piece.strip():
            chunks.append(Chunk(f"{doc.id}#{len(chunks)}", doc.id, piece, dict(doc.meta)))
        if start + size >= len(doc.text):
            break
    return chunks


def chunk_by_headings(doc: Doc) -> list[Chunk]:
    """One chunk per "## " section, each starting with a path line: "<document title> › <section heading>"."""
    # Step 1: walk over the document line by line and group the lines by section.
    sections = []                      # list of (heading, lines); heading is None for the text before the first "## "
    heading, lines = None, []
    for line in doc.text.splitlines():
        if line.startswith("## "):     # a new section begins: close the previous one
            sections.append((heading, lines))
            heading, lines = line[3:].strip(), []
        elif line.startswith("# "):    # the document title line: skip it, the path line carries the title
            continue
        else:
            lines.append(line)
    sections.append((heading, lines))  # close the last section

    # Step 2: turn every section into a chunk.
    chunks = []
    for heading, lines in sections:
        body = "\n".join(lines).strip()
        if heading is None and not body:
            continue                   # no text before the first "## ", so no intro chunk
        path = doc.title if heading is None else f"{doc.title} › {heading}"
        meta = dict(doc.meta)
        meta["section"] = heading or doc.title
        chunks.append(Chunk(f"{doc.id}#{len(chunks)}", doc.id, f"{path}\n\n{body}", meta))
    return chunks