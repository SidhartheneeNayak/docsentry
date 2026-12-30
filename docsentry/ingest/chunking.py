"""Chunking strategies for policy wordings.

naive        Fixed 1,000-char windows with 150-char overlap over the raw extracted text
             (letterheads included). This is what most RAG tutorials do and is the baseline.
naive_clean  Same windows, but after stripping repeated page furniture. Isolates how much of
             the gain comes from cleaning vs. from structure.
structure    Clause-aware: one chunk per definition / exclusion / add-on / condition, with the
             section breadcrumb prepended ("Exclusions > Standard Exclusions > B. Specific Waiting
             Period") and the IRDAI exclusion code (Excl01...) captured as metadata. Long clauses
             are split only at their own sub-item boundaries (a), b), i. ...) and every piece keeps
             the parent title, so an exception is never separated from the rule it modifies
             without context.

Why sequence-aware list detection: policy text nests lists ("22. Illness" contains "1. it needs
ongoing..."; "E. Rest Cure" contains "I. Custodial care"). A line like "I." could be the 9th
lettered exclusion or a roman sub-item. We only accept a new top-level item when its label is
the *next* one in the current sequence (or the list legitimately restarts after a heading or
with an ALL-CAPS / "Title:" style line). That one rule removes nearly all false splits.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from docsentry.ingest.pdf import LoadedDocument, load_pdf

MAX_CHUNK_CHARS = 1600

HEADING_RE = re.compile(
    r"^(Part [IVX]+ of Policy\b.*|[IVX]+\)\s+[A-Z][\w/ &\-]{2,60}|Standard Definitions|Specific Definitions"
    r"|Standard Exclusions|Specific Exclusions|Standard terms and conditions.*)$"
)
NUM_ITEM_RE = re.compile(r"^(\d{1,2})\.\s*(\S.*)$")
LETTER_ITEM_RE = re.compile(r"^([A-Z])\.\s*(\S.*)$")
SUBITEM_RE = re.compile(r"^(\(?[a-z]\)|[ivx]{1,4}\.|[IVX]{1,4}\.)\s*\S")
EXCL_CODE_RE = re.compile(r"Code\s*-?\s*Excl\s*(\d{2})", re.IGNORECASE)


@dataclass
class Chunk:
    chunk_id: str
    text: str  # what gets embedded (breadcrumb + body)
    body: str
    strategy: str
    page_start: int
    page_end: int
    section: str = ""
    title: str = ""
    clause_code: str | None = None
    metadata: dict = field(default_factory=dict)

    @property
    def citation_id(self) -> str:
        """Human-meaningful id the reasoning model cites, e.g. 'Excl02' or 'Specific Exclusions #3'."""
        if self.clause_code:
            return self.clause_code
        return f"{self.section.split(' > ')[-1]} #{self.metadata.get('label', '?')}" if self.section else self.chunk_id


# ----------------------------------------------------------------------------------------------
# Naive baselines
# ----------------------------------------------------------------------------------------------
def naive_chunks(doc: LoadedDocument, slug: str, size: int = 1000, overlap: int = 150,
                 strategy: str = "naive") -> list[Chunk]:
    # keep a char->page map so even naive chunks can cite pages
    text, page_of = "", []
    for p in doc.pages:
        segment = p.text + "\n"
        text += segment
        page_of.extend([p.number] * len(segment))
    chunks, i, n = [], 0, 0
    while i < len(text):
        piece = text[i : i + size]
        if piece.strip():
            end = min(i + size, len(text)) - 1
            chunks.append(Chunk(f"{slug}:{strategy}:{n}", piece, piece, strategy, page_of[i], page_of[end]))
            n += 1
        i += size - overlap
    return chunks


# ----------------------------------------------------------------------------------------------
# Structure-aware
# ----------------------------------------------------------------------------------------------
def _is_title_like(rest: str) -> bool:
    first = rest.split(":")[0]
    letters = [c for c in first if c.isalpha()]
    all_caps = len(letters) >= 4 and sum(c.isupper() for c in letters) / len(letters) > 0.85
    return all_caps or (":" in rest[:70]) or rest[:1].isupper() and len(rest) < 45


def _title_from(rest: str) -> str:
    title = rest.split(":")[0]
    title = re.split(r"\s*-?\s*Code\s*-", title)[0]
    return re.sub(r"\s+", " ", title).strip(" -:/")[:90]


@dataclass
class _Item:
    label: str
    title: str
    section: str
    lines: list[tuple[int, str]] = field(default_factory=list)  # (page, line)


def _segment(doc: LoadedDocument) -> list[_Item]:
    items: list[_Item] = []
    path: list[str] = []
    last_num: int | None = None
    last_letter: str | None = None
    current = _Item("preamble", "Preamble", "")

    def flush():
        nonlocal current
        if any(line.strip() for _, line in current.lines):
            items.append(current)

    def set_heading(h: str):
        nonlocal path
        if h.startswith("Part "):
            path = [h.split(":")[0]]
        elif re.match(r"^[IVX]+\)", h):
            path = path[:1] + [h]
        else:  # Standard/Specific Definitions/Exclusions
            path = path[:2] + [h]

    for page in doc.pages:
        for raw in page.text.splitlines():
            line = raw.strip()
            if not line:
                continue
            if len(line) < 75 and HEADING_RE.match(line):
                flush()
                set_heading(line)
                last_num, last_letter = None, None
                current = _Item("intro", line, " > ".join(path))
                current.lines.append((page.number, line))
                continue

            m_num, m_let = NUM_ITEM_RE.match(line), LETTER_ITEM_RE.match(line)
            new_item = None
            if m_num:
                n, rest = int(m_num.group(1)), m_num.group(2)
                if (last_num is None and n == 1) or (last_num is not None and n == last_num + 1) \
                        or (n == 1 and _is_title_like(rest) and rest[:1].isupper()):
                    last_num = n
                    new_item = (str(n), rest)
            elif m_let:
                letter, rest = m_let.group(1), m_let.group(2)
                expected = "A" if last_letter is None else chr(ord(last_letter) + 1)
                # the expected-next-letter rule is strong enough on its own; we only reject
                # lowercase continuations ("I. it needs...")
                if letter == expected and not rest[:1].islower():
                    last_letter = letter
                    new_item = (letter, rest)

            if new_item:
                flush()
                current = _Item(new_item[0], _title_from(new_item[1]), " > ".join(path))
            current.lines.append((page.number, line))
    flush()
    return items


def _split_long(body_lines: list[tuple[int, str]], max_chars: int) -> list[list[tuple[int, str]]]:
    """Split an over-long clause at sub-item boundaries, falling back to line boundaries."""
    groups, cur, size = [], [], 0
    for page, line in body_lines:
        starts_sub = bool(SUBITEM_RE.match(line))
        if cur and size + len(line) > max_chars and (starts_sub or size > max_chars * 1.3):
            groups.append(cur)
            cur, size = [], 0
        cur.append((page, line))
        size += len(line) + 1
    if cur:
        groups.append(cur)
    return groups


def structure_chunks(doc: LoadedDocument, slug: str, max_chars: int = MAX_CHUNK_CHARS) -> list[Chunk]:
    chunks: list[Chunk] = []
    for item in _segment(doc):
        if item.label == "intro" and sum(len(text) for _, text in item.lines) < 60:
            continue  # a bare heading; it survives as the breadcrumb of the chunks below it
        body_all = "\n".join(line for _, line in item.lines)
        code_m = EXCL_CODE_RE.search(body_all)
        code = f"Excl{code_m.group(1)}" if code_m else None
        groups = _split_long(item.lines, max_chars)
        for gi, group in enumerate(groups):
            body = "\n".join(line for _, line in group)
            title = item.title + (f" (part {gi + 1}/{len(groups)})" if len(groups) > 1 else "")
            crumb = " > ".join(x for x in [item.section, f"{item.label}. {title}" if item.label not in
                                           ("preamble", "intro") else title] if x)
            header = f"[{crumb}]" + (f" [{code}]" if code else "")
            chunks.append(Chunk(
                chunk_id=f"{slug}:structure:{len(chunks)}",
                text=f"{header}\n{body}",
                body=body,
                strategy="structure",
                page_start=group[0][0],
                page_end=group[-1][0],
                section=item.section,
                title=title,
                clause_code=code,
                metadata={"label": item.label, "part": gi + 1, "parts": len(groups)},
            ))
    return chunks


def chunk_policy(path: str, slug: str, strategy: str) -> list[Chunk]:
    if strategy == "naive":
        return naive_chunks(load_pdf(path, strip_boilerplate=False), slug, strategy="naive")
    doc = load_pdf(path, strip_boilerplate=True)
    if strategy == "naive_clean":
        return naive_chunks(doc, slug, strategy="naive_clean")
    if strategy == "structure":
        return structure_chunks(doc, slug)
    raise ValueError(f"unknown chunking strategy {strategy!r}")
