"""Turn your own PDFs (lecture notes, textbooks) into chunks that remember their page.

    1. put PDFs in backend/data/pdfs/
    2. python -m app.ingest   (chunks the docs AND every PDF in that folder)
    3. python -m app.index

An HTML page has tags that say "this is a heading". A PDF doesn't: it is just text drawn at
positions, in some font size. So we rebuild the structure from what we can measure:
  * body size  - the font size most of the characters use
  * heading    - a short line printed clearly bigger than the body text
  * paragraph  - lines that follow each other closely; a bigger vertical gap starts a new one
  * noise      - running headers/footers (the same text on most pages) and bare page numbers

Each section stays on one page, so every chunk knows its page number. Answers can then cite
"Deadlocks (p. 4)", and the link opens the PDF at page 4.
"""
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote

import pdfplumber

from .config import PDF_DIR
from .ingest import Section, chunk_sections

HEADING_RATIO = 1.2  # a line at least 20% bigger than the body text is a heading...
MAX_HEADING_WORDS = 12  # ...if it's short (a long line in big type is more likely a title block)
PARAGRAPH_GAP = 0.8  # a vertical gap bigger than 0.8 x the body size starts a new paragraph
EDGE = 0.12  # headers and footers live in the top or bottom 12% of the page
# Justified text often has no real space characters, just bigger gaps between words.
# pdfplumber's default (3 points) glues "order in which" into "orderinwhich"; 1.5 keeps the spaces.
X_TOLERANCE = 1.5

PAGE_NUMBER = re.compile(r"^(page\s*)?\d+(\s*(of|/)\s*\d+)?$", re.IGNORECASE)  # "7", "Page 7", "7 of 20"
BOLD_FONT = re.compile(r"bold|black|heavy|cmbx", re.IGNORECASE)  # CMBX = LaTeX's bold font


@dataclass
class Line:
    page: int  # 1-based, like the numbers a PDF viewer shows
    text: str
    size: float  # the font size most of the line's characters use
    top: float  # distance from the top of the page, in points
    bottom: float
    edge: bool  # in the top or bottom margin, where headers, footers and page numbers go
    bold: bool  # the whole line is bold: smaller headings are often bold, not bigger


def read_lines(path: Path) -> list[Line]:
    """Every line of text in the PDF, with its page, position, font size and boldness."""
    lines: list[Line] = []
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            for raw in page.extract_text_lines(return_chars=True, strip=True, x_tolerance=X_TOLERANCE):
                chars = [c for c in raw["chars"] if c["text"].strip()]
                if not chars:
                    continue
                size = Counter(round(c["size"], 1) for c in chars).most_common(1)[0][0]
                edge = raw["top"] < page.height * EDGE or raw["bottom"] > page.height * (1 - EDGE)
                bold = all(BOLD_FONT.search(c["fontname"]) for c in chars)
                lines.append(Line(page.page_number, raw["text"], size, raw["top"], raw["bottom"], edge, bold))
    return lines


def body_size(lines: list[Line]) -> float:
    """The font size used by the most characters: that's the normal text."""
    weight: Counter[float] = Counter()
    for line in lines:
        weight[line.size] += len(line.text)
    return weight.most_common(1)[0][0]


def _shape(text: str) -> str:
    """'Page 3 of 10' and 'Page 4 of 10' have the same shape, so a footer matches on every page."""
    return re.sub(r"\d+", "#", text.strip().lower())


def repeated_lines(lines: list[Line]) -> set[str]:
    """Shapes of margin lines found on more than half of the pages: running headers and footers.
    Only margin lines count, so a phrase that repeats in the body text is never thrown away."""
    pages = len({line.page for line in lines})
    if pages < 3:  # too few pages to tell a header from real text
        return set()
    pages_with: Counter[str] = Counter()
    for _page, shape in {(line.page, _shape(line.text)) for line in lines if line.edge}:
        pages_with[shape] += 1
    return {shape for shape, count in pages_with.items() if count > pages / 2}


def is_noise(line: Line, repeated: set[str]) -> bool:
    return line.edge and (_shape(line.text) in repeated or bool(PAGE_NUMBER.match(line.text)))


def _join(paragraph: str, line: str) -> str:
    """Join a wrapped line to its paragraph, undoing hyphenation: 're-' + 'source' -> 'resource'."""
    if re.search(r"[a-z]-$", paragraph) and line[:1].islower():
        return paragraph[:-1] + line
    return f"{paragraph} {line}"


def is_heading(line: Line, body: float) -> bool:
    """Short, and either clearly bigger than the body text, or bold (smaller headings often are)."""
    if len(line.text.split()) > MAX_HEADING_WORDS:
        return False
    bigger = line.size >= body * HEADING_RATIO
    bold_label = line.bold and line.size >= body * 0.95 and not line.text.endswith((".", ":", ",", ";"))
    return bigger or bold_label


def title_line(lines: list[Line], body: float) -> Line | None:
    """The document's title: the one line in the biggest font, on page 1 (like LaTeX's \\maketitle)."""
    biggest = max(line.size for line in lines)
    candidates = [line for line in lines if line.size == biggest]
    if len(candidates) == 1 and candidates[0].page == 1 and is_heading(candidates[0], body):
        return candidates[0]
    return None


def extract_pdf_sections(path: Path, title: str | None = None) -> list[Section]:
    """Rebuild headings and paragraphs from font sizes and gaps. One Section per heading per page."""
    lines = read_lines(path)
    if not lines:
        return []  # no text layer: a scanned PDF (it would need OCR)
    body = body_size(lines)
    noise = repeated_lines(lines)
    on_page_title = title_line(lines, body)
    # title saved in the file > title printed on page 1 > file name
    doc_title = title or (on_page_title.text if on_page_title else path.stem)
    url = f"/api/pdfs/{quote(path.name)}"  # served by the API, see main.py

    sections: list[Section] = []
    heading = doc_title
    current: Section | None = None
    previous: Line | None = None  # the last line we kept, to measure the gap to the next one

    def start(page: int) -> Section:
        section = Section(doc_title, heading, f"{url}#page={page}", page_number=page,
                          key=f"{url}#page={page}&s={len(sections)}")
        sections.append(section)
        return section

    for line in lines:
        if line is on_page_title or is_noise(line, noise):
            continue
        if is_heading(line, body):
            same_heading = (current is not None and not current.blocks and previous is not None
                            and previous.page == line.page and previous.size == line.size)
            if same_heading:  # a long heading wrapped onto a second line
                heading = f"{heading} {line.text}"
                current.heading = heading
            else:
                heading = line.text
                current = start(line.page)
        else:
            if current is None or current.page_number != line.page:
                current = start(line.page)  # new page: same heading, new page number
            gap = line.top - previous.bottom if previous and previous.page == line.page else None
            if not current.blocks or (gap is not None and gap > body * PARAGRAPH_GAP):
                current.blocks.append(line.text)
            else:
                current.blocks[-1] = _join(current.blocks[-1], line.text)
        previous = line
    return [s for s in sections if s.blocks]


def pdf_title(path: Path) -> str | None:
    """The title saved inside the PDF, if the author set one."""
    with pdfplumber.open(path) as pdf:
        title = (pdf.metadata or {}).get("Title")
    return title.strip() if isinstance(title, str) and title.strip() else None


def load_pdf_chunks(pdf_dir: Path = PDF_DIR) -> list[dict]:
    """Chunks for every PDF in pdf_dir (none if the folder doesn't exist)."""
    chunks: list[dict] = []
    for path in sorted(pdf_dir.glob("*.pdf")):
        sections = extract_pdf_sections(path, pdf_title(path))
        if not sections:
            print(f"  {path.name}: no text found - scanned PDFs need OCR, skipped")
            continue
        found = chunk_sections(sections)
        pages = len({s.page_number for s in sections})
        print(f"  {path.name}: {pages} pages -> {len(found)} chunks")
        chunks += found
    return chunks
