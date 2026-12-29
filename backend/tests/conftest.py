"""Fakes so the tests run offline: no model download, no Groq calls."""
import hashlib
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.retriever import Retriever, build_collection, open_collection, tokenize  # noqa: E402

SAMPLE_HTML = (Path(__file__).parent / "sample_page.html").read_text(encoding="utf-8")
SAMPLE_URL = "https://docs.python.org/3/tutorial/datastructures.html"


class FakeEmbedder:
    """Bag-of-words vectors: texts sharing words get similar vectors. Good enough to test ranking."""

    dims = 256

    def _vec(self, text):
        v = [0.0] * self.dims
        for word in tokenize(text):
            v[int(hashlib.md5(word.encode()).hexdigest(), 16) % self.dims] += 1.0
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / norm for x in v]

    def embed_documents(self, texts):
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)


class FakeLLM:
    def __init__(self, reply="Use `append()` to add an item [1]."):
        self.reply = reply
        self.calls = []

    def complete(self, messages):
        self.calls.append(messages)
        return self.reply

    def stream(self, messages):
        self.calls.append(messages)
        yield from self.reply.split(" ")


@pytest.fixture
def chunks():
    from app.ingest import chunk_by_sections

    return chunk_by_sections([(SAMPLE_URL, SAMPLE_HTML)])


@pytest.fixture
def retriever(chunks, tmp_path):
    collection = open_collection(str(tmp_path / "index"), "test", reset=True)
    build_collection(collection, chunks, FakeEmbedder())
    return Retriever(chunks, FakeEmbedder(), collection, hybrid=True)


# ---------------------------------------------------------------- a small PDF for the PDF tests

# Each page: list of (font size, bold, text). None = an empty line (a paragraph break).
NOTES_PAGES = [
    [(22, True, "Operating Systems"),
     (15, True, "Deadlocks"),
     (11, False, "A deadlock happens when each process waits for a re-"),
     (11, False, "source held by another process in the same set."),
     None,
     (11, False, "Four conditions must hold at the same time: mutual"),
     (11, False, "exclusion, hold and wait, no preemption and circular wait.")],
    [(11, False, "The banker's algorithm avoids deadlock by checking every"),
     (11, False, "request against the maximum claim of each process."),
     None,
     (15, True, "Paging and Virtual"),
     (15, True, "Memory Management"),
     (11, False, "Paging splits memory into fixed-size frames, so a process"),
     (11, False, "does not need one contiguous block of memory.")],
    [(11, False, "A page table maps each virtual page to a physical frame."),
     (11, False, "The TLB caches recent translations to make this fast.")],
]


def make_pdf(path, pages, title=None):
    """Write a PDF with a running header and a 'Page n of N' footer on every page, like real notes."""
    from fpdf import FPDF

    pdf = FPDF()
    pdf.set_auto_page_break(False)
    if title:
        pdf.set_title(title)
    for number, lines in enumerate(pages, start=1):
        pdf.add_page()
        pdf.set_font("Helvetica", size=9)
        pdf.set_xy(10, 8)
        pdf.cell(0, 5, "OS Notes - Unit 3")
        pdf.set_xy(10, 20)
        for line in lines:
            if line is None:
                pdf.ln(4)
                continue
            size, bold, text = line
            pdf.set_font("Helvetica", "B" if bold else "", size)
            pdf.cell(0, size * 0.45, text, new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", size=9)
        pdf.set_xy(95, 285)
        pdf.cell(0, 5, f"Page {number} of {len(pages)}")
    pdf.output(str(path))
    return path


@pytest.fixture
def pdf_dir(tmp_path):
    folder = tmp_path / "pdfs"
    folder.mkdir()
    make_pdf(folder / "os notes.pdf", NOTES_PAGES, title="Operating Systems Notes")
    return folder
