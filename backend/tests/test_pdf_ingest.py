from app.ingest import MAX_WORDS, chunk_sections
from app.pdf_ingest import extract_pdf_sections, load_pdf_chunks
from app.retriever import Retriever, build_collection, open_collection
from conftest import FakeEmbedder, make_pdf


def test_headings_become_sections_and_every_chunk_knows_its_page(pdf_dir):
    titles = [c["title"] for c in load_pdf_chunks(pdf_dir)]
    assert titles == [
        "Deadlocks (p. 1)",
        "Deadlocks (p. 2)",  # the section continues on the next page, under the same heading
        "Paging and Virtual Memory Management (p. 2)",  # a heading wrapped onto two lines
        "Paging and Virtual Memory Management (p. 3)",
    ]


def test_running_headers_footers_and_page_numbers_are_dropped(pdf_dir):
    text = " ".join(c["text"] for c in load_pdf_chunks(pdf_dir))
    assert "OS Notes - Unit 3" not in text
    assert "Page 1 of 3" not in text


def test_hyphenated_line_breaks_are_rejoined(pdf_dir):
    first = load_pdf_chunks(pdf_dir)[0]["text"]
    assert "waits for a resource held" in first


def test_vertical_gaps_split_paragraphs(pdf_dir):
    deadlocks = extract_pdf_sections(pdf_dir / "os notes.pdf")[0]
    assert len(deadlocks.blocks) == 2
    assert deadlocks.blocks[1].startswith("Four conditions")


def test_chunks_carry_the_pdf_title_and_a_link_to_the_page(pdf_dir):
    chunks = load_pdf_chunks(pdf_dir)
    assert chunks[0]["text"].startswith("Operating Systems Notes > Deadlocks")  # title from the PDF's metadata
    assert chunks[1]["source"] == "/api/pdfs/os%20notes.pdf#page=2"  # the space is URL-encoded
    assert [c["page_number"] for c in chunks] == [1, 2, 2, 3]
    assert len({c["id"] for c in chunks}) == len(chunks)


def test_long_pdf_sections_are_split_to_fit_the_embedding_model(tmp_path):
    # the same sentence on every page: body text, so it must NOT be mistaken for a running header
    long_page = [(15, True, "Scheduling")] + [(11, False, f"Round robin gives each process time slice number {i}.") for i in range(40)]
    make_pdf(tmp_path / "long.pdf", [long_page, long_page, long_page])
    chunks = chunk_sections(extract_pdf_sections(tmp_path / "long.pdf"))
    assert len(chunks) > 3
    assert max(len(c["text"].split()) for c in chunks) <= MAX_WORDS


def test_a_pdf_without_text_is_skipped(tmp_path):
    from fpdf import FPDF

    scan = FPDF()  # pages with no text layer, like a scanned document
    scan.add_page()
    scan.output(str(tmp_path / "scan.pdf"))
    assert load_pdf_chunks(tmp_path) == []


def test_search_finds_pdf_chunks_next_to_the_docs(chunks, pdf_dir, tmp_path):
    everything = chunks + load_pdf_chunks(pdf_dir)
    collection = open_collection(str(tmp_path / "index"), "mixed", reset=True)
    build_collection(collection, everything, FakeEmbedder())
    retriever = Retriever(everything, FakeEmbedder(), collection, hybrid=True)
    hits, _ = retriever.search("what does the banker's algorithm check?", k=3)
    assert hits[0].chunk["title"] == "Deadlocks (p. 2)"


def test_bold_lines_at_body_size_are_subheadings(tmp_path):
    page = [(15, True, "Scheduling"),
            (11, False, "The scheduler picks the next process to run."),
            None,
            (11, True, "Round Robin"),  # a smaller heading: bold, not bigger
            (11, False, "Each process gets a fixed time slice in turn."),
            None,
            (11, True, "Never busy-wait in a time slice."),  # a bold sentence, not a heading
            (11, False, "It wastes the CPU.")]
    make_pdf(tmp_path / "cpu.pdf", [page])
    headings = [s.heading for s in extract_pdf_sections(tmp_path / "cpu.pdf")]
    assert headings == ["Scheduling", "Round Robin"]


def test_the_big_title_on_page_one_names_the_document(pdf_dir):
    sections = extract_pdf_sections(pdf_dir / "os notes.pdf")  # no title passed in
    assert sections[0].page_title == "Operating Systems"  # the 22 pt line, not the file name
    assert all(s.heading != "Operating Systems" for s in sections)
