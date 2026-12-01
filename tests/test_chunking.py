from app.ingestion.chunking import chunk_pdf_pages, chunk_text


def test_pdf_chunks_never_cross_pages_and_cite_page():
    chunks = chunk_pdf_pages([(1, "Rule one.\nRule two."), (2, "Rule three.")])
    assert [c.locator for c in chunks] == ["p.1", "p.2"]
    assert "Rule three" in chunks[1].text and "Rule three" not in chunks[0].text


def test_long_page_is_split_but_stays_on_its_page():
    chunks = chunk_pdf_pages([(3, "\n".join(f"{i}. A fairly long rule sentence number {i}." for i in range(60)))], 300)
    assert len(chunks) > 3 and all(c.locator == "p.3" and len(c.text) <= 300 for c in chunks)


def test_text_locators_are_line_ranges_with_heading_context():
    text = "# Voice\n\nBe warm.\nBe direct.\n\n## Claims\n\nNo superlatives.\n"
    chunks = chunk_text(text, 40)
    assert chunks[0].locator.startswith("lines 1-")
    last = chunks[-1]
    assert "No superlatives." in last.text and "Claims" in last.text and last.locator.endswith("8")
