from src.document_processing.chunker import PageAwareChunker
from src.document_processing.cleaner import clean_extracted_text


def test_chunker_preserves_page_metadata_and_overlap():
    text = " ".join(
        f"Sentence {index} explains semantic retrieval and grounded citations."
        for index in range(40)
    )
    chunker = PageAwareChunker(chunk_size=320, chunk_overlap=60)
    chunks = chunker.chunk_pages(
        [{"page_number": 7, "text": text}], document_id="document-one"
    )

    assert len(chunks) > 2
    assert all(chunk["page_number"] == 7 for chunk in chunks)
    assert all(len(chunk["text"]) <= 320 for chunk in chunks)
    assert [chunk["position"] for chunk in chunks] == list(range(len(chunks)))
    assert chunks[0]["id"] == "document-one_p7_c0"


def test_chunker_rejects_invalid_overlap():
    try:
        PageAwareChunker(chunk_size=100, chunk_overlap=100)
    except ValueError as exc:
        assert "below chunk_size" in str(exc)
    else:
        raise AssertionError("Expected invalid overlap to raise")


def test_cleaner_joins_visual_line_wraps_but_preserves_paragraphs():
    raw = "A sentence wraps across\nmultiple visual lines.\n\nA second paragraph remains."
    assert clean_extracted_text(raw) == (
        "A sentence wraps across multiple visual lines.\n\n"
        "A second paragraph remains."
    )
