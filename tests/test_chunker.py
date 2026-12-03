import pytest

from services.chunker import chunk_pages, chunk_text


def words(n: int) -> str:
    return " ".join(str(i) for i in range(n))


def first_last(chunks: list[str]) -> list[str]:
    return [f"{c.split()[0]}..{c.split()[-1]}" for c in chunks]


@pytest.mark.parametrize("size, overlap", [(10, 10), (10, 20)])
def test_overlap_not_smaller_than_size_raises(size, overlap):
    with pytest.raises(ValueError):
        chunk_text("a b c", size, overlap)


def test_chunks_overlap_by_given_words():
    assert first_last(chunk_text(words(25), 10, 3)) == ["0..9", "7..16", "14..23", "21..24"]


def test_no_duplicate_tail_chunk():
    # the last 3 words are already inside the first chunk, so no second chunk
    assert chunk_text(words(10), 10, 3) == [words(10)]


def test_short_text_is_one_chunk():
    assert chunk_text("hello world", 10, 3) == ["hello world"]


@pytest.mark.parametrize("text", ["", "   \n  "])
def test_empty_text_gives_no_chunks(text):
    assert chunk_text(text, 10, 3) == []


def test_chunk_pages_keeps_page_numbers_and_never_mixes_pages():
    pages = [{"page": 1, "text": "a " * 15}, {"page": 4, "text": "b " * 5}]
    chunks = chunk_pages(pages, chunk_size=10, overlap=2)

    assert [c["page"] for c in chunks] == [1, 1, 4]
    assert all(set(c["text"].split()) == {"a"} for c in chunks if c["page"] == 1)
    assert all(set(c["text"].split()) == {"b"} for c in chunks if c["page"] == 4)
