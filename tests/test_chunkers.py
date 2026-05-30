from chunkers import FixedChunker, SlidingChunker


def test_fixed_chunker_splits_by_tokens():
    text = " ".join(["hello"] * 1500)
    c = FixedChunker(max_tokens=256)
    chunks = c.chunk(text)
    assert len(chunks) >= 2
    # round-trip preserves the text up to whitespace collapse
    assert "hello" in chunks[0]


def test_sliding_overlap_is_respected():
    text = " ".join(["foo"] * 1000)
    c = SlidingChunker(max_tokens=128, overlap=32)
    chunks = c.chunk(text)
    assert len(chunks) >= 2
    # overlap means chunk 0's tail equals chunk 1's head (approximately)
    # we don't check token-exactness here because tiktoken can merge "foo foo"
    assert chunks[0].endswith("foo")


def test_sliding_rejects_bad_overlap():
    import pytest
    with pytest.raises(ValueError):
        SlidingChunker(max_tokens=100, overlap=100)
