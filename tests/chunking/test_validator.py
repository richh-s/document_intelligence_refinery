import pytest
from pydantic import ValidationError

from agents.chunker import ChunkingEngine
from chunking.hasher import generate_ldu_hash
from chunking.validator import ChunkValidationError, ChunkValidator
from models.ldu import BoundingBox, LDUMetadata, LogicalDocumentUnit


def dummy_tokenizer(text: str) -> int:
    return len(text.split())


def _ldu(**overrides) -> LogicalDocumentUnit:
    fields = dict(
        content="Hello world",
        chunk_type="text",
        page_refs=[1],
        bounding_box=BoundingBox(x0=0.1, y0=0.1, x1=0.9, y1=0.9),
        token_count=2,
        content_hash="abc",
        metadata=LDUMetadata(),
    )
    fields.update(overrides)
    return LogicalDocumentUnit(**fields)


def test_chunk_validator_bbox_checks():
    validator = ChunkValidator(tokenizer_fn=dummy_tokenizer)
    validator.validate_ldu(_ldu())  # valid: should not raise

    # Out of the normalised [0, 1] range is rejected by the data contract itself.
    with pytest.raises(ValidationError):
        BoundingBox(x0=-0.1, y0=0.1, x1=0.9, y1=0.9)

    # Inverted box (x0 > x1) is in range, so the validator has to catch it.
    inverted = _ldu(bounding_box=BoundingBox(x0=0.9, y0=0.1, x1=0.1, y1=0.9))
    with pytest.raises(ChunkValidationError, match="Invalid X coordinates"):
        validator.validate_ldu(inverted)

    with pytest.raises(ChunkValidationError, match="Missing page references"):
        validator.validate_ldu(_ldu(page_refs=[]))


def test_chunk_validator_token_count():
    validator = ChunkValidator(tokenizer_fn=dummy_tokenizer)
    ldu = _ldu(content="Test token count validation process.", token_count=100)  # actual: 5
    with pytest.raises(ChunkValidationError, match="Token count consistency violation"):
        validator.validate_ldu(ldu)


def test_split_table_repeats_header_in_every_chunk():
    """Rule 1: when a big table is split, no chunk is left without its header."""
    engine = ChunkingEngine(tokenizer_fn=dummy_tokenizer, max_tokens=12)
    header = "| Item | 2023 | 2024 |"
    sep = "|---|---|---|"
    rows = [f"| Row {i} | {i} | {i * 2} |" for i in range(10)]
    chunks = engine._table_header_injected_split("\n".join([header, sep, *rows]), 12)

    assert len(chunks) > 1
    for chunk in chunks:
        lines = chunk.split("\n")
        assert lines[0] == header and lines[1] == sep
    # every row appears exactly once across chunks
    body = [line for c in chunks for line in c.split("\n")[2:]]
    assert body == rows


def test_spatial_hash_shift():
    content = "Some extracted text"
    page_refs = [1]
    chunk_type = "text"

    bbox1 = [0.1000, 0.2000, 0.5000, 0.6000]
    bbox2 = [0.1001, 0.2000, 0.5000, 0.6000]
    assert generate_ldu_hash(content, bbox1, page_refs, chunk_type) != generate_ldu_hash(
        content, bbox2, page_refs, chunk_type
    ), "Spatial hash must change when bbox changes"

    # Tiny floating point noise below 4 decimals must not change the hash.
    bbox_fp_1 = [0.100041, 0.2, 0.5, 0.6]
    bbox_fp_2 = [0.100042, 0.2, 0.5, 0.6]
    assert generate_ldu_hash(content, bbox_fp_1, page_refs, chunk_type) == generate_ldu_hash(
        content, bbox_fp_2, page_refs, chunk_type
    ), "Spatial hash should ignore tiny floating point variances."
