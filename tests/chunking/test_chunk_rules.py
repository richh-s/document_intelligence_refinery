import pytest
from agents.chunker import ChunkingEngine
from chunking.validator import ChunkValidator, ChunkValidationError
from models.ldu import LogicalDocumentUnit, BoundingBox, LDUMetadata

def mock_tokenizer(text):
    return len(text.split())

@pytest.fixture
def validator():
    return ChunkValidator(tokenizer_fn=mock_tokenizer)

def test_rule_1_table_header_integrity(validator):
    """Rule 1: Table header separation should be flagged."""
    # Table chunk missing '|' separators (enforced in validator)
    ldu = LogicalDocumentUnit(
        content="This is not a markdown table",
        chunk_type="table",
        page_refs=[1],
        bounding_box=BoundingBox(x0=0.1, y0=0.1, x1=0.9, y1=0.9),
        token_count=6,
        content_hash="h1",
        metadata=LDUMetadata(),
        parent_section=None
    )
    with pytest.raises(ChunkValidationError, match="Table Integrity Violation"):
        validator.validate_batch([ldu])

def test_rule_4_figure_caption_metadata(validator):
    """Rule 4: Figure chunks must have image and caption bboxes."""
    ldu = LogicalDocumentUnit(
        content="Caption",
        chunk_type="figure",
        page_refs=[1],
        bounding_box=BoundingBox(x0=0.1, y0=0.1, x1=0.9, y1=0.9),
        token_count=1,
        content_hash="h2",
        metadata=LDUMetadata() # Missing image_bbox and caption_bbox
    )
    with pytest.raises(ChunkValidationError, match="missing image/caption bounding boxes"):
        validator.validate_ldu(ldu)

def _doc_with(blocks=(), tables=()):
    from models.extracted_document import ExtractedDocument, ExtractedPage
    page = ExtractedPage(page_number=1, source_strategy="test",
                         text_blocks=list(blocks), tables=list(tables))
    return ExtractedDocument(file_hash="h", pages=[page])


def test_cross_reference_resolved_when_target_exists():
    """'See Table 3' links to the table chunk that contains 'Table 3'."""
    from models.extracted_document import TextBlock, StructuredTable
    text = TextBlock(text="Growth was strong, see Table 3 for details.", bbox=(0.1, 0.5, 0.9, 0.6),
                     page_number=1, source_strategy="test", reading_order=1)
    table = StructuredTable(bbox=(0.1, 0.1, 0.9, 0.4), page_number=1, source_strategy="test",
                            markdown="| Table 3 | Value |\n|---|---|\n| Assets | 10 |")
    engine = ChunkingEngine(tokenizer_fn=mock_tokenizer)
    ldus = engine.process_document(_doc_with([text], [table]))
    ref = next(l for l in ldus if l.chunk_type == "text")
    tbl = next(l for l in ldus if l.chunk_type == "table")
    assert ref.metadata.dangling_reference is None
    assert ref.metadata.chunk_relationships == [{"type": "refers_to", "target_content_hash": tbl.content_hash}]


def test_cross_reference_left_dangling_when_target_missing():
    """Unresolved references are flagged, not dropped and not fatal."""
    from models.extracted_document import TextBlock
    text = TextBlock(text="Details are given, see Figure 9 below.", bbox=(0.1, 0.5, 0.9, 0.6),
                     page_number=1, source_strategy="test", reading_order=1)
    engine = ChunkingEngine(tokenizer_fn=mock_tokenizer)
    ldus = engine.process_document(_doc_with([text]))
    assert ldus[0].metadata.dangling_reference == "figure_9"
    assert ldus[0].metadata.chunk_relationships == []
