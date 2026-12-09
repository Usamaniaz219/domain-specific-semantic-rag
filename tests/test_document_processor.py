import pytest

from config.constants import FileType
from core.document_processor import DocumentProcessor


@pytest.mark.parametrize("name, content, expected", [
    ("notes.txt", "Plain text about retention.", FileType.TXT),
    ("guide.md", "# Guide\n\nMarkdown about retention.", FileType.MD),
    ("page.html", "<html><body><p>HTML about retention.</p></body></html>", FileType.HTML),
])
def test_load_documents_sets_file_type_from_extension(tmp_path, name, content, expected):
    path = tmp_path / name
    path.write_text(content, encoding="utf-8")

    (doc,) = DocumentProcessor().load_documents([path])

    assert doc["metadata"]["file_type"] == expected
    assert "retention" in doc["content"].lower()
