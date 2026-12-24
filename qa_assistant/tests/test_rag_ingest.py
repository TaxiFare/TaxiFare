import json

import pytest

from backend.adapters.catalog.tickets import CatalogueTicketSource
from backend.api.assistant_api.rag.chunking import chunk_stories
from backend.api.assistant_api.rag.index import MemoryIndex
from backend.api.assistant_api.rag.ingest import Ingestor
from backend.api.assistant_api.rag.models import ChunkKind
from backend.api.assistant_api.rag.retriever import IndexRetriever
from backend.api.assistant_api.store.database import Database
from backend.api.assistant_api.store.documents import DocumentStore, HeldOutDocument, content_hash
from backend.api.assistant_api.workflow.factory import build_reader

from workflow_fixtures import make_settings


class Setup:
    def __init__(self, tmp_path):
        self.settings = make_settings(tmp_path)
        self.index = MemoryIndex()
        reader = build_reader(self.settings)
        self.documents = DocumentStore(Database(self.settings.database_path))
        self.ingestor = Ingestor(
            index=self.index,
            reader=reader,
            documents=self.documents,
            tickets=CatalogueTicketSource(self.settings.catalogue_path, reader),
            sut_path=self.settings.sut_path,
            catalogue_path=self.settings.catalogue_path,
            sut_revision="abc123",
        )
        self.retriever = IndexRetriever(self.index)

    def write(self, relative, content, root="sut"):
        path = (self.settings.sut_path.parent / root / relative)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")


@pytest.fixture
def setup(tmp_path):
    return Setup(tmp_path)


def test_all_sources_are_indexed(setup):
    report = setup.ingestor.run()

    assert report.errors == []
    assert report.indexed["spec"] == 2  # sections 1.1 and 2
    assert report.indexed["story"] == 2 and report.indexed["criterion"] == 3
    assert report.indexed["test"] == 1


def test_running_twice_changes_nothing(setup):
    setup.ingestor.run()
    count = setup.index.count()
    second = setup.ingestor.run()

    assert setup.index.count() == count
    assert (second.retired, second.deleted, second.errors) == (0, 0, [])


def test_tickets_are_indexed_from_csv_without_user_stories(setup):
    (setup.settings.catalogue_path / "source_documents" / "user_stories.md").unlink()
    csv_path = setup.settings.catalogue_path / "tabular_data" / "tickets.csv"

    report = setup.ingestor.run()
    found = setup.retriever.search("basket", k=5, kind=ChunkKind.STORY)

    assert report.errors == []
    assert len(found) == 1
    assert found[0].chunk.source == "tabular_data/tickets.csv"
    assert found[0].chunk.content_hash == content_hash(csv_path.read_text(encoding="utf-8"))
    assert found[0].chunk.spec_sections == ["1.1"]


def test_user_story_edits_do_not_create_ticket_versions(setup):
    setup.ingestor.run()
    count = setup.index.count()
    setup.write("source_documents/user_stories.md", "Updated stories", root="catalogue")

    report = setup.ingestor.run()

    assert report.errors == []
    assert report.retired == 0
    assert setup.index.count() == count


def test_changed_csv_retires_old_ticket_chunks(setup):
    setup.ingestor.run()
    path = setup.settings.catalogue_path / "tabular_data" / "tickets.csv"
    path.write_text(path.read_text(encoding="utf-8").replace("basket", "cart"), encoding="utf-8")

    report = setup.ingestor.run()
    found = setup.retriever.search("cart", k=5, kind=ChunkKind.CRITERION)

    assert report.errors == []
    assert report.retired == 5
    assert len(found) == 2
    assert setup.retriever.search("basket", k=5, kind=ChunkKind.CRITERION) == []


def test_previous_user_story_chunks_are_removed_from_search(setup):
    reader = build_reader(setup.settings)
    tickets = CatalogueTicketSource(setup.settings.catalogue_path, reader).all()
    setup.index.upsert(chunk_stories(
        tickets, source="source_documents/user_stories.md", content_hash="a" * 64
    ))

    report = setup.ingestor.run()
    found = setup.retriever.search("basket", k=5, kind=ChunkKind.CRITERION)

    assert report.errors == []
    assert report.deleted == 5
    assert len(found) == 2
    assert {passage.chunk.source for passage in found} == {"tabular_data/tickets.csv"}
    assert setup.ingestor.run().deleted == 0


def test_an_edited_specification_replaces_the_old_revision(setup):
    setup.ingestor.run()
    setup.write("docs/FUNCTIONAL_SPEC.md",
                "# Spec\n\n## 1. Basket\n\n### 1.1 Limits\n\nA basket holds 1 to 9 items.\n")
    report = setup.ingestor.run()

    found = setup.retriever.search("basket holds items", k=5, kind=ChunkKind.SPEC)
    assert report.retired == 2
    assert [(p.chunk.section, p.chunk.revision) for p in found] == [("1.1", 2)]
    assert "1 to 9" in found[0].chunk.text


def test_a_deleted_document_leaves_the_results(setup):
    setup.ingestor.run()
    document = setup.documents.all()[0]
    setup.documents.delete(document.id, actor="alice")
    report = setup.ingestor.run()

    assert report.deleted == 2
    assert setup.retriever.search("basket", k=5, kind=ChunkKind.SPEC) == []


def test_a_removed_test_file_leaves_the_results(setup):
    setup.ingestor.run()
    (setup.settings.sut_path / "tests" / "test_shop.py").unlink()
    report = setup.ingestor.run()

    assert report.deleted == 1
    assert setup.retriever.search("five items", k=5, kind=ChunkKind.TEST) == []


def test_a_changed_test_file_is_reindexed_under_its_new_hash(setup):
    setup.ingestor.run()
    setup.write("tests/test_shop.py", "def test_six_items():\n    assert True\n")
    setup.ingestor.run()

    found = setup.retriever.search("items", k=5, kind=ChunkKind.TEST)
    assert [p.chunk.symbol for p in found] == ["test_six_items"]
    assert found[0].chunk.sha == "abc123"


def test_a_file_that_cannot_be_parsed_is_reported_and_skipped(setup):
    setup.write("tests/test_broken.py", "def test_x(:\n")
    report = setup.ingestor.run()

    assert any("test_broken.py" in message for message in report.errors)
    assert report.indexed["test"] == 1


def test_held_out_text_is_refused_not_indexed(setup):
    setup.write("tests/test_leak.py", "def test_ref():\n    # REF-007 expected value\n    assert True\n")

    with pytest.raises(HeldOutDocument):
        setup.ingestor.run()
    assert setup.retriever.search("REF-007 expected", k=5) == []


def test_held_out_folders_inside_an_allowed_folder_are_skipped(setup):
    setup.write("tests/evaluation/test_hidden.py", "def test_hidden_case():\n    assert True\n")
    report = setup.ingestor.run()

    assert any("test_hidden.py" in message for message in report.errors)
    assert setup.retriever.search("hidden case", k=5) == []


def test_the_index_never_holds_a_reference_identifier(setup):
    setup.ingestor.run()
    dumped = json.dumps([c.model_dump(mode="json") for c in setup.index._chunks.values()])

    assert "REF-" not in dumped and "reference_cases" not in dumped


def test_criteria_are_found_by_their_wording_without_the_spec_reference(setup):
    setup.ingestor.run()

    found = setup.retriever.search("basket of 6 items refused", k=3, kind=ChunkKind.CRITERION)
    assert found[0].chunk.criterion_id == "AC-1-2"
