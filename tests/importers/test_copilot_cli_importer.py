"""Tests for the Copilot CLI importer."""

import json
from collections import Counter

import pytest
import yaml

from basic_memory.importers.copilot_cli_importer import (
    AssistantMessage,
    CopilotCliImporter,
    SessionData,
    Turn,
    _extract_date_prefix,
    _format_short_timestamp,
    parse_session_dir,
)
from basic_memory.markdown.entity_parser import EntityParser
from basic_memory.markdown.markdown_processor import MarkdownProcessor
from basic_memory.services.file_service import FileService


# --- Fixtures ---


@pytest.fixture
def copilot_importer(tmp_path):
    """Create a CopilotCliImporter instance for testing."""
    entity_parser = EntityParser(base_path=tmp_path)
    markdown_processor = MarkdownProcessor(entity_parser=entity_parser)
    file_service = FileService(base_path=tmp_path, markdown_processor=markdown_processor)
    return CopilotCliImporter(tmp_path, markdown_processor, file_service)


@pytest.fixture
def sample_session_data():
    """Create a minimal SessionData for testing."""
    return SessionData(
        session_id="47b37c0b-b6d1-4afe-bcfa-2a8eef0c295e",
        title="Test Session",
        created_at="2026-04-26T11:09:31.271Z",
        updated_at="2026-04-26T11:10:47.625Z",
        turns=[
            Turn(
                user_content="Hello, how are you?",
                timestamp="2026-04-26T11:09:32.000Z",
                assistant_messages=[
                    AssistantMessage(
                        content="I'm doing well! How can I help?",
                        timestamp="2026-04-26T11:09:35.000Z",
                    )
                ],
                tools_used=Counter(),
                failed_tools=[],
                attachments=[],
            ),
        ],
        repository="anydot/basic-memory",
        branch="main",
        cwd="/dev/project",
        models=["claude-opus-4.6-1m"],
        ended_at="2026-04-26T11:10:47.625Z",
    )


@pytest.fixture
def sample_workspace_yaml():
    """Sample workspace.yaml content as a dict."""
    return {
        "id": "47b37c0b-b6d1-4afe-bcfa-2a8eef0c295e",
        "cwd": "/dev/project",
        "git_root": "/dev/project",
        "repository": "anydot/basic-memory",
        "host_type": "github",
        "branch": "main",
        "summary": "Test Session Summary",
        "summary_count": 0,
        "created_at": "2026-04-26T11:09:31.271Z",
        "updated_at": "2026-04-26T11:10:47.625Z",
    }


@pytest.fixture
def sample_events():
    """Sample events for events.jsonl."""
    return [
        {
            "type": "session.start",
            "data": {
                "sessionId": "47b37c0b-b6d1-4afe-bcfa-2a8eef0c295e",
                "version": 1,
                "startTime": "2026-04-26T11:09:24.069Z",
            },
            "id": "ev1",
            "timestamp": "2026-04-26T11:09:24.069Z",
            "parentId": None,
        },
        {
            "type": "session.model_change",
            "data": {"newModel": "claude-opus-4.6-1m"},
            "id": "ev2",
            "timestamp": "2026-04-26T11:09:25.000Z",
            "parentId": "ev1",
        },
        {
            "type": "user.message",
            "data": {
                "content": "What is this project about?",
                "transformedContent": "<current_datetime>...</current_datetime>\n\nWhat is this project about?",
                "attachments": [],
            },
            "id": "ev3",
            "timestamp": "2026-04-26T11:09:32.000Z",
            "parentId": "ev2",
        },
        {
            "type": "assistant.turn_start",
            "data": {"turnId": "0"},
            "id": "ev4",
            "timestamp": "2026-04-26T11:09:32.001Z",
            "parentId": "ev3",
        },
        {
            "type": "assistant.message",
            "data": {
                "content": "",
                "toolRequests": [
                    {"toolCallId": "tc1", "name": "view", "type": "function"},
                    {"toolCallId": "tc2", "name": "grep", "type": "function"},
                ],
            },
            "id": "ev5",
            "timestamp": "2026-04-26T11:09:33.000Z",
            "parentId": "ev4",
        },
        {
            "type": "tool.execution_complete",
            "data": {
                "toolCallId": "tc1",
                "toolName": "view",
                "success": True,
                "result": {"content": "lots of file content here..."},
            },
            "id": "ev6",
            "timestamp": "2026-04-26T11:09:34.000Z",
            "parentId": "ev5",
        },
        {
            "type": "tool.execution_complete",
            "data": {
                "toolCallId": "tc2",
                "toolName": "grep",
                "success": False,
                "result": {"content": "No matches found"},
            },
            "id": "ev7",
            "timestamp": "2026-04-26T11:09:34.500Z",
            "parentId": "ev5",
        },
        {
            "type": "assistant.message",
            "data": {
                "content": "This is a knowledge management project built on MCP.",
                "toolRequests": [],
            },
            "id": "ev8",
            "timestamp": "2026-04-26T11:09:40.000Z",
            "parentId": "ev7",
        },
        {
            "type": "assistant.turn_end",
            "data": {"turnId": "0"},
            "id": "ev9",
            "timestamp": "2026-04-26T11:09:40.001Z",
            "parentId": "ev8",
        },
        {
            "type": "session.shutdown",
            "data": {},
            "id": "ev10",
            "timestamp": "2026-04-26T11:10:00.000Z",
            "parentId": "ev9",
        },
    ]


@pytest.fixture
def session_dir(tmp_path, sample_workspace_yaml, sample_events):
    """Create a complete session directory for testing."""
    session_path = tmp_path / "47b37c0b-b6d1-4afe-bcfa-2a8eef0c295e"
    session_path.mkdir()

    # Write workspace.yaml
    (session_path / "workspace.yaml").write_text(yaml.dump(sample_workspace_yaml), encoding="utf-8")

    # Write events.jsonl
    events_content = "\n".join(json.dumps(ev) for ev in sample_events)
    (session_path / "events.jsonl").write_text(events_content, encoding="utf-8")

    return session_path


# --- Tests for parse_session_dir ---


def test_parse_session_dir_success(session_dir):
    """Test successful parsing of a session directory."""
    result = parse_session_dir(session_dir)

    assert result is not None
    assert result.session_id == "47b37c0b-b6d1-4afe-bcfa-2a8eef0c295e"
    assert result.title == "Test Session Summary"
    assert result.repository == "anydot/basic-memory"
    assert result.branch == "main"
    assert result.cwd == "/dev/project"
    assert len(result.turns) == 1
    assert result.turns[0].user_content == "What is this project about?"
    assert len(result.turns[0].assistant_messages) == 1
    assert "knowledge management" in result.turns[0].assistant_messages[0].content
    assert result.models == ["claude-opus-4.6-1m"]
    assert result.ended_at == "2026-04-26T11:10:00.000Z"


def test_parse_session_dir_captures_tool_usage(session_dir):
    """Test that tool usage is summarized correctly."""
    result = parse_session_dir(session_dir)

    assert result is not None
    turn = result.turns[0]
    assert turn.tools_used["view"] == 1
    assert turn.tools_used["grep"] == 1


def test_parse_session_dir_captures_failed_tools(session_dir):
    """Test that failed tool executions are captured."""
    result = parse_session_dir(session_dir)

    assert result is not None
    turn = result.turns[0]
    assert len(turn.failed_tools) == 1
    assert turn.failed_tools[0]["name"] == "grep"
    assert "No matches found" in turn.failed_tools[0]["result"]


def test_parse_session_dir_no_events_file(tmp_path):
    """Test handling of session without events.jsonl."""
    session_path = tmp_path / "no-events-session"
    session_path.mkdir()
    (session_path / "workspace.yaml").write_text("id: test\n", encoding="utf-8")

    result = parse_session_dir(session_path)
    assert result is None


def test_parse_session_dir_empty_events(tmp_path):
    """Test handling of session with empty events.jsonl (no user messages)."""
    session_path = tmp_path / "empty-events-session"
    session_path.mkdir()

    events = [
        {
            "type": "session.start",
            "data": {"sessionId": "empty-session"},
            "id": "ev1",
            "timestamp": "2026-04-26T11:09:24.069Z",
            "parentId": None,
        },
        {
            "type": "session.shutdown",
            "data": {},
            "id": "ev2",
            "timestamp": "2026-04-26T11:09:25.000Z",
            "parentId": "ev1",
        },
    ]
    (session_path / "events.jsonl").write_text(
        "\n".join(json.dumps(ev) for ev in events), encoding="utf-8"
    )
    (session_path / "workspace.yaml").write_text(
        yaml.dump({"id": "empty-session", "created_at": "2026-04-26T11:09:24.069Z"}),
        encoding="utf-8",
    )

    result = parse_session_dir(session_path)
    assert result is None


def test_parse_session_dir_no_workspace(tmp_path):
    """Test parsing session without workspace.yaml — uses dir name as ID."""
    session_path = tmp_path / "abc12345-no-workspace"
    session_path.mkdir()

    events = [
        {
            "type": "user.message",
            "data": {"content": "hello", "attachments": []},
            "id": "ev1",
            "timestamp": "2026-04-26T11:09:32.000Z",
            "parentId": None,
        },
        {
            "type": "assistant.message",
            "data": {"content": "hi there", "toolRequests": []},
            "id": "ev2",
            "timestamp": "2026-04-26T11:09:33.000Z",
            "parentId": "ev1",
        },
    ]
    (session_path / "events.jsonl").write_text(
        "\n".join(json.dumps(ev) for ev in events), encoding="utf-8"
    )

    result = parse_session_dir(session_path)
    assert result is not None
    assert result.session_id == "abc12345-no-workspace"
    # Title falls back to first user message content
    assert result.title == "hello"


def test_parse_session_dir_uses_content_not_transformed(tmp_path):
    """Test that raw content is used, not transformedContent."""
    session_path = tmp_path / "content-test"
    session_path.mkdir()

    events = [
        {
            "type": "user.message",
            "data": {
                "content": "Simple question",
                "transformedContent": "<current_datetime>2026-04-26</current_datetime>\n\nSimple question\n\n<reminder>...</reminder>",
                "attachments": [],
            },
            "id": "ev1",
            "timestamp": "2026-04-26T11:09:32.000Z",
            "parentId": None,
        },
        {
            "type": "assistant.message",
            "data": {"content": "Simple answer", "toolRequests": []},
            "id": "ev2",
            "timestamp": "2026-04-26T11:09:33.000Z",
            "parentId": "ev1",
        },
    ]
    (session_path / "events.jsonl").write_text(
        "\n".join(json.dumps(ev) for ev in events), encoding="utf-8"
    )

    result = parse_session_dir(session_path)
    assert result is not None
    assert result.turns[0].user_content == "Simple question"
    assert "<current_datetime>" not in result.turns[0].user_content


def test_parse_session_dir_multiple_turns(tmp_path):
    """Test parsing a session with multiple user/assistant turns."""
    session_path = tmp_path / "multi-turn"
    session_path.mkdir()

    events = [
        {
            "type": "user.message",
            "data": {"content": "First question", "attachments": []},
            "id": "ev1",
            "timestamp": "2026-04-26T11:09:32.000Z",
            "parentId": None,
        },
        {
            "type": "assistant.message",
            "data": {"content": "First answer", "toolRequests": []},
            "id": "ev2",
            "timestamp": "2026-04-26T11:09:33.000Z",
            "parentId": "ev1",
        },
        {
            "type": "user.message",
            "data": {"content": "Second question", "attachments": []},
            "id": "ev3",
            "timestamp": "2026-04-26T11:10:00.000Z",
            "parentId": "ev2",
        },
        {
            "type": "assistant.message",
            "data": {"content": "Second answer", "toolRequests": []},
            "id": "ev4",
            "timestamp": "2026-04-26T11:10:01.000Z",
            "parentId": "ev3",
        },
    ]
    (session_path / "events.jsonl").write_text(
        "\n".join(json.dumps(ev) for ev in events), encoding="utf-8"
    )

    result = parse_session_dir(session_path)
    assert result is not None
    assert len(result.turns) == 2
    assert result.turns[0].user_content == "First question"
    assert result.turns[1].user_content == "Second question"


def test_parse_session_dir_with_attachments(tmp_path):
    """Test parsing user messages with attachments."""
    session_path = tmp_path / "attachments-test"
    session_path.mkdir()

    events = [
        {
            "type": "user.message",
            "data": {
                "content": "Check this file",
                "attachments": [
                    {"display_name": "readme.md", "path": "/tmp/readme.md", "type": "file"},
                    {"path": "/tmp/other.py", "type": "file"},
                ],
            },
            "id": "ev1",
            "timestamp": "2026-04-26T11:09:32.000Z",
            "parentId": None,
        },
        {
            "type": "assistant.message",
            "data": {"content": "I see the file", "toolRequests": []},
            "id": "ev2",
            "timestamp": "2026-04-26T11:09:33.000Z",
            "parentId": "ev1",
        },
    ]
    (session_path / "events.jsonl").write_text(
        "\n".join(json.dumps(ev) for ev in events), encoding="utf-8"
    )

    result = parse_session_dir(session_path)
    assert result is not None
    assert result.turns[0].attachments == ["readme.md", "/tmp/other.py"]


def test_parse_session_dir_context_from_resume(tmp_path):
    """Test that repo/branch can be extracted from session.resume context."""
    session_path = tmp_path / "resume-context"
    session_path.mkdir()

    events = [
        {
            "type": "session.start",
            "data": {"sessionId": "resume-test"},
            "id": "ev1",
            "timestamp": "2026-04-26T11:09:24.000Z",
            "parentId": None,
        },
        {
            "type": "session.resume",
            "data": {
                "resumeTime": "2026-04-26T11:09:31.000Z",
                "context": {
                    "repository": "org/repo-from-resume",
                    "branch": "feature-branch",
                    "cwd": "/dev/project",
                },
            },
            "id": "ev2",
            "timestamp": "2026-04-26T11:09:31.000Z",
            "parentId": "ev1",
        },
        {
            "type": "user.message",
            "data": {"content": "test", "attachments": []},
            "id": "ev3",
            "timestamp": "2026-04-26T11:09:32.000Z",
            "parentId": "ev2",
        },
        {
            "type": "assistant.message",
            "data": {"content": "ok", "toolRequests": []},
            "id": "ev4",
            "timestamp": "2026-04-26T11:09:33.000Z",
            "parentId": "ev3",
        },
    ]
    (session_path / "events.jsonl").write_text(
        "\n".join(json.dumps(ev) for ev in events), encoding="utf-8"
    )
    # workspace.yaml without repository
    (session_path / "workspace.yaml").write_text(
        yaml.dump({"id": "resume-test", "created_at": "2026-04-26T11:09:24.000Z"}),
        encoding="utf-8",
    )

    result = parse_session_dir(session_path)
    assert result is not None
    assert result.repository == "org/repo-from-resume"
    assert result.branch == "feature-branch"


def test_parse_session_dir_multiple_model_changes(tmp_path):
    """Test that multiple model changes are all tracked."""
    session_path = tmp_path / "multi-model"
    session_path.mkdir()

    events = [
        {
            "type": "session.model_change",
            "data": {"newModel": "claude-haiku-4.5"},
            "id": "ev1",
            "timestamp": "2026-04-26T11:09:24.000Z",
            "parentId": None,
        },
        {
            "type": "session.model_change",
            "data": {"newModel": "claude-opus-4.7"},
            "id": "ev2",
            "timestamp": "2026-04-26T11:09:25.000Z",
            "parentId": "ev1",
        },
        {
            "type": "user.message",
            "data": {"content": "test", "attachments": []},
            "id": "ev3",
            "timestamp": "2026-04-26T11:09:32.000Z",
            "parentId": "ev2",
        },
        {
            "type": "assistant.message",
            "data": {"content": "ok", "toolRequests": []},
            "id": "ev4",
            "timestamp": "2026-04-26T11:09:33.000Z",
            "parentId": "ev3",
        },
    ]
    (session_path / "events.jsonl").write_text(
        "\n".join(json.dumps(ev) for ev in events), encoding="utf-8"
    )

    result = parse_session_dir(session_path)
    assert result is not None
    assert result.models == ["claude-haiku-4.5", "claude-opus-4.7"]


def test_parse_session_dir_malformed_json_lines(tmp_path):
    """Test that malformed JSON lines in events.jsonl are skipped gracefully."""
    session_path = tmp_path / "malformed-lines"
    session_path.mkdir()

    events_content = (
        "not valid json\n"
        '{"type":"user.message","data":{"content":"valid","attachments":[]},'
        '"id":"ev1","timestamp":"2026-04-26T11:09:32.000Z","parentId":null}\n'
        '{"type":"assistant.message","data":{"content":"reply","toolRequests":[]},'
        '"id":"ev2","timestamp":"2026-04-26T11:09:33.000Z","parentId":"ev1"}\n'
        "also not json\n"
    )
    (session_path / "events.jsonl").write_text(events_content, encoding="utf-8")

    result = parse_session_dir(session_path)
    assert result is not None
    assert len(result.turns) == 1
    assert result.turns[0].user_content == "valid"


# --- Tests for helper functions ---


def test_extract_date_prefix_iso():
    """Test date extraction from ISO timestamp."""
    assert _extract_date_prefix("2026-04-26T11:09:31.271Z") == "20260426"


def test_extract_date_prefix_empty():
    """Test date extraction with empty string falls back to today."""
    result = _extract_date_prefix("")
    # Should be today's date
    assert len(result) == 8
    assert result.isdigit()


def test_extract_date_prefix_invalid():
    """Test date extraction with invalid string falls back to today."""
    result = _extract_date_prefix("not-a-date")
    assert len(result) == 8
    assert result.isdigit()


def test_format_short_timestamp():
    """Test short timestamp formatting."""
    assert _format_short_timestamp("2026-04-26T11:09:31.271Z") == "11:09:31"


def test_format_short_timestamp_empty():
    """Test short timestamp with empty string."""
    assert _format_short_timestamp("") == ""


def test_format_short_timestamp_invalid():
    """Test short timestamp with invalid string uses fallback."""
    result = _format_short_timestamp("not-a-timestamp-at-all")
    assert result == "not-a-timestamp-at-"  # First 19 chars


# --- Tests for CopilotCliImporter ---


@pytest.mark.asyncio
async def test_import_data_success(copilot_importer, sample_session_data):
    """Test successful import of session data."""
    result = await copilot_importer.import_data([sample_session_data], "sessions")

    assert result.success
    assert result.sessions == 1
    assert result.messages == 1


@pytest.mark.asyncio
async def test_import_data_creates_file(copilot_importer, sample_session_data, tmp_path):
    """Test that import creates the expected markdown file."""
    result = await copilot_importer.import_data([sample_session_data], "sessions")
    assert result.success

    # Check file was created with the expected name pattern
    session_dir = tmp_path / "sessions"
    assert session_dir.exists()
    files = list(session_dir.glob("*.md"))
    assert len(files) == 1

    # Check the filename includes date, title, and short ID
    filename = files[0].name
    assert "20260426" in filename
    assert "Test_Session" in filename
    assert "47b37c0b" in filename


@pytest.mark.asyncio
async def test_import_data_markdown_content(copilot_importer, sample_session_data, tmp_path):
    """Test that generated markdown has expected structure."""
    await copilot_importer.import_data([sample_session_data], "sessions")

    files = list((tmp_path / "sessions").glob("*.md"))
    content = files[0].read_text(encoding="utf-8")

    # Frontmatter
    assert "type: copilot-session" in content
    assert "session_id: 47b37c0b" in content
    assert "repository: anydot/basic-memory" in content

    # Title
    assert "# Test Session" in content

    # Observations
    assert "[context] Repository: anydot/basic-memory, Branch: main" in content
    assert "[model] claude-opus-4.6-1m" in content
    assert "[turns] 1 conversation turns" in content

    # Relations
    assert "worked_on [[anydot/basic-memory]]" in content

    # Conversation
    assert "### User" in content
    assert "Hello, how are you?" in content
    assert "### Assistant" in content
    assert "I'm doing well! How can I help?" in content


@pytest.mark.asyncio
async def test_import_data_skips_empty_sessions(copilot_importer):
    """Test that sessions with no turns are skipped."""
    empty_session = SessionData(
        session_id="empty-id",
        title="Empty Session",
        created_at="2026-04-26T11:09:31.271Z",
        updated_at="2026-04-26T11:10:47.625Z",
        turns=[],
    )

    result = await copilot_importer.import_data([empty_session], "sessions")
    assert result.success
    assert result.sessions == 0
    assert result.messages == 0


@pytest.mark.asyncio
async def test_import_data_multiple_sessions(copilot_importer, sample_session_data):
    """Test importing multiple sessions."""
    session2 = SessionData(
        session_id="second-session-id-12345678",
        title="Second Session",
        created_at="2026-04-27T10:00:00.000Z",
        updated_at="2026-04-27T10:05:00.000Z",
        turns=[
            Turn(
                user_content="Another question",
                timestamp="2026-04-27T10:00:01.000Z",
                assistant_messages=[
                    AssistantMessage(
                        content="Another answer",
                        timestamp="2026-04-27T10:00:05.000Z",
                    )
                ],
            ),
        ],
        models=["gpt-5.4"],
    )

    result = await copilot_importer.import_data([sample_session_data, session2], "sessions")
    assert result.success
    assert result.sessions == 2
    assert result.messages == 2


@pytest.mark.asyncio
async def test_import_data_with_tool_usage(copilot_importer, tmp_path):
    """Test that tool usage is summarized in the markdown."""
    session = SessionData(
        session_id="tools-session-id-12345678",
        title="Tool Usage Session",
        created_at="2026-04-26T11:09:31.000Z",
        updated_at="2026-04-26T11:10:00.000Z",
        turns=[
            Turn(
                user_content="Find something",
                timestamp="2026-04-26T11:09:32.000Z",
                assistant_messages=[
                    AssistantMessage(content="Found it!", timestamp="2026-04-26T11:09:40.000Z")
                ],
                tools_used=Counter({"view": 3, "grep": 2, "glob": 1}),
            ),
        ],
        models=["claude-opus-4.6-1m"],
    )

    await copilot_importer.import_data([session], "sessions")

    files = list((tmp_path / "sessions").glob("*.md"))
    content = files[0].read_text(encoding="utf-8")
    assert "[tools] 6 tool calls:" in content
    assert "view(3)" in content
    assert "grep(2)" in content


@pytest.mark.asyncio
async def test_import_data_with_failed_tools(copilot_importer, tmp_path):
    """Test that failed tool calls are included in the markdown."""
    session = SessionData(
        session_id="failed-tools-id-12345678",
        title="Failed Tools Session",
        created_at="2026-04-26T11:09:31.000Z",
        updated_at="2026-04-26T11:10:00.000Z",
        turns=[
            Turn(
                user_content="Do something",
                timestamp="2026-04-26T11:09:32.000Z",
                assistant_messages=[
                    AssistantMessage(
                        content="Tried but one tool failed.",
                        timestamp="2026-04-26T11:09:40.000Z",
                    )
                ],
                failed_tools=[
                    {"name": "powershell", "result": "Command not found: xyz"},
                ],
            ),
        ],
    )

    await copilot_importer.import_data([session], "sessions")

    files = list((tmp_path / "sessions").glob("*.md"))
    content = files[0].read_text(encoding="utf-8")
    assert "Failed tool calls" in content
    assert "`powershell`" in content
    assert "Command not found: xyz" in content


@pytest.mark.asyncio
async def test_import_data_session_without_repo(copilot_importer, tmp_path):
    """Test that sessions without repository info are handled gracefully."""
    session = SessionData(
        session_id="no-repo-id-1234567890ab",
        title="No Repo Session",
        created_at="2026-04-26T11:09:31.000Z",
        updated_at="2026-04-26T11:10:00.000Z",
        turns=[
            Turn(
                user_content="Quick question",
                timestamp="2026-04-26T11:09:32.000Z",
                assistant_messages=[
                    AssistantMessage(content="Quick answer", timestamp="2026-04-26T11:09:35.000Z")
                ],
            ),
        ],
    )

    await copilot_importer.import_data([session], "sessions")

    files = list((tmp_path / "sessions").glob("*.md"))
    content = files[0].read_text(encoding="utf-8")
    # Should NOT have repository in frontmatter or relations section
    assert "repository:" not in content
    assert "worked_on" not in content


@pytest.mark.asyncio
async def test_import_data_no_destination_folder(copilot_importer, tmp_path):
    """Test importing with empty destination folder."""
    session = SessionData(
        session_id="no-folder-id-1234567890ab",
        title="Root Session",
        created_at="2026-04-26T11:09:31.000Z",
        updated_at="2026-04-26T11:10:00.000Z",
        turns=[
            Turn(
                user_content="test",
                timestamp="2026-04-26T11:09:32.000Z",
                assistant_messages=[
                    AssistantMessage(content="ok", timestamp="2026-04-26T11:09:35.000Z")
                ],
            ),
        ],
    )

    result = await copilot_importer.import_data([session], "")
    assert result.success
    assert result.sessions == 1
