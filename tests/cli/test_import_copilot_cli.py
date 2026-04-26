"""Tests for import_copilot_cli command."""

import json

import pytest
import yaml
from typer.testing import CliRunner

from basic_memory.cli.app import import_app
from basic_memory.cli.commands import import_copilot_cli  # noqa
from basic_memory.config import get_project_config

# Set up CLI runner
runner = CliRunner()


@pytest.fixture
def sample_session_events():
    """Sample events.jsonl content."""
    return [
        {
            "type": "session.start",
            "data": {"sessionId": "test-session-id"},
            "id": "ev1",
            "timestamp": "2026-04-26T11:09:24.069Z",
            "parentId": None,
        },
        {
            "type": "session.model_change",
            "data": {"newModel": "test-model-v1"},
            "id": "ev2",
            "timestamp": "2026-04-26T11:09:25.000Z",
            "parentId": "ev1",
        },
        {
            "type": "user.message",
            "data": {
                "content": "What is this project?",
                "transformedContent": "<current_datetime>...</current_datetime>\nWhat is this project?",
                "attachments": [],
            },
            "id": "ev3",
            "timestamp": "2026-04-26T11:09:32.000Z",
            "parentId": "ev2",
        },
        {
            "type": "assistant.message",
            "data": {
                "content": "This is a test project.",
                "toolRequests": [],
            },
            "id": "ev4",
            "timestamp": "2026-04-26T11:09:35.000Z",
            "parentId": "ev3",
        },
        {
            "type": "session.shutdown",
            "data": {},
            "id": "ev5",
            "timestamp": "2026-04-26T11:10:00.000Z",
            "parentId": "ev4",
        },
    ]


@pytest.fixture
def sample_workspace():
    """Sample workspace.yaml content."""
    return {
        "id": "test-session-id",
        "cwd": "/dev/project",
        "repository": "testorg/test-repo",
        "branch": "main",
        "summary": "Test CLI Session",
        "created_at": "2026-04-26T11:09:31.271Z",
        "updated_at": "2026-04-26T11:10:47.625Z",
    }


@pytest.fixture
def session_state_dir(tmp_path, sample_session_events, sample_workspace):
    """Create a mock session-state directory with one session."""
    state_dir = tmp_path / "session-state"
    state_dir.mkdir()

    session_dir = state_dir / "test-session-id"
    session_dir.mkdir()

    (session_dir / "workspace.yaml").write_text(yaml.dump(sample_workspace), encoding="utf-8")
    (session_dir / "events.jsonl").write_text(
        "\n".join(json.dumps(ev) for ev in sample_session_events),
        encoding="utf-8",
    )

    return state_dir


def test_import_copilot_cli_command_success(tmp_path, session_state_dir, monkeypatch):
    """Test successful Copilot CLI session import via command."""
    monkeypatch.setenv("HOME", str(tmp_path))
    config = get_project_config()
    config.home = tmp_path

    result = runner.invoke(import_app, ["copilot-cli", str(session_state_dir)])
    assert result.exit_code == 0
    assert "Import complete" in result.output
    assert "Imported 1 sessions" in result.output
    assert "Containing 1 user messages" in result.output


def test_import_copilot_cli_command_dir_not_found(tmp_path):
    """Test error handling for nonexistent directory."""
    nonexistent = tmp_path / "nonexistent"
    result = runner.invoke(import_app, ["copilot-cli", str(nonexistent)])
    assert result.exit_code == 1
    assert "Directory not found" in result.output


def test_import_copilot_cli_command_not_a_directory(tmp_path):
    """Test error handling when path is a file, not directory."""
    file_path = tmp_path / "not-a-dir"
    file_path.write_text("just a file", encoding="utf-8")
    result = runner.invoke(import_app, ["copilot-cli", str(file_path)])
    assert result.exit_code == 1
    assert "Not a directory" in result.output


def test_import_copilot_cli_empty_session_state(tmp_path, monkeypatch):
    """Test import with empty session-state directory."""
    monkeypatch.setenv("HOME", str(tmp_path))
    state_dir = tmp_path / "empty-state"
    state_dir.mkdir()

    result = runner.invoke(import_app, ["copilot-cli", str(state_dir)])
    assert result.exit_code == 0
    assert "No matching sessions found" in result.output


def test_import_copilot_cli_with_custom_folder(tmp_path, session_state_dir, monkeypatch):
    """Test import with custom destination folder."""
    monkeypatch.setenv("HOME", str(tmp_path))
    config = get_project_config()
    config.home = tmp_path

    result = runner.invoke(
        import_app,
        ["copilot-cli", str(session_state_dir), "--folder", "my-sessions"],
    )
    assert result.exit_code == 0

    # Check files in custom folder
    custom_folder = tmp_path / "my-sessions"
    assert custom_folder.exists()
    files = list(custom_folder.glob("*.md"))
    assert len(files) == 1


def test_import_copilot_cli_filter_by_repository(
    tmp_path, session_state_dir, sample_session_events, monkeypatch
):
    """Test filtering by repository."""
    monkeypatch.setenv("HOME", str(tmp_path))
    config = get_project_config()
    config.home = tmp_path

    # Add a second session from a different repo
    other_session = session_state_dir / "other-session-id"
    other_session.mkdir()
    (other_session / "workspace.yaml").write_text(
        yaml.dump(
            {
                "id": "other-session-id",
                "repository": "other/repo",
                "summary": "Other Session",
                "created_at": "2026-04-26T12:00:00.000Z",
                "updated_at": "2026-04-26T12:05:00.000Z",
            }
        ),
        encoding="utf-8",
    )
    (other_session / "events.jsonl").write_text(
        "\n".join(json.dumps(ev) for ev in sample_session_events),
        encoding="utf-8",
    )

    # Filter to only testorg/test-repo
    result = runner.invoke(
        import_app,
        [
            "copilot-cli",
            str(session_state_dir),
            "--repository",
            "testorg/test-repo",
        ],
    )
    assert result.exit_code == 0
    assert "Imported 1 sessions" in result.output


def test_import_copilot_cli_filter_by_session_id(tmp_path, session_state_dir, monkeypatch):
    """Test importing a specific session by UUID."""
    monkeypatch.setenv("HOME", str(tmp_path))
    config = get_project_config()
    config.home = tmp_path

    result = runner.invoke(
        import_app,
        [
            "copilot-cli",
            str(session_state_dir),
            "--session",
            "test-session-id",
        ],
    )
    assert result.exit_code == 0
    assert "Imported 1 sessions" in result.output


def test_import_copilot_cli_filter_nonexistent_session(tmp_path, session_state_dir, monkeypatch):
    """Test filtering by nonexistent session ID."""
    monkeypatch.setenv("HOME", str(tmp_path))

    result = runner.invoke(
        import_app,
        [
            "copilot-cli",
            str(session_state_dir),
            "--session",
            "nonexistent-session-id",
        ],
    )
    assert result.exit_code == 0
    assert "Session not found" in result.output or "No matching sessions" in result.output


def test_import_copilot_cli_filter_by_after_date(tmp_path, session_state_dir, monkeypatch):
    """Test filtering by --after date."""
    monkeypatch.setenv("HOME", str(tmp_path))
    config = get_project_config()
    config.home = tmp_path

    # After a future date — should find nothing
    result = runner.invoke(
        import_app,
        [
            "copilot-cli",
            str(session_state_dir),
            "--after",
            "2027-01-01",
        ],
    )
    assert result.exit_code == 0
    assert "No matching sessions" in result.output

    # After a past date — should find the session
    result = runner.invoke(
        import_app,
        [
            "copilot-cli",
            str(session_state_dir),
            "--after",
            "2026-01-01",
        ],
    )
    assert result.exit_code == 0
    assert "Imported 1 sessions" in result.output


def test_import_copilot_cli_creates_correct_markdown(tmp_path, session_state_dir, monkeypatch):
    """Test that generated markdown has expected content."""
    monkeypatch.setenv("HOME", str(tmp_path))
    config = get_project_config()
    config.home = tmp_path

    runner.invoke(import_app, ["copilot-cli", str(session_state_dir)])

    # Find the generated file
    session_dir = tmp_path / "copilot-sessions"
    files = list(session_dir.glob("*.md"))
    assert len(files) == 1

    content = files[0].read_text(encoding="utf-8")
    # Uses raw content, not transformedContent
    assert "What is this project?" in content
    assert "This is a test project." in content
    assert "<current_datetime>" not in content
