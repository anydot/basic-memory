"""Copilot CLI session import service for Basic Memory."""

import json
import logging
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

from basic_memory.importers.base import Importer
from basic_memory.importers.utils import clean_filename
from basic_memory.markdown.schemas import EntityFrontmatter, EntityMarkdown
from basic_memory.schemas.importer import CopilotCliImportResult

logger = logging.getLogger(__name__)


# --- Session data structures ---


@dataclass
class AssistantMessage:
    """A single assistant text response within a turn."""

    content: str
    timestamp: str


@dataclass
class Turn:
    """A user turn and its assistant responses, with tool usage summary."""

    user_content: str
    timestamp: str
    assistant_messages: list[AssistantMessage] = field(default_factory=list)
    tools_used: Counter = field(default_factory=Counter)
    failed_tools: list[dict[str, str]] = field(default_factory=list)
    attachments: list[str] = field(default_factory=list)


@dataclass
class SessionData:
    """Normalized session data extracted from events.jsonl + workspace.yaml."""

    session_id: str
    title: str
    created_at: str
    updated_at: str
    turns: list[Turn]
    repository: Optional[str] = None
    branch: Optional[str] = None
    cwd: Optional[str] = None
    models: list[str] = field(default_factory=list)
    ended_at: Optional[str] = None


class CopilotCliImporter(Importer[CopilotCliImportResult]):
    """Service for importing Copilot CLI sessions.

    Reads session directories from ~/.copilot/session-state/ and converts
    them to Basic Memory conversation entities. Each session becomes one
    markdown file with frontmatter metadata and filtered conversation content.
    """

    def handle_error(  # pragma: no cover
        self, message: str, error: Optional[Exception] = None
    ) -> CopilotCliImportResult:
        """Return a failed CopilotCliImportResult with an error message."""
        error_msg = f"{message}: {error}" if error else message
        return CopilotCliImportResult(
            import_count={},
            success=False,
            error_message=error_msg,
        )

    async def import_data(
        self, source_data: list[SessionData], destination_folder: str, **kwargs: Any
    ) -> CopilotCliImportResult:
        """Import sessions from pre-parsed Copilot CLI session data.

        Args:
            source_data: List of SessionData objects, already parsed from disk.
            destination_folder: Destination folder within the project.
            **kwargs: Additional keyword arguments.

        Returns:
            CopilotCliImportResult containing statistics and status of the import.
        """
        try:
            await self.ensure_folder_exists(destination_folder)

            sessions_imported = 0
            messages_imported = 0

            for session in source_data:
                # Trigger: session has no turns (no user messages)
                # Why: empty/crashed sessions produce empty files with no value
                # Outcome: skip and don't count them
                if not session.turns:
                    continue

                # Build filename: YYYYMMDD-{clean_title}-{short_id}.md
                date_str = _extract_date_prefix(session.created_at)
                clean_title = clean_filename(session.title)
                short_id = session.session_id[:8]
                relative_path = (
                    f"{destination_folder}/{date_str}-{clean_title}-{short_id}"
                    if destination_folder
                    else f"{date_str}-{clean_title}-{short_id}"
                )
                permalink, file_path = self.build_import_paths(relative_path)

                entity = self._build_entity(session, permalink)
                await self.write_entity(entity, file_path)

                sessions_imported += 1
                messages_imported += len(session.turns)

            return CopilotCliImportResult(
                import_count={
                    "sessions": sessions_imported,
                    "messages": messages_imported,
                },
                success=True,
                sessions=sessions_imported,
                messages=messages_imported,
            )

        except Exception as e:  # pragma: no cover
            logger.exception("Failed to import Copilot CLI sessions")
            return self.handle_error("Failed to import Copilot CLI sessions", e)

    # --- Entity construction ---

    def _build_entity(self, session: SessionData, permalink: str) -> EntityMarkdown:
        """Build a Basic Memory entity from parsed session data."""
        # Determine primary model (last model change wins)
        model = session.models[-1] if session.models else "unknown"

        metadata: Dict[str, Any] = {
            "type": "copilot-session",
            "title": session.title,
            "created": session.created_at,
            "modified": session.updated_at,
            "permalink": permalink,
            "session_id": session.session_id,
        }

        # Only include fields when available
        if session.repository:
            metadata["repository"] = session.repository
        if session.branch:
            metadata["branch"] = session.branch
        if model != "unknown":
            metadata["model"] = model

        content = self._format_session_markdown(session, model)

        return EntityMarkdown(
            frontmatter=EntityFrontmatter(metadata=metadata),
            content=content,
        )

    def _format_session_markdown(self, session: SessionData, model: str) -> str:
        """Format session as filtered markdown conversation."""
        lines = [f"# {session.title}\n"]

        # --- Observations section ---
        lines.append("## Observations")
        if session.repository:
            obs = f"- [context] Repository: {session.repository}"
            if session.branch:
                obs += f", Branch: {session.branch}"
            lines.append(obs)
        if session.cwd:
            lines.append(f"- [context] Working directory: {session.cwd}")
        if model != "unknown":
            lines.append(f"- [model] {model}")

        # Aggregate tool usage across all turns
        total_tools: Counter = Counter()
        for turn in session.turns:
            total_tools.update(turn.tools_used)
        if total_tools:
            tool_summary = ", ".join(
                f"{name}({count})" for name, count in total_tools.most_common()
            )
            total_count = sum(total_tools.values())
            lines.append(f"- [tools] {total_count} tool calls: {tool_summary}")

        lines.append(f"- [turns] {len(session.turns)} conversation turns")
        lines.append("")

        # --- Relations section ---
        if session.repository:
            lines.append("## Relations")
            lines.append(f"- worked_on [[{session.repository}]]")
            lines.append("")

        # --- Conversation section ---
        lines.append("## Conversation")
        lines.append("")

        for turn in session.turns:
            ts = _format_short_timestamp(turn.timestamp)

            # User message
            lines.append(f"### User ({ts})")
            lines.append(turn.user_content)

            # Attachments
            if turn.attachments:
                for att in turn.attachments:
                    lines.append(f"\n**Attachment: {att}**")

            lines.append("")

            # Tool usage summary — once per turn, before assistant responses
            if turn.tools_used:
                tool_list = ", ".join(
                    f"{name}({count})" for name, count in turn.tools_used.most_common()
                )
                lines.append(f"*[Tools: {tool_list}]*\n")

            # Assistant responses
            for msg in turn.assistant_messages:
                asst_ts = _format_short_timestamp(msg.timestamp)
                lines.append(f"### Assistant ({asst_ts})")

                lines.append(msg.content)

                # Failed tool results
                if turn.failed_tools:
                    lines.append("\n**Failed tool calls:**")
                    for fail in turn.failed_tools:
                        result = fail.get("result", "")
                        if len(result) > 200:
                            result = result[:200] + "..."
                        lines.append(f"- `{fail['name']}`: {result}")

                lines.append("")

        return "\n".join(lines)


# --- Session parsing (called by CLI, not by importer) ---


def parse_session_dir(session_dir: Path) -> Optional[SessionData]:
    """Parse a single session directory into a SessionData object.

    Reads workspace.yaml for metadata and events.jsonl for conversation content.
    Returns None if the session is invalid or has no user messages.

    Args:
        session_dir: Path to a session-state/{uuid}/ directory.

    Returns:
        SessionData if valid, None if the session should be skipped.
    """
    events_file = session_dir / "events.jsonl"
    workspace_file = session_dir / "workspace.yaml"

    if not events_file.exists():
        return None

    # --- Parse workspace.yaml for metadata ---
    workspace: Dict[str, Any] = {}
    if workspace_file.exists():
        try:
            workspace = yaml.safe_load(workspace_file.read_text(encoding="utf-8")) or {}
        except Exception:
            logger.warning(f"Failed to parse workspace.yaml in {session_dir.name}")

    session_id = workspace.get("id", session_dir.name)
    repository = workspace.get("repository")
    branch = workspace.get("branch")
    cwd = workspace.get("cwd")
    created_at = workspace.get("created_at", "")
    updated_at = workspace.get("updated_at", created_at)

    # --- Stream-parse events.jsonl ---
    turns: list[Turn] = []
    current_turn: Optional[Turn] = None
    models: list[str] = []
    ended_at: Optional[str] = None
    first_user_content: Optional[str] = None

    try:
        for line in events_file.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue

            event_type = event.get("type", "")
            data = event.get("data", {})
            timestamp = event.get("timestamp", "")

            if event_type == "session.model_change":
                new_model = data.get("newModel")
                if new_model:
                    models.append(new_model)

            elif event_type == "session.shutdown":
                ended_at = timestamp

            elif event_type == "session.resume":
                # Extract context if available (may contain repo/branch)
                context = data.get("context", {})
                if not repository and context.get("repository"):
                    repository = context["repository"]
                if not branch and context.get("branch"):
                    branch = context["branch"]

            elif event_type == "session.start":
                # Some session.start events include context
                context = data.get("context", {})
                if not repository and context.get("repository"):
                    repository = context["repository"]
                if not branch and context.get("branch"):
                    branch = context["branch"]
                if not cwd and context.get("cwd"):
                    cwd = context["cwd"]

            elif event_type == "user.message":
                # Finalize previous turn
                if current_turn is not None:
                    turns.append(current_turn)

                content = data.get("content", "")
                if first_user_content is None:
                    first_user_content = content

                attachments = [
                    att.get("display_name") or att.get("path", "attachment")
                    for att in data.get("attachments", [])
                    if att
                ]

                current_turn = Turn(
                    user_content=content,
                    timestamp=timestamp,
                    attachments=attachments,
                )

            elif event_type == "assistant.message" and current_turn is not None:
                text = data.get("content", "")
                tool_requests = data.get("toolRequests", [])

                for tr in tool_requests:
                    tool_name = tr.get("name", "unknown")
                    current_turn.tools_used[tool_name] += 1

                if text:
                    current_turn.assistant_messages.append(
                        AssistantMessage(content=text, timestamp=timestamp)
                    )

            elif event_type == "tool.execution_complete" and current_turn is not None:
                # Only keep failed tool results for debugging signal
                if not data.get("success", True):
                    result_data = data.get("result", {})
                    result_content = ""
                    if isinstance(result_data, dict):
                        result_content = result_data.get("content", str(result_data))
                    else:
                        result_content = str(result_data)

                    current_turn.failed_tools.append(
                        {
                            "name": data.get("toolName", "unknown"),
                            "result": result_content,
                        }
                    )

    except Exception:
        logger.warning(f"Failed to parse events.jsonl in {session_dir.name}")
        return None

    # Finalize last turn
    if current_turn is not None:
        turns.append(current_turn)

    # Skip sessions with no user messages
    if not turns:
        return None

    # Derive title: prefer workspace summary, fall back to first user message
    title = workspace.get("summary") or ""
    if not title and first_user_content:
        title = first_user_content[:80]
        if len(first_user_content) > 80:
            title += "..."
    if not title:
        title = f"Session {session_id[:8]}"

    return SessionData(
        session_id=session_id,
        title=title,
        created_at=created_at,
        updated_at=updated_at,
        turns=turns,
        repository=repository,
        branch=branch,
        cwd=cwd,
        models=models,
        ended_at=ended_at,
    )


# --- Helpers ---


def _extract_date_prefix(timestamp_str: str) -> str:
    """Extract YYYYMMDD date prefix from an ISO timestamp string."""
    if not timestamp_str:
        return datetime.now().strftime("%Y%m%d")
    try:
        dt = datetime.fromisoformat(timestamp_str.replace("Z", "+00:00"))
        return dt.strftime("%Y%m%d")
    except (ValueError, TypeError):
        return datetime.now().strftime("%Y%m%d")


def _format_short_timestamp(timestamp_str: str) -> str:
    """Format an ISO timestamp as a short HH:MM:SS string."""
    if not timestamp_str:
        return ""
    try:
        dt = datetime.fromisoformat(timestamp_str.replace("Z", "+00:00"))
        return dt.strftime("%H:%M:%S")
    except (ValueError, TypeError):
        return timestamp_str[:19] if len(timestamp_str) >= 19 else timestamp_str
