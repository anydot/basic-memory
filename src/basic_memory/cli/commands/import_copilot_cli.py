"""Import command for Copilot CLI sessions."""

import logging
from datetime import datetime
from pathlib import Path
from typing import Annotated, Optional, Tuple

import typer
from rich.console import Console
from rich.panel import Panel

from basic_memory.cli.app import import_app
from basic_memory.cli.commands.command_utils import run_with_cleanup
from basic_memory.config import ConfigManager, get_project_config
from basic_memory.importers.copilot_cli_importer import (
    CopilotCliImporter,
    SessionData,
    parse_session_dir,
)
from basic_memory.markdown import EntityParser, MarkdownProcessor
from basic_memory.services.file_service import FileService

logger = logging.getLogger(__name__)

console = Console()

# Default Copilot CLI session-state path
DEFAULT_SESSION_STATE = Path.home() / ".copilot" / "session-state"


async def get_importer_dependencies() -> Tuple[MarkdownProcessor, FileService]:
    """Get MarkdownProcessor and FileService instances for importers."""
    config = get_project_config()
    app_config = ConfigManager().config
    entity_parser = EntityParser(config.home)
    markdown_processor = MarkdownProcessor(entity_parser, app_config=app_config)
    file_service = FileService(config.home, markdown_processor, app_config=app_config)
    return markdown_processor, file_service


def _collect_sessions(
    session_state_dir: Path,
    repository: Optional[str],
    after: Optional[str],
    session_id: Optional[str],
) -> list[SessionData]:
    """Walk session-state directory and parse sessions with filtering.

    Each session is parsed individually and filtered before being added to
    the result list. Malformed or empty sessions are silently skipped.

    Args:
        session_state_dir: Path to ~/.copilot/session-state/
        repository: Filter to only sessions from this repository.
        after: Filter to only sessions created after this date (YYYY-MM-DD).
        session_id: Import only this specific session UUID.

    Returns:
        List of parsed SessionData objects.
    """
    sessions: list[SessionData] = []
    after_dt = None
    if after:
        try:
            after_dt = datetime.fromisoformat(after)
        except ValueError:
            # Try date-only format
            try:
                after_dt = datetime.strptime(after, "%Y-%m-%d")
            except ValueError:
                console.print(f"[yellow]Warning: Could not parse --after date '{after}'[/yellow]")

    # Determine which session directories to scan
    if session_id:
        target = session_state_dir / session_id
        if target.is_dir():
            dirs = [target]
        else:
            console.print(f"[red]Session not found: {session_id}[/red]")
            return []
    else:
        dirs = sorted(
            [d for d in session_state_dir.iterdir() if d.is_dir()],
            key=lambda d: d.name,
        )

    skipped = 0
    for session_dir in dirs:
        session = parse_session_dir(session_dir)
        if session is None:
            skipped += 1
            continue

        # --- Apply filters ---

        # Repository filter
        if repository and session.repository != repository:
            continue

        # Date filter (compare against created_at from workspace.yaml)
        if after_dt and session.created_at:
            try:
                session_dt = datetime.fromisoformat(session.created_at.replace("Z", "+00:00"))
                # Make after_dt offset-aware if needed
                if after_dt.tzinfo is None and session_dt.tzinfo is not None:
                    from datetime import timezone

                    after_dt = after_dt.replace(tzinfo=timezone.utc)
                if session_dt < after_dt:
                    continue
            except (ValueError, TypeError):
                pass  # Can't parse date — include the session

        sessions.append(session)

    if skipped:
        console.print(f"[dim]Skipped {skipped} empty/invalid sessions[/dim]")

    return sessions


@import_app.command(name="copilot-cli", help="Import sessions from GitHub Copilot CLI.")
def import_copilot_cli(
    session_state_dir: Annotated[
        Path, typer.Argument(help="Path to Copilot CLI session-state directory")
    ] = DEFAULT_SESSION_STATE,
    folder: Annotated[
        str, typer.Option(help="Destination folder for imported sessions.")
    ] = "copilot-sessions",
    repository: Annotated[
        Optional[str],
        typer.Option(help="Filter: only import sessions from this repository."),
    ] = None,
    after: Annotated[
        Optional[str],
        typer.Option(help="Filter: only import sessions created after this date (YYYY-MM-DD)."),
    ] = None,
    session: Annotated[
        Optional[str],
        typer.Option(help="Import a single session by UUID."),
    ] = None,
):
    """Import Copilot CLI sessions from the local session-state directory.

    This command will:
    1. Scan session directories for events.jsonl and workspace.yaml
    2. Extract conversation content (user/assistant messages)
    3. Summarize tool usage without including verbose tool output
    4. Create markdown files for each session

    After importing, run 'bm reindex --search' to index the new files.
    """
    config = get_project_config()
    try:
        if not session_state_dir.exists():
            typer.echo(f"Error: Directory not found: {session_state_dir}", err=True)
            raise typer.Exit(1)

        if not session_state_dir.is_dir():
            typer.echo(f"Error: Not a directory: {session_state_dir}", err=True)
            raise typer.Exit(1)

        # Get importer dependencies
        markdown_processor, file_service = run_with_cleanup(get_importer_dependencies())

        # Create the importer
        importer = CopilotCliImporter(
            config.home, markdown_processor, file_service, project_name=config.name
        )

        # Collect and parse sessions (streaming per-session, filtered)
        console.print(f"\nScanning sessions in {session_state_dir}...")
        sessions = _collect_sessions(session_state_dir, repository, after, session)

        if not sessions:
            console.print("[yellow]No matching sessions found.[/yellow]")
            raise typer.Exit(0)

        console.print(
            f"Found {len(sessions)} sessions to import, writing to {config.home / folder}"
        )

        # Run the import
        result = run_with_cleanup(importer.import_data(sessions, folder))

        if not result.success:  # pragma: no cover
            typer.echo(f"Error during import: {result.error_message}", err=True)
            raise typer.Exit(1)

        # Show results
        console.print(
            Panel(
                f"[green]Import complete![/green]\n\n"
                f"Imported {result.sessions} sessions\n"
                f"Containing {result.messages} user messages",
                expand=False,
            )
        )

        console.print("\nRun 'bm reindex --search' to index the new files.")

    except typer.Exit:
        raise
    except Exception as e:
        logger.error("Import failed")
        typer.echo(f"Error during import: {e}", err=True)
        raise typer.Exit(1)
