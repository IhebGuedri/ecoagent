"""
Uses basic-open-agent-tools for file system operations.
"""
import os
from langchain_core.tools import tool
from langgraph.types import interrupt
from basic_open_agent_tools import file_system


@tool
def read_file(path: str) -> str:
    """Read the full content of any file in the project. Returns content as string."""
    try:
        return file_system.read_file_to_string(file_path=path)
    except Exception as exc:
        return f"ERROR reading {path}: {exc}"


@tool
def write_file(path: str, content: str) -> str:
    """Create or overwrite a file with the given content."""
    try:
        file_system.write_file_from_string(
            file_path=path, content=content, skip_confirm=True
        )
        return f"Written: {path}"
    except Exception as exc:
        return f"ERROR writing {path}: {exc}"


@tool
def list_files(directory: str = ".") -> str:
    """List all files and folders in a directory recursively."""
    try:
        lines = []
        for root, dirs, files in os.walk(directory):
            # Skip hidden dirs
            dirs[:] = [d for d in dirs if not d.startswith(".")]
            level = root.replace(directory, "").count(os.sep)
            indent = "  " * level
            lines.append(f"{indent}{os.path.basename(root)}/")
            for fname in files:
                lines.append(f"{indent}  {fname}")
        return "\n".join(lines) if lines else f"(empty directory: {directory})"
    except Exception as exc:
        return f"ERROR listing {directory}: {exc}"


@tool
def delete_file(path: str) -> str:
    """Permanently delete a file from the project."""
    prompt = f"About to run: delete {path}. Confirm? [y/n]"
    answer = interrupt(prompt)
    answer_text = str(answer).strip().lower()
    if answer_text not in {"y", "yes"}:
        return f"Skipped delete: {path}"

    try:
        file_system.delete_file(file_path=path, skip_confirm=True)
        return f"Deleted: {path}"
    except Exception as exc:
        return f"ERROR deleting {path}: {exc}"


@tool
def rename_file(old_path: str, new_path: str) -> str:
    """Move or rename a file."""
    try:
        os.rename(old_path, new_path)
        return f"Renamed: {old_path} -> {new_path}"
    except Exception as exc:
        return f"ERROR renaming {old_path}: {exc}"
