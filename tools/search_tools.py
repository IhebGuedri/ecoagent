"""
Grep-style search across the entire codebase.
Uses basic-open-agent-tools search utilities.
"""
from langchain_core.tools import tool
from basic_open_agent_tools import file_system


@tool
def search_files(pattern: str, directory: str = ".", file_extension: str = "") -> str:
    """
    Search (grep) for a regex pattern across all files in directory.
    Args:
        pattern: regex or plain text to search for
        directory: root folder to search (default: current dir)
        file_extension: filter by extension, e.g. '.py' (optional)
    Returns matched lines with file path and line number.
    """
    try:
        results = file_system.search_files_for_pattern(
            search_pattern=pattern,
            directory_path=directory,
            file_extension=file_extension if file_extension else None,
        )
        if not results:
            return f"No matches found for '{pattern}'"
        return results
    except Exception:
        # Fallback: pure Python grep
        import os
        import re

        matches = []
        for root, _, files in os.walk(directory):
            for fname in files:
                if file_extension and not fname.endswith(file_extension):
                    continue
                fpath = os.path.join(root, fname)
                try:
                    with open(fpath, "r", errors="ignore") as handle:
                        for i, line in enumerate(handle, 1):
                            if re.search(pattern, line):
                                matches.append(f"{fpath}:{i}: {line.rstrip()}")
                except Exception:
                    pass
        return "\n".join(matches) if matches else f"No matches for '{pattern}'"
