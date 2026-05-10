"""Run shell commands: npm install, build, test, etc."""
import subprocess
from langchain_core.tools import tool
from langgraph.types import interrupt


@tool
def run_command(command: str, cwd: str = ".") -> str:
    """
    Execute a shell command (npm install, pytest, go build, etc.).
    Args:
        command: full shell command string
        cwd: working directory to run the command in
    Returns stdout + stderr.
    """
    prompt = f"About to run: {command}. Confirm? [y/n]"
    answer = interrupt(prompt)
    answer_text = str(answer).strip().lower()
    if answer_text not in {"y", "yes"}:
        return f"Skipped command: {command}"

    try:
        result = subprocess.run(
            command,
            shell=True,
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=120,
        )
        output = (result.stdout or "") + (result.stderr or "")
        status = "Exit 0" if result.returncode == 0 else f"Exit {result.returncode}"
        return f"{status}\n{output.strip()}"
    except subprocess.TimeoutExpired:
        return "Command timed out after 120s"
    except Exception as exc:
        return f"Error running command: {exc}"
