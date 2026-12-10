"""Middleware that exposes a persistent shell tool inside a podman container."""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING, Any

from langchain.agents.middleware._execution import (
    BaseExecutionPolicy,
    HostExecutionPolicy,
)
from langchain.agents.middleware.shell_tool import (
    SHELL_TOOL_NAME,
    ResilientShellToolMiddleware,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

# The session bash must own its command stream exclusively. Executed commands
# inherit fd 0, and programs that flip stdin to non-blocking (e.g. QEMU with
# `-nographic`, which sets O_NONBLOCK on the shared pipe) kill the session bash
# with exit 2 ("error reading input file: Resource temporarily unavailable") on
# its next read. The service bash therefore reads its commands from a private
# dup of the stdin stream (fd 3) while every command runs with fd 0 = /dev/null
# (which also stops stdin-reading commands from stealing or blocking the
# command stream). Reading the already-open fd 3 needs no permission check; a
# `cat` proxies it into a container-owned pipe (process substitution) which
# bash can safely reopen as its script. `podman exec -i` forwards stdin as a
# pipe, so the isolation requirement is the same for any piped stdin.
SESSION_STDIN_ISOLATION = "exec 3<&0 0</dev/null; exec bash <(cat <&3)"

# Generic description for a podman container shell. Amend it with deployment
# specifics (e.g. what the working directory covers) via `tool_description`.
PODMAN_SHELL_TOOL_DESCRIPTION = (
    "Run commands in a *persistent* bash shell inside your own dedicated container. "
    "CWD/PWD *does not reset* between shell tool calls (except when the session is "
    "*restarted*), so you do not need to prepend your commands with extra `cd ...`. "
    "The session keeps environment variables and cwd across calls; each command is "
    "subject to a timeout."
)

# Every stubbed virtual path links here; the directory and the marker file
# inside share the name so the hint survives however the agent stumbles onto it
# (`ls /` shows the links, `ls <virtual-path>/` shows the marker file).
VIRTUAL_PATH_MARKER = "/virtual_path__use_file_tools"


def _as_command_tuple(commands: Sequence[str] | str) -> tuple[str, ...]:
    """Normalize a single command/path or a sequence of them.

    A bare `str` is a `Sequence[str]` that would unpack per-character in tuple
    contexts, which must never happen.
    """
    return (commands,) if isinstance(commands, str) else tuple(commands)


def virtual_path_marker_commands(virtual_path_markers: Sequence[str] | str) -> tuple[str, ...]:
    """Startup commands that stub `virtual_path_markers` in the shell session.

    Args:
        virtual_path_markers: Absolute paths that exist only for other tools
            (e.g. file tools backed by a virtual filesystem), never in this
            shell. Each becomes a symlink to `VIRTUAL_PATH_MARKER`, whose name
            tells LLM agents to use those other tools instead.

    Returns:
        Idempotent startup commands, with failures forced to exit code 0 so a
        non-writable or pre-existing path cannot abort the session.
    """
    return (
        f"mkdir -p {VIRTUAL_PATH_MARKER} || :",
        f"touch {VIRTUAL_PATH_MARKER}/{Path(VIRTUAL_PATH_MARKER).name} || :",
        *(
            f"ln -sfn {VIRTUAL_PATH_MARKER} {path.rstrip('/')} || :"
            for path in _as_command_tuple(virtual_path_markers)
        ),
    )


def podman_host_env() -> dict[str, str]:
    """Build the default environment for the host-side `podman` launcher.

    The middleware `env` goes to the launcher process (`podman`), NOT into the
    container — set in-container variables via startup commands or the image.
    Useful when the parent process runs with a sparse environment (e.g. a
    systemd service): `podman` needs a usable `PATH`, and rootless podman
    additionally needs `XDG_RUNTIME_DIR` (and prefers
    `DBUS_SESSION_BUS_ADDRESS`) to find its runtime state.

    Returns:
        Environment mapping for the launcher process.
    """
    env = {
        "PATH": os.environ.get(
            "PATH", "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
        ),
        "HOME": str(Path.home()),
        "LANG": "C.UTF-8",
        "TERM": "dumb",
    }
    for var in ("XDG_RUNTIME_DIR", "DBUS_SESSION_BUS_ADDRESS"):
        if os.environ.get(var):  # set-but-empty would break podman
            env[var] = os.environ[var]
    return env


class PodmanShellToolMiddleware(ResilientShellToolMiddleware):
    """Persistent shell that runs inside a (rootless) podman container.

    The container itself is managed externally (e.g. `podman create` +
    `podman start`); the middleware only execs into it with
    `podman exec -i <container> bash` and starts it when stopped
    (`ensure_running=("podman", "start", <container>)` — see
    `ResilientShellToolMiddleware`). stdin stays a raw pipe via
    `SESSION_STDIN_ISOLATION`, so the session survives commands that touch
    stdin.
    """

    def __init__(
        self,
        *,
        container: str,
        workspace_root: str | Path | None = None,
        virtual_path_markers: Sequence[str] | str = (),
        execution_policy: BaseExecutionPolicy | None = None,
        env: dict[str, Any] | None = None,
        extra_startup_commands: Sequence[str] | str = (),
        tool_description: str | None = None,
        tool_name: str = SHELL_TOOL_NAME,
    ) -> None:
        """Initialize the middleware.

        Args:
            container: Name of the podman container to exec into.
            workspace_root: Working directory *inside* the container. If
                supplied, the session runs `cd <workspace_root>` at startup;
                `podman exec` ignores the host-side spawn directory, which
                stays a throwaway temp dir.
            virtual_path_markers: Absolute paths that exist only for other
                tools, never in this shell — stubbed per
                `virtual_path_marker_commands` so LLM agents see the hint.
            execution_policy: Execution policy controlling timeouts and output
                limits. Defaults to `HostExecutionPolicy` (it constrains the
                launcher, not the container).
            env: Environment for the host-side `podman` launcher process, NOT
                the container. Defaults to `podman_host_env()`.
            extra_startup_commands: Additional startup commands run after the
                `cd` and the virtual-path markers (e.g. in-container `export`s).
            tool_description: Description for the registered shell tool.
                Defaults to `PODMAN_SHELL_TOOL_DESCRIPTION`; amend that
                constant with deployment specifics instead of writing one from
                scratch.
            tool_name: Name for the registered shell tool.
        """
        startup_commands = (
            *((f"cd {workspace_root}",) if workspace_root else ()),
            *virtual_path_marker_commands(virtual_path_markers),
            *_as_command_tuple(extra_startup_commands),
        )
        super().__init__(
            ensure_running=("podman", "start", container),
            workspace_root=None,
            startup_commands=startup_commands,
            execution_policy=execution_policy or HostExecutionPolicy(),
            shell_command=(
                "podman",
                "exec",
                "-i",
                container,
                "bash",
                "-c",
                SESSION_STDIN_ISOLATION,
            ),
            env=env if env is not None else podman_host_env(),
            tool_description=tool_description or PODMAN_SHELL_TOOL_DESCRIPTION,
            tool_name=tool_name,
        )


__all__ = [
    "PODMAN_SHELL_TOOL_DESCRIPTION",
    "SESSION_STDIN_ISOLATION",
    "VIRTUAL_PATH_MARKER",
    "PodmanShellToolMiddleware",
    "podman_host_env",
    "virtual_path_marker_commands",
]
