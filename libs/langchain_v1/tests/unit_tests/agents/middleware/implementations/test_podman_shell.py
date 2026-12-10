from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING

from langchain.agents.middleware.podman_shell import (
    PODMAN_SHELL_TOOL_DESCRIPTION,
    SESSION_STDIN_ISOLATION,
    VIRTUAL_PATH_MARKER,
    PodmanShellToolMiddleware,
    podman_host_env,
    virtual_path_marker_commands,
)
from langchain.agents.middleware.shell_tool import (
    HostExecutionPolicy,
    ResilientShellToolMiddleware,
)

if TYPE_CHECKING:
    import pytest


def test_virtual_path_marker_commands_stub_each_path() -> None:
    """Each marker path becomes an idempotent symlink to the marker directory."""
    commands = virtual_path_marker_commands(("/collective_memory", "/skills/"))
    assert commands == (
        "mkdir -p /virtual_path__use_file_tools || :",
        "touch /virtual_path__use_file_tools/virtual_path__use_file_tools || :",
        "ln -sfn /virtual_path__use_file_tools /collective_memory || :",
        "ln -sfn /virtual_path__use_file_tools /skills || :",
    )


def test_virtual_path_marker_commands_accept_single_string() -> None:
    """A single path may be passed as a plain string."""
    commands = virtual_path_marker_commands("/skills")
    assert commands[-1] == "ln -sfn /virtual_path__use_file_tools /skills || :"


def test_podman_host_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Runtime-state vars are passed through when set (and dropped when empty)."""
    monkeypatch.setenv("XDG_RUNTIME_DIR", "/run/user/1000")
    monkeypatch.setenv("DBUS_SESSION_BUS_ADDRESS", "")

    env = podman_host_env()

    assert env["XDG_RUNTIME_DIR"] == "/run/user/1000"
    assert "DBUS_SESSION_BUS_ADDRESS" not in env  # set-but-empty would break podman
    assert env["LANG"] == "C.UTF-8"
    assert env["TERM"] == "dumb"
    assert env["HOME"] == str(Path.home())
    assert env["PATH"] == os.environ.get(
        "PATH", "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
    )


def test_podman_middleware_wires_the_launcher() -> None:
    """The middleware execs into the container and heals it when stopped."""
    middleware = PodmanShellToolMiddleware(container="agent-x")

    assert isinstance(middleware, ResilientShellToolMiddleware)
    assert middleware._shell_command == (
        "podman",
        "exec",
        "-i",
        "agent-x",
        "bash",
        "-c",
        SESSION_STDIN_ISOLATION,
    )
    assert middleware._ensure_running_cmd == ("podman", "start", "agent-x")
    # No workspace_root: no `cd`, only the marker directory stub.
    assert middleware._startup_commands == virtual_path_marker_commands(())
    assert middleware._environment == podman_host_env()
    assert middleware._shell_tool.description == PODMAN_SHELL_TOOL_DESCRIPTION


def test_podman_middleware_composes_startup_commands() -> None:
    """Order: `cd <workspace_root>` first, then markers, then extras."""
    middleware = PodmanShellToolMiddleware(
        container="agent-x",
        workspace_root="/workspace",
        virtual_path_markers=("/collective_memory",),
        extra_startup_commands=("export PATH=/x:$PATH", "rm -rf /junk || :"),
    )

    assert middleware._startup_commands == (
        "cd /workspace",
        f"mkdir -p {VIRTUAL_PATH_MARKER} || :",
        f"touch {VIRTUAL_PATH_MARKER}/{Path(VIRTUAL_PATH_MARKER).name} || :",
        f"ln -sfn {VIRTUAL_PATH_MARKER} /collective_memory || :",
        "export PATH=/x:$PATH",
        "rm -rf /junk || :",
    )


def test_podman_middleware_accepts_single_string_arguments() -> None:
    """`virtual_path_markers` and `extra_startup_commands` accept plain strings."""
    middleware = PodmanShellToolMiddleware(
        container="agent-x",
        virtual_path_markers="/skills",
        extra_startup_commands="export FOO=bar",
    )

    assert middleware._startup_commands == (
        *virtual_path_marker_commands("/skills"),
        "export FOO=bar",
    )


def test_podman_middleware_overrides_description_and_env() -> None:
    """`tool_description` amends the generic one; `env` replaces the default."""
    description = f"{PODMAN_SHELL_TOOL_DESCRIPTION} Working directory /workspace."
    middleware = PodmanShellToolMiddleware(
        container="agent-x",
        env={"CUSTOM": "1"},
        tool_description=description,
        tool_name="container_shell",
    )

    assert middleware._shell_tool.description == description
    assert middleware._shell_tool.name == "container_shell"
    assert middleware._environment == {"CUSTOM": "1"}


def test_podman_middleware_default_execution_policy() -> None:
    """Without a policy the launcher runs under the stock `HostExecutionPolicy`."""
    middleware = PodmanShellToolMiddleware(container="agent-x")
    assert isinstance(middleware._execution_policy, HostExecutionPolicy)
