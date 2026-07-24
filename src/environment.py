"""
Simple local environment – executes bash commands independently
(exactly like mini-SWE-agent's LocalEnvironment philosophy).
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from typing import Optional


@dataclass
class ExecutionResult:
    stdout: str
    stderr: str
    returncode: int
    command: str

    @property
    def output(self) -> str:
        parts = []
        if self.stdout.strip():
            parts.append(self.stdout.rstrip())
        if self.stderr.strip():
            parts.append(f"[stderr]\n{self.stderr.rstrip()}")
        if self.returncode != 0:
            parts.append(f"[exit code: {self.returncode}]")
        return "\n".join(parts) if parts else "(no output)"


class LocalEnvironment:
    """
    Stateless command executor.
    Each command runs in its own subprocess – no persistent shell session.
    This matches the design choice of mini-SWE-agent.
    """

    def __init__(self, cwd: Optional[str] = None, timeout: int = 30):
        self.cwd = cwd
        self.timeout = timeout

    def execute(self, command: str) -> ExecutionResult:
        """Run a shell command and capture output."""
        try:
            result = subprocess.run(
                command,
                shell=True,
                capture_output=True,
                text=True,
                cwd=self.cwd,
                timeout=self.timeout,
            )
            return ExecutionResult(
                stdout=result.stdout,
                stderr=result.stderr,
                returncode=result.returncode,
                command=command,
            )
        except subprocess.TimeoutExpired:
            return ExecutionResult(
                stdout="",
                stderr=f"Command timed out after {self.timeout}s",
                returncode=-1,
                command=command,
            )
        except Exception as e:
            return ExecutionResult(
                stdout="",
                stderr=str(e),
                returncode=-1,
                command=command,
            )


class DockerEnvironment:
    """
    Run every command inside a Docker container.

    Design goals (same philosophy as mini-SWE-agent):
    - Each command is independent (no persistent shell)
    - The host repository is mounted read-write at /workspace
    - Easy to swap the base image

    Requirements: Docker must be installed and the current user able to run it.
    """

    def __init__(
        self,
        image: str = "python:3.12-slim",
        cwd: Optional[str] = None,          # host path that will be mounted
        workdir_in_container: str = "/workspace",
        timeout: int = 60,
        extra_docker_args: Optional[list[str]] = None,
    ):
        self.image = image
        self.host_cwd = cwd or "."
        self.workdir = workdir_in_container
        self.timeout = timeout
        self.extra_docker_args = extra_docker_args or []

        # Quick check that docker is available
        try:
            subprocess.run(
                ["docker", "info"],
                capture_output=True,
                timeout=10,
                check=True,
            )
        except Exception as e:
            raise RuntimeError(
                f"Docker is not available or not runnable: {e}\n"
                "Install Docker or use LocalEnvironment instead."
            ) from e

    def execute(self, command: str) -> ExecutionResult:
        """
        Run `command` inside a fresh container.
        The host directory is mounted at /workspace.
        """
        docker_cmd = [
            "docker", "run", "--rm",
            "-v", f"{self.host_cwd}:{self.workdir}",
            "-w", self.workdir,
            *self.extra_docker_args,
            self.image,
            "bash", "-c", command,
        ]

        try:
            result = subprocess.run(
                docker_cmd,
                capture_output=True,
                text=True,
                timeout=self.timeout,
            )
            return ExecutionResult(
                stdout=result.stdout,
                stderr=result.stderr,
                returncode=result.returncode,
                command=command,
            )
        except subprocess.TimeoutExpired:
            return ExecutionResult(
                stdout="",
                stderr=f"Docker command timed out after {self.timeout}s",
                returncode=-1,
                command=command,
            )
        except Exception as e:
            return ExecutionResult(
                stdout="",
                stderr=str(e),
                returncode=-1,
                command=command,
            )
