"""Filesystem isolation for anything that runs an agent's commands.

An agent with a shell can read whatever the user running the harness can
read, and it goes looking: for the answer file of its own task, the task
manifest, the grading material, earlier runs' outputs -- none of which
`Task.blind()` can stop, because the leak is the filesystem, not the task
object. Copying the source elsewhere does not help while any path the agent is
shown names the repo or `/tmp` holds other sessions' copies.

A `Sandbox` is the answer to that: the command runs under bubblewrap in a
fresh mount namespace that holds the system directories read-only, a private
`/tmp`, and only the paths the benchmark declares -- read-only for what the
agent may inspect, writable for what it must produce. The environment is
cleared and rebuilt from what is declared, so no repo path rides in through
`PWD` or `VIRTUAL_ENV`. Bubblewrap itself is started with an empty
environment too: it stays on as process 1 of the sandbox, where anything it
was started with can be read back from `/proc/1/environ` -- the harness's API
key included.

The network is a separate declaration. A sandbox with `network=False` runs in
a network namespace of its own that holds loopback and nothing else: no DNS,
no outside host, and none of this machine's other local ports. The services
the task does need -- its telemetry, the model endpoint, the probe bridge --
are carried in one port at a time by `sheldon.core.netjail`. With
`network=True` the command shares the machine's network.

The benchmark declares the sandbox, on the probe that runs commands, so every
method is held to the same visibility; an engine that brings its own shell
(`codex`) reads the declaration off `ctx.tools` and wraps itself in it. Asking
for isolation where bubblewrap is missing is an error, never a silent fallback
to the host filesystem.
"""

from __future__ import annotations

import os
import re
import shutil
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

#: The system, visible read-only to every sandbox. Nothing under a user's home.
SYSTEM_READ_ONLY = ("/usr", "/etc")
#: Mounted when present. On systemd hosts `/etc/resolv.conf` points into this
#: directory, and without it every hostname fails to resolve.
SYSTEM_READ_ONLY_TRY = ("/run/systemd/resolve",)
#: Merged-usr hosts make these symlinks into /usr; older hosts keep them as dirs.
SYSTEM_TOP_DIRS = ("/bin", "/sbin", "/lib", "/lib32", "/lib64", "/libx32")
SAFE_PATH = "/usr/local/bin:/usr/bin:/bin"


def available() -> bool:
    """Whether bubblewrap is installed. User namespaces must also be allowed,
    which a failed wrap reports on its own."""
    return shutil.which("bwrap") is not None


def _norm(paths: Iterable[str | Path | None]) -> tuple[str, ...]:
    out: list[str] = []
    for p in paths:
        if not p:
            continue
        s = str(Path(p).expanduser().resolve())
        if s not in out:
            out.append(s)
    return tuple(out)


def _aliases(paths: Iterable[str | Path | None]) -> list[tuple[str, str]]:
    """(resolved, as spelled) for each path whose spelling goes through a
    symlink: bound again at the spelling so both name the same directory."""
    out: list[tuple[str, str]] = []
    for p in paths:
        if not p:
            continue
        spelled = str(Path(p).expanduser().absolute())
        resolved = str(Path(p).expanduser().resolve())
        if spelled != resolved and (resolved, spelled) not in out:
            out.append((resolved, spelled))
    return out


#: Environment keys whose values never go into a trace.
_SECRET_KEY = re.compile(r"(PASSWORD|SECRET|TOKEN|API_KEY|PRIVATE|CREDENTIAL)", re.I)


def redact_env(env: Mapping[str, str] | Iterable[tuple[str, str]]) -> dict[str, str]:
    """The environment as a trace may show it: every key, values kept except
    where the key says it is a secret. A reader of the trace needs to know
    what the agent could reach (which Grafana, which Prometheus) and never
    needs the password to it."""
    items = env.items() if isinstance(env, Mapping) else env
    return {str(k): ("***" if _SECRET_KEY.search(str(k)) else str(v)) for k, v in sorted(items)}


@dataclass(frozen=True)
class Sandbox:
    """What an agent's commands may see: paths read-only, paths writable, and
    the environment variables it is given. Everything else does not exist."""

    read_only: tuple[str, ...] = ()
    writable: tuple[str, ...] = ()
    env: tuple[tuple[str, str], ...] = ()
    #: False: a network namespace with loopback only (`--unshare-net`). The
    #: caller carries in what the command still has to reach; see
    #: `sheldon.core.netjail`.
    network: bool = True
    #: Scheduling niceness for everything the agent runs, 0 for none. An
    #: agent's own runs of a program share the host with the evaluator, whose
    #: time limit is wall clock: on a loaded host, programs that finish in
    #: time alone are killed at the limit. A niced agent yields the core to
    #: the evaluation.
    nice: int = 0

    @classmethod
    def of(
        cls,
        read_only: Iterable[str | Path | None] = (),
        writable: Iterable[str | Path | None] = (),
        env: Mapping[str, str] | None = None,
        network: bool = True,
        nice: int = 0,
    ) -> Sandbox:
        return cls(_norm(read_only), _norm(writable), tuple(sorted((env or {}).items())),
                   bool(network), int(nice))

    def merged(self, other: Sandbox) -> Sandbox:
        """Two declarations, as one: the union of paths; `other` wins on env;
        the network only if both allow it."""
        return Sandbox(
            _norm([*self.read_only, *other.read_only]),
            _norm([*self.writable, *other.writable]),
            tuple(sorted({**dict(self.env), **dict(other.env)}.items())),
            self.network and other.network,
            max(self.nice, other.nice),
        )

    def holds_read_only(self, path: str | Path) -> bool:
        """Whether the declaration leaves `path` read-only: the nearest
        declared path at or above it is a read-only one."""
        p = _norm([path])[0]

        def nearest(roots: tuple[str, ...]) -> int:
            return max((len(r) for r in roots if p == r or p.startswith(r.rstrip("/") + "/")),
                       default=-1)

        return nearest(self.read_only) > nearest(self.writable)

    def wrap(
        self,
        argv: list[str],
        *,
        chdir: str | Path,
        env: Mapping[str, str] | None = None,
        extra_read_only: Iterable[str | Path | None] = (),
        extra_writable: Iterable[str | Path | None] = (),
    ) -> list[str]:
        """`argv` as a bubblewrap command line honouring this sandbox.

        `extra_*` are the caller's own paths -- an engine's working directory,
        a probe's retrieval index -- mounted beside the declared ones. Extra
        read-only paths are mounted only if they exist; declared ones must
        exist, and a missing one fails the command rather than hiding it.
        Writable paths are created first. Mount order matters: the private
        `/tmp` goes down before anything that lives under `/tmp` is bound.

        The declaration outranks the caller. A path the benchmark declared
        read-only stays read-only when a caller asks for it writable -- a
        shell opened in the task's source tree, which every task and every
        run shares, reads it and cannot leave anything in it.
        """
        bwrap = shutil.which("bwrap")
        if bwrap is None:
            raise RuntimeError(
                "isolation was requested but bubblewrap (`bwrap`) is not installed; "
                "refusing to run an agent against the host filesystem"
            )
        # `env -i`: bwrap is process 1 inside, and `--clearenv` clears what the
        # command gets, not what bwrap was started with.
        out = [shutil.which("env") or "/usr/bin/env", "-i",
               bwrap, "--unshare-pid", "--unshare-ipc", "--die-with-parent", "--new-session"]
        if not self.network:
            out.append("--unshare-net")
        for top in SYSTEM_TOP_DIRS:
            p = Path(top)
            if p.is_symlink():
                out += ["--symlink", os.readlink(p), top]
            elif p.is_dir():
                out += ["--ro-bind", top, top]
        for d in SYSTEM_READ_ONLY:
            out += ["--ro-bind", d, d]
        for d in SYSTEM_READ_ONLY_TRY:
            out += ["--ro-bind-try", d, d]
        out += ["--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp"]
        for p in self.read_only:
            out += ["--ro-bind", p, p]
        for p in _norm(extra_read_only):
            out += ["--ro-bind-try", p, p]
        granted = [p for p in _norm(extra_writable) if not self.holds_read_only(p)]
        for p in _norm([*self.writable, *granted]):
            Path(p).mkdir(parents=True, exist_ok=True)
            out += ["--bind", p, p]
        # Paths are bound where they resolve to. A caller's own path spelled
        # through a symlink would not exist inside under that spelling -- the
        # working directory the shell is started in, the retrieval index it is
        # told about in its env -- so each one is bound a second time at the
        # spelling it was given.
        for p, spelled in _aliases(extra_read_only):
            out += ["--ro-bind-try", p, spelled]
        for p, spelled in _aliases([*extra_writable, chdir]):
            if Path(p).is_dir():
                out += ["--ro-bind" if self.holds_read_only(p) else "--bind", p, spelled]
        # TZ pinned: the agent is told the host's timezone otherwise, and a
        # local time beside a prompt that speaks in UTC invites it to re-anchor
        # the task's dates to the host's.
        out += ["--clearenv", "--setenv", "PATH", SAFE_PATH, "--setenv", "LANG", "C.UTF-8",
                "--setenv", "HOME", "/tmp", "--setenv", "TZ", "UTC"]
        for key, value in [*self.env, *(env or {}).items()]:
            out += ["--setenv", key, str(value)]
        out += ["--chdir", _norm([chdir])[0], "--", *argv]
        if self.nice:
            # Outside bwrap, so the sandbox needs no `nice` of its own and
            # every process the command starts inherits the priority.
            out = [shutil.which("nice") or "nice", "-n", str(self.nice), *out]
        return out
