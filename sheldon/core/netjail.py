"""No network for an isolated agent, with the few local ports it needs kept.

A sandbox may declare `network=False` (`isolation.Sandbox`). The agent's
command then runs under bubblewrap with `--unshare-net`: a network namespace
with only loopback, where DNS and every outside connection fail at once, and
where none of this machine's other local services exist. What the command
still has to reach is carried across, one port at a time:

    host                                   sandbox (own network namespace)
    task service 127.0.0.1:S  <- unix  <-  relay 127.0.0.1:S  <- the agent's commands
    probe bridge 127.0.0.1:B  <- unix  <-  relay 127.0.0.1:B  <- sheldon_probes.py
    model proxy  127.0.0.1:M  <- unix  <-  relay 127.0.0.1:M  <- codex (base_url)

Unix sockets live in the filesystem, so they cross network namespaces; the
socket directory is bind-mounted into the sandbox. Inside, the relay listens
on the *same* port numbers as the host side, so a URL the agent was already
given -- a service in its environment, the probe bridge's address baked into
the shim -- needs no rewriting.

The task's services are the localhost URLs the benchmark puts in the sandbox
environment (ORCA-Bench's `GRAFANA_URL` and the backend URLs): `local_ports`
reads their ports off the declared env. A declared URL on another host cannot
be carried and is reported by `remote_services`, so a run stops before it
starts rather than leave an agent with a service it cannot reach.

The model proxy exists only for an engine whose agent calls the model from
inside the sandbox (codex). It is a plain HTTP reverse proxy to the configured
endpoint (`OPENAI_BASE_URL`), streaming responses through unchanged; a raw TCP
relay would not do, because the endpoint is HTTPS on a public host and could
not present its certificate for `127.0.0.1`.

The proxy also keeps the API key on the host. The agent inside is given a
token made for this one call in place of the key; the proxy accepts requests
that carry the token and puts the real key on them as they leave. The key is
then in no process the agent's commands could inspect, and the token opens
nothing but this call's proxy, which goes away when the call ends.

An agent that brings its own model client reports its own spend, if it
reports any. `Spend` counts it here instead, where the calls leave: the proxy
reads the usage off each response and refuses a call once the dollars it was
given are gone.

A web search that runs at the model provider is not a connection from this
machine and no namespace stops it: that is `params.web_tools`.
"""

from __future__ import annotations

import asyncio
import json
import secrets
import shutil
import sys
import tempfile
import threading
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from sheldon.core.types import Usage

#: Request headers never forwarded: hop-by-hop, or recomputed here.
_DROP_REQUEST = {"host", "content-length", "connection", "accept-encoding", "proxy-connection", "keep-alive"}
#: Response headers never forwarded: the body is re-framed as chunked.
_DROP_RESPONSE = {"transfer-encoding", "content-length", "connection", "keep-alive"}

#: The in-sandbox side: listen on 127.0.0.1:<port> per socket, relay to the
#: socket, run the command, exit with its code. Standard library only -- it
#: runs under the sandbox's /usr/bin/python3, not the harness's venv.
RELAY = r'''
import asyncio, os, sys

async def pump(r, w):
    try:
        while data := await r.read(65536):
            w.write(data)
            await w.drain()
    except (ConnectionError, asyncio.CancelledError):
        pass
    finally:
        try:
            w.close()
        except Exception:
            pass

def handler(sock):
    async def h(r, w):
        try:
            r2, w2 = await asyncio.open_unix_connection(sock)
        except OSError as e:
            print(f"netjail relay: {sock}: {e}", file=sys.stderr, flush=True)
            w.close()
            return
        await asyncio.gather(pump(r, w2), pump(r2, w))
    return h

async def main():
    sep = sys.argv.index("--")
    specs, argv = sys.argv[1:sep], sys.argv[sep + 1:]
    servers = []
    for spec in specs:
        port, sock = spec.split("=", 1)
        servers.append(await asyncio.start_server(handler(sock), "127.0.0.1", int(port)))
    proc = await asyncio.create_subprocess_exec(*argv)
    code = await proc.wait()
    for s in servers:
        s.close()
    return code

sys.exit(asyncio.run(main()))
'''


class Spend:
    """What the model calls passing through one proxy have used.

    `price(model, usage)` turns one response's tokens into dollars. `cap_usd`
    is what the calls may spend in all; once it is reached the proxy answers
    in the endpoint's place, with 402 rather than 429 so that a client does
    not retry it. Calls already in flight finish, so the overshoot is bounded
    by how many the agent makes at once.

    Only whole JSON responses are counted. A streamed response passes through
    uncounted: an agent that streams must account for itself.
    """

    def __init__(
        self, price: Callable[[str, Usage], float], cap_usd: float | None = None
    ) -> None:
        self.price = price
        self.cap_usd = cap_usd
        self.usage = Usage()
        self.refusals = 0
        self._lock = threading.Lock()

    def refusal(self) -> str | None:
        """Why the next call is not forwarded, or None."""
        with self._lock:
            if self.cap_usd is None or self.usage.cost_usd < self.cap_usd:
                return None
            self.refusals += 1
            return (
                f"budget spent: ${self.usage.cost_usd:.4f} of ${self.cap_usd:.4f} "
                "for this call's model requests"
            )

    def add(self, body: bytes) -> None:
        """Count one response body, if it is a completion that reports usage."""
        try:
            reply = json.loads(body)
        except (ValueError, UnicodeDecodeError):
            return
        used = reply.get("usage") if isinstance(reply, dict) else None
        if not isinstance(used, dict):
            return
        # Chat completions say prompt/completion, the responses API input/output;
        # both count cached tokens inside the input and break them out beside it.
        prompt = int(used.get("prompt_tokens") or used.get("input_tokens") or 0)
        details = used.get("prompt_tokens_details") or used.get("input_tokens_details") or {}
        cached = int(details.get("cached_tokens") or 0) if isinstance(details, dict) else 0
        one = Usage(
            calls=1,
            input_tokens=max(0, prompt - cached),
            output_tokens=int(used.get("completion_tokens") or used.get("output_tokens") or 0),
            cache_read_tokens=cached,
        )
        one.cost_usd = float(self.price(str(reply.get("model") or ""), one))
        with self._lock:
            self.usage += one


def _proxy_handler(
    upstream: str, key: str | None = None, token: str | None = None, spend: Spend | None = None
) -> type[BaseHTTPRequestHandler]:
    """A reverse proxy to `upstream`. With `key`, only requests bearing
    `token` are forwarded, and they leave bearing `key` instead. With `spend`,
    responses are counted and a spent budget is answered here."""
    origin = urllib.parse.urlsplit(upstream)
    base = f"{origin.scheme}://{origin.netloc}"

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: object) -> None:  # the engine's trace is the log
            pass

        def handle(self) -> None:
            # A client that drops an idle connection is not an error to report.
            try:
                super().handle()
            except (ConnectionResetError, BrokenPipeError):
                pass

        def _forward(self) -> None:
            n = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(n) if n else None
            headers = {k: v for k, v in self.headers.items() if k.lower() not in _DROP_REQUEST}
            if key is not None:
                if self.headers.get("Authorization") != f"Bearer {token}":
                    msg = b"netjail proxy: this request does not carry the call's token"
                    self.send_response(401)
                    self.send_header("Content-Type", "text/plain")
                    self.send_header("Content-Length", str(len(msg)))
                    self.end_headers()
                    self.wfile.write(msg)
                    return
                headers = {k: v for k, v in headers.items() if k.lower() != "authorization"}
                headers["Authorization"] = f"Bearer {key}"
            why = spend.refusal() if spend is not None and self.command == "POST" else None
            if why:
                msg = json.dumps({"error": {"message": why, "type": "budget_spent"}}).encode()
                self.send_response(402)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(msg)))
                self.end_headers()
                self.wfile.write(msg)
                return
            req = urllib.request.Request(base + self.path, data=body, headers=headers, method=self.command)
            try:
                resp = urllib.request.urlopen(req, timeout=900)  # noqa: S310 - the configured endpoint only
            except urllib.error.HTTPError as e:
                resp = e
            except OSError as e:
                msg = f"netjail proxy: upstream unreachable: {e}".encode()
                self.send_response(502)
                self.send_header("Content-Type", "text/plain")
                self.send_header("Content-Length", str(len(msg)))
                self.end_headers()
                self.wfile.write(msg)
                return
            self.send_response(resp.status if hasattr(resp, "status") else resp.code)
            for k, v in resp.headers.items():
                if k.lower() not in _DROP_RESPONSE:
                    self.send_header(k, v)
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            counted = spend is not None and "json" in (resp.headers.get("Content-Type") or "")
            seen: list[bytes] = []
            try:
                while chunk := resp.read1(65536) if hasattr(resp, "read1") else resp.read(65536):
                    if counted:
                        seen.append(chunk)
                    self.wfile.write(b"%x\r\n%s\r\n" % (len(chunk), chunk))
                    self.wfile.flush()
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass
            finally:
                resp.close()
                if counted and seen:
                    spend.add(b"".join(seen))

        do_GET = do_POST = do_PUT = do_DELETE = do_PATCH = _forward  # noqa: N815

    return Handler


_LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}


def local_ports(env: dict[str, str] | None) -> list[int]:
    """Ports of the localhost URLs among `env`'s values: the services a
    benchmark declares for its agent. Anything not on this host is not a
    service to carry -- it is the internet, and stays out."""
    ports: list[int] = []
    for value in (env or {}).values():
        try:
            u = urllib.parse.urlsplit(str(value))
        except ValueError:
            continue
        if u.scheme in ("http", "https") and u.hostname in _LOCAL_HOSTS:
            port = u.port or (443 if u.scheme == "https" else 80)
            if port not in ports:
                ports.append(port)
    return ports



def remote_services(env: dict[str, str] | None) -> list[str]:
    """The names in `env` whose value is a URL on another host: services the
    jail cannot carry, since it carries this machine's ports only."""
    names: list[str] = []
    for name, value in (env or {}).items():
        try:
            u = urllib.parse.urlsplit(str(value))
        except ValueError:
            continue
        if u.scheme in ("http", "https") and u.hostname and u.hostname not in _LOCAL_HOSTS:
            names.append(name)
    return sorted(names)

class NetJail:
    """The host side for one agent call: the model proxy and the unix sockets.

    `ports` are host TCP ports to carry into the sandbox under the same
    numbers (the task's services, the probe bridge). `upstream` is the model
    endpoint; when set, a proxy to it is started and `model_base_url` is what
    the agent should be told to use instead. `key` is the endpoint's API key:
    when set it stays here, and `token` is what the agent is given as its key.
    `spend` counts what the agent's model calls use, and caps it.
    """

    def __init__(
        self,
        ports: list[int],
        upstream: str | None,
        key: str | None = None,
        spend: Spend | None = None,
    ) -> None:
        self.ports = list(ports)
        self.upstream = upstream
        self.key = key if upstream else None
        self.spend = spend if upstream else None
        self.token: str | None = secrets.token_urlsafe(24) if self.key else None
        self.dir: Path | None = None
        self.model_port: int | None = None
        self._httpd: ThreadingHTTPServer | None = None
        self._servers: list[asyncio.AbstractServer] = []

    @property
    def model_base_url(self) -> str | None:
        if self.model_port is None or not self.upstream:
            return None
        path = urllib.parse.urlsplit(self.upstream).path.rstrip("/")
        return f"http://127.0.0.1:{self.model_port}{path}"

    async def start(self) -> None:
        # Short and outside the repo: AF_UNIX paths are capped at 108 bytes.
        self.dir = Path(tempfile.mkdtemp(prefix="snj-", dir="/tmp"))
        (self.dir / "relay.py").write_text(RELAY, encoding="utf-8")
        carried = list(self.ports)
        if self.upstream:
            self._httpd = ThreadingHTTPServer(
                ("127.0.0.1", 0),
                _proxy_handler(self.upstream, self.key, self.token, self.spend),
            )
            self._httpd.daemon_threads = True
            self.model_port = self._httpd.server_address[1]
            threading.Thread(target=self._httpd.serve_forever, daemon=True).start()
            carried.append(self.model_port)
        for port in carried:
            self._servers.append(await asyncio.start_unix_server(
                _relay_to(port), path=str(self.dir / f"{port}.sock")))

    def command(self, argv: list[str]) -> list[str]:
        """`argv` preceded by the in-sandbox relay for every carried port."""
        assert self.dir is not None, "start() first"
        carried = [*self.ports, *([self.model_port] if self.model_port else [])]
        specs = [f"{p}={self.dir / f'{p}.sock'}" for p in carried]
        return [_sandbox_python(), str(self.dir / "relay.py"), *specs, "--", *argv]

    def stop(self) -> None:
        for s in self._servers:
            s.close()
        self._servers.clear()
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None
        if self.dir is not None:
            shutil.rmtree(self.dir, ignore_errors=True)
            self.dir = None


def _relay_to(port: int):
    async def pump(r: asyncio.StreamReader, w: asyncio.StreamWriter) -> None:
        try:
            while data := await r.read(65536):
                w.write(data)
                await w.drain()
        except (ConnectionError, asyncio.CancelledError):
            pass
        finally:
            w.close()

    async def handle(r: asyncio.StreamReader, w: asyncio.StreamWriter) -> None:
        try:
            r2, w2 = await asyncio.open_connection("127.0.0.1", port)
        except OSError:
            w.close()
            return
        await asyncio.gather(pump(r, w2), pump(r2, w))

    return handle


def _sandbox_python() -> str:
    """An interpreter that exists inside the sandbox: under /usr, which is
    mounted read-only there, not the harness's venv."""
    for p in ("/usr/bin/python3", "/usr/local/bin/python3"):
        if Path(p).exists():
            return p
    return sys.executable
