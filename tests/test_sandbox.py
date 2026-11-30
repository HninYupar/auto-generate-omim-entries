"""The sandbox declaration and the network jail's bookkeeping."""

from __future__ import annotations

import subprocess

import pytest

from sheldon.core import isolation
from sheldon.core.isolation import Sandbox, redact_env
from sheldon.core.netjail import local_ports, remote_services

needs_bwrap = pytest.mark.skipif(not isolation.available(), reason="bubblewrap is not installed")


def test_a_read_only_path_stays_read_only_under_a_writable_parent(tmp_path):
    source, report = tmp_path / "source", tmp_path / "run" / "report"
    sb = Sandbox.of(read_only=[source], writable=[report])
    assert sb.holds_read_only(source) and sb.holds_read_only(source / "src" / "file.py")
    assert not sb.holds_read_only(report) and not sb.holds_read_only(tmp_path / "elsewhere")
    nested = Sandbox.of(read_only=[tmp_path / "w" / "ro"], writable=[tmp_path / "w"])
    assert nested.holds_read_only(tmp_path / "w" / "ro" / "x") and not nested.holds_read_only(
        tmp_path / "w" / "y"
    )


def test_two_declarations_merge_to_the_stricter_network():
    a = Sandbox.of(read_only=["/a"], env={"X": "1"})
    b = Sandbox.of(writable=["/b"], env={"X": "2"}, network=False)
    merged = a.merged(b)
    assert merged.network is False and dict(merged.env) == {"X": "2"}
    assert "/a" in merged.read_only and "/b" in merged.writable


def test_secrets_are_masked_in_what_a_trace_shows():
    shown = redact_env(
        {
            "GRAFANA_URL": "http://127.0.0.1:3000",
            "GRAFANA_PASSWORD": "admin",
            "OPENAI_API_KEY": "sk-secret",
            "MY_TOKEN": "t",
            "PLAIN": "v",
        }
    )
    assert shown["GRAFANA_URL"] == "http://127.0.0.1:3000" and shown["PLAIN"] == "v"
    assert shown["GRAFANA_PASSWORD"] == shown["OPENAI_API_KEY"] == shown["MY_TOKEN"] == "***"


def test_the_jail_carries_local_services_and_names_remote_ones():
    env = {
        "GRAFANA_URL": "http://127.0.0.1:31000",
        "JAEGER_URL": "http://localhost:31004/jaeger/ui",
        "ELSEWHERE_URL": "https://example.com/api",
        "NOT_A_URL": "plain text",
        "FAKETIME": "@2026-04-19",
    }
    assert local_ports(env) == [31000, 31004]
    assert remote_services(env) == ["ELSEWHERE_URL"]
    assert local_ports(None) == [] and remote_services({}) == []


@needs_bwrap
def test_a_sandboxed_command_sees_what_was_declared_and_nothing_else(tmp_path):
    source, report, secret = tmp_path / "source", tmp_path / "report", tmp_path / "secret"
    for d in (source, report, secret):
        d.mkdir()
    (source / "code.txt").write_text("source")
    (secret / "answers.txt").write_text("gold")
    sb = Sandbox.of(read_only=[source], writable=[report], env={"SHOWN": "yes"})
    script = (
        f"cat {source}/code.txt; echo; touch {source}/x 2>/dev/null && echo WROTE-SOURCE; "
        f"echo ok > {report}/report.md && echo WROTE-REPORT; ls {secret} 2>/dev/null && echo SAW-SECRET; "
        "echo SHOWN=$SHOWN TZ=$TZ HOME_VAR=${OPENAI_API_KEY:-unset}; "
        "tr '\\0' '\\n' < /proc/1/environ | wc -l"
    )
    out = subprocess.run(
        sb.wrap(["bash", "-c", script], chdir=report),
        capture_output=True,
        text=True,
        env={"PATH": "/usr/bin:/bin", "OPENAI_API_KEY": "sk-should-not-enter"},
        check=False,
    )
    lines = out.stdout.splitlines()
    assert lines[0] == "source" and "WROTE-REPORT" in lines
    assert "WROTE-SOURCE" not in lines and "SAW-SECRET" not in lines
    assert "SHOWN=yes TZ=UTC HOME_VAR=unset" in lines
    assert lines[-1].strip() == "0"  # the sandbox's first process carries no environment
    assert (report / "report.md").read_text().strip() == "ok" and not (source / "x").exists()
