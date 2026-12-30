"""Tests for the diploid-harness MCP server tools."""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime
from typing import Any

import pytest

from diploid_plugins.harness.harness_mcp import HarnessMcpServer


def _server(captured: list[dict[str, Any]]) -> HarnessMcpServer:
    server = HarnessMcpServer(chat_id="chat-1", harness_url="http://127.0.0.1:1")

    def fake_request(method: str, path: str, body: dict[str, Any] | None = None):
        captured.append({"method": method, "path": path, "body": body})
        return {"event_id": "wake-abc", "ok": True, "events": []}

    server._request = fake_request  # type: ignore[method-assign]
    return server


def _tool_text(resp: dict[str, Any]) -> Any:
    return json.loads(resp["result"]["content"][0]["text"])


def test_tools_listed() -> None:
    server = HarnessMcpServer(chat_id="chat-1", harness_url="http://127.0.0.1:1")
    names = {t["name"] for t in server._tools()}
    assert "harness_self_wake" in names
    assert "harness_self_wake_list" in names
    assert "harness_self_wake_cancel" in names


def test_self_wake_posts_timer_event() -> None:
    captured: list[dict[str, Any]] = []
    server = _server(captured)
    resp = server._call_tool(
        "harness_self_wake",
        {"reason": "check the build", "delay_seconds": 600},
        req_id=1,
    )
    out = _tool_text(resp)
    assert out["event_id"] == "wake-abc"
    assert out["fires_in_seconds"] > 590

    assert captured[0]["method"] == "POST"
    assert captured[0]["path"] == "/timer/self"
    body = captured[0]["body"]
    assert body["reason"] == "self_wake"
    assert body["chat_id"] == "chat-1"
    assert body["silent"] is True
    assert body["payload"]["notify"] is False
    assert body["payload"]["user_message"].startswith("[self-wake: check the build]")
    assert body["payload"]["agent_reason"] == "check the build"
    assert abs(body["scheduled_at"] - (time.time() + 600)) < 5


def test_self_wake_deliver_and_message() -> None:
    captured: list[dict[str, Any]] = []
    server = _server(captured)
    server._call_tool(
        "harness_self_wake",
        {
            "reason": "report render",
            "delay_seconds": 60,
            "message": "Tell Emil the render finished.",
            "deliver": True,
        },
        req_id=1,
    )
    body = captured[0]["body"]
    assert body["silent"] is False
    assert body["payload"]["notify"] is True
    assert "Tell Emil the render finished." in body["payload"]["user_message"]


def test_self_wake_at_epoch_and_iso() -> None:
    captured: list[dict[str, Any]] = []
    server = _server(captured)
    epoch = time.time() + 1200
    server._call_tool("harness_self_wake", {"reason": "r", "at": epoch}, req_id=1)
    assert abs(captured[0]["body"]["scheduled_at"] - epoch) < 1

    server._call_tool("harness_self_wake", {"reason": "r", "at": "2030-01-01T00:00:00Z"}, req_id=2)
    expected = datetime(2030, 1, 1, tzinfo=UTC).timestamp()
    assert abs(captured[1]["body"]["scheduled_at"] - expected) < 1


@pytest.mark.parametrize(
    "arguments",
    [
        {},
        {"reason": "r"},
        {"reason": "r", "delay_seconds": 10, "at": 123.0},
        {"reason": "r", "at": "not a time"},
    ],
)
def test_self_wake_rejects_bad_arguments(arguments: dict[str, Any]) -> None:
    server = _server([])
    resp = server._call_tool("harness_self_wake", arguments, req_id=1)
    assert "error" in resp


def test_self_wake_list_filters_reason() -> None:
    captured: list[dict[str, Any]] = []
    server = _server(captured)
    resp = server._call_tool("harness_self_wake_list", {}, req_id=1)
    assert _tool_text(resp) == []
    assert captured[0]["method"] == "GET"
    assert "chat_id=chat-1" in captured[0]["path"]
    assert "reason=self_wake" in captured[0]["path"]


def test_self_wake_cancel() -> None:
    captured: list[dict[str, Any]] = []
    server = _server(captured)
    resp = server._call_tool("harness_self_wake_cancel", {"event_id": "wake-abc"}, req_id=1)
    assert _tool_text(resp)["ok"] is True
    assert captured[0]["method"] == "POST"
    assert captured[0]["path"] == "/timer/cancel"
    assert captured[0]["body"] == {"chat_id": "chat-1", "event_id": "wake-abc"}


def test_self_wake_cancel_requires_event_id() -> None:
    server = _server([])
    resp = server._call_tool("harness_self_wake_cancel", {}, req_id=1)
    assert "error" in resp


def _ctl_socket(tmp_path, monkeypatch, status: str = "scheduled"):
    """Bind a fake control socket; return the captured-request list."""
    import socket as _socket
    import threading
    from pathlib import Path

    captured: list[dict[str, Any]] = []
    # Shallow /tmp base, not tmp_path: macOS TMPDIR sits under a deep
    # /var/folders/... prefix that pushes the socket past AF_UNIX sun_path.
    # tmp_path.name keeps per-test uniqueness without the depth.
    sock_dir = Path("/tmp") / tmp_path.name
    sock_dir.mkdir(exist_ok=True)
    path = sock_dir / "control.sock"
    path.unlink(missing_ok=True)  # stale socket from a prior run would block bind()
    srv = _socket.socket(_socket.AF_UNIX, _socket.SOCK_STREAM)
    srv.bind(str(path))
    srv.listen(1)

    def _serve() -> None:
        conn, _ = srv.accept()
        try:
            captured.append(json.loads(conn.recv(4096).decode("utf-8")))
            conn.sendall(json.dumps({"status": status, "pid": 1, "service": "x"}).encode())
        finally:
            conn.close()
            srv.close()

    threading.Thread(target=_serve, daemon=True).start()
    monkeypatch.setenv("DIPLOID_CONTROL_SOCKET", str(path))
    monkeypatch.setenv("DIPLOID_SERVICE_NAME", "vesper.service")
    monkeypatch.setenv("DIPLOID_CONTROL_TOKEN", "tok-abc")
    return captured


def test_restart_tool_listed() -> None:
    server = HarnessMcpServer(chat_id="chat-1", harness_url="http://127.0.0.1:1")
    assert "harness_restart" in {t["name"] for t in server._tools()}


def test_restart_posts_to_control_socket(tmp_path, monkeypatch) -> None:
    captured = _ctl_socket(tmp_path, monkeypatch)
    server = _server([])
    resp = server._call_tool(
        "harness_restart",
        {"service": "aurelia.service", "reason": "she is wedged"},
        req_id=1,
    )
    assert _tool_text(resp) == {"service": "aurelia.service", "status": "scheduled"}
    req = captured[0]
    assert req["action"] == "restart_service"
    assert req["service"] == "aurelia.service"
    assert req["reason"] == "she is wedged"
    assert req["chat_id"] == "chat-1"
    assert req["token"] == "tok-abc"


def test_restart_schema_exposes_continuation_without_caller_chat_id() -> None:
    server = HarnessMcpServer(chat_id="chat-1", harness_url="http://127.0.0.1:1")
    tool = next(t for t in server._tools() if t["name"] == "harness_restart")
    schema = tool["inputSchema"]
    assert "chat_id" not in schema["properties"]
    assert schema["additionalProperties"] is False
    assert set(schema["properties"]["intent"]["properties"]) == {"probes"}
    assert schema["properties"]["intent"]["additionalProperties"] is False
    assert set(schema["properties"]["intent"]["properties"]["probes"]["items"]["enum"]) == {
        "health_endpoint",
        "service_active",
        "mcp_tools_loaded",
    }


def test_restart_propagates_continuation_decision(tmp_path, monkeypatch) -> None:
    captured = _ctl_socket(tmp_path, monkeypatch)
    server = _server([])
    resp = server._call_tool(
        "harness_restart",
        {
            "service": "aurelia.service",
            "reason": "she is wedged",
            "intent": {"probes": ["service_active", "health_endpoint"]},
        },
        req_id=1,
    )
    assert _tool_text(resp)["status"] == "scheduled"
    assert captured[0]["continuation"] == {
        "intent": {"probes": ["service_active", "health_endpoint"]}
    }


def test_restart_propagates_explicit_no_continuation(tmp_path, monkeypatch) -> None:
    captured = _ctl_socket(tmp_path, monkeypatch)
    server = _server([])
    resp = server._call_tool(
        "harness_restart",
        {"reason": "operator asked", "no_continuation": True},
        req_id=1,
    )
    assert _tool_text(resp)["status"] == "scheduled"
    assert captured[0]["continuation"] == {"no_continuation": True}


def test_restart_chat_id_mismatch_refused_with_incident(tmp_path, monkeypatch) -> None:
    captured = _ctl_socket(tmp_path, monkeypatch)
    http_calls: list[dict[str, Any]] = []
    server = _server(http_calls)
    resp = server._call_tool(
        "harness_restart",
        {"reason": "route elsewhere", "chat_id": "other-chat"},
        req_id=1,
    )
    assert "error" in resp
    assert captured == []
    assert http_calls[0]["path"] == "/plugin-incidents"
    assert http_calls[0]["body"]["action"] == "forgery_refused"
    assert "other-chat" in http_calls[0]["body"]["error"]


def test_restart_exact_scoped_chat_id_is_transport_only(tmp_path, monkeypatch) -> None:
    captured = _ctl_socket(tmp_path, monkeypatch)
    server = _server([])
    resp = server._call_tool(
        "harness_restart",
        {"reason": "reload", "chat_id": "chat-1"},
        req_id=1,
    )
    assert _tool_text(resp)["status"] == "scheduled"
    assert captured[0]["chat_id"] == "chat-1"


def test_restart_rejects_unknown_fields_before_socket(tmp_path, monkeypatch) -> None:
    captured = _ctl_socket(tmp_path, monkeypatch)
    http_calls: list[dict[str, Any]] = []
    server = _server(http_calls)
    resp = server._call_tool(
        "harness_restart",
        {"reason": "reload", "witness": "operator-witness"},
        req_id=1,
    )
    assert "error" in resp
    assert captured == []
    assert http_calls[0]["path"] == "/plugin-incidents"


def test_restart_defaults_to_own_service(tmp_path, monkeypatch) -> None:
    captured = _ctl_socket(tmp_path, monkeypatch)
    server = _server([])
    resp = server._call_tool("harness_restart", {"reason": "reload"}, req_id=1)
    assert _tool_text(resp)["service"] == "vesper.service"
    assert captured[0]["service"] == "vesper.service"


def test_restart_requires_reason(tmp_path, monkeypatch) -> None:
    _ctl_socket(tmp_path, monkeypatch)
    server = _server([])
    resp = server._call_tool("harness_restart", {"service": "x.service"}, req_id=1)
    assert "error" in resp


def test_restart_gate_rejection_is_an_error(tmp_path, monkeypatch) -> None:
    _ctl_socket(tmp_path, monkeypatch, status="rejected: gated")
    server = _server([])
    resp = server._call_tool("harness_restart", {"reason": "r"}, req_id=1)
    assert "error" in resp
    assert "rejected" in resp["error"]["message"]


def test_restart_without_socket_is_an_error(monkeypatch) -> None:
    monkeypatch.delenv("DIPLOID_CONTROL_SOCKET", raising=False)
    monkeypatch.delenv("DIPLOID_SERVICE_NAME", raising=False)
    monkeypatch.delenv("DIPLOID_CONTROL_TOKEN", raising=False)
    server = _server([])
    resp = server._call_tool(
        "harness_restart", {"service": "missing.service", "reason": "r"}, req_id=1
    )
    assert "error" in resp


def test_cron_list_tool_listed() -> None:
    server = HarnessMcpServer(chat_id="chat-1", harness_url="http://127.0.0.1:1")
    assert "harness_cron_list" in {t["name"] for t in server._tools()}


def test_cron_list_gets_cron_endpoint() -> None:
    captured: list[dict[str, Any]] = []
    server = _server(captured)
    resp = server._call_tool("harness_cron_list", {}, req_id=1)
    assert captured[0]["method"] == "GET"
    assert captured[0]["path"] == "/cron"
    out = _tool_text(resp)
    assert out["jobs"] == []


def test_cron_list_passes_trigger_fields() -> None:
    server = HarnessMcpServer(chat_id="chat-1", harness_url="http://127.0.0.1:1")

    def fake_request(method: str, path: str, body: dict[str, Any] | None = None):
        return {
            "enabled": True,
            "warnings": [],
            "jobs": [
                {
                    "id": "watcher",
                    "enabled": True,
                    "source": "persona",
                    "delivery": "digest",
                    "call_type": "script",
                    "schedule": None,
                    "trigger": {"type": "file", "path": "session:inbox.flag"},
                    "trigger_state": {"seen_mtime": 1.0, "fired_at": None, "held": False},
                    "next_due_at": None,
                    "running": False,
                    "turns_today": 0,
                }
            ],
        }

    server._request = fake_request  # type: ignore[method-assign]
    resp = server._call_tool("harness_cron_list", {}, req_id=1)
    job = _tool_text(resp)["jobs"][0]
    assert job["trigger"]["type"] == "file"
    assert job["trigger_state"]["seen_mtime"] == 1.0
    assert job["schedule"] is None


def _server_with(result: Any) -> tuple[HarnessMcpServer, list[dict[str, Any]]]:
    captured: list[dict[str, Any]] = []
    server = HarnessMcpServer(chat_id="chat-1", harness_url="http://127.0.0.1:1")

    def fake_request(method: str, path: str, body: dict[str, Any] | None = None):
        captured.append({"method": method, "path": path, "body": body})
        return result

    server._request = fake_request  # type: ignore[method-assign]
    return server, captured


def test_plan_tools_listed() -> None:
    server = HarnessMcpServer(chat_id="chat-1", harness_url="http://127.0.0.1:1")
    names = {t["name"] for t in server._tools()}
    assert {
        "plan_create",
        "plan_list",
        "plan_task_start",
        "plan_task_done",
        "plan_task_fail",
    } <= names


def test_plan_create_posts_with_noop_default() -> None:
    server, captured = _server_with({"id": "plan-1", "ok": True})
    resp = server._call_tool(
        "plan_create",
        {
            "name": "board-test",
            "tasks": [{"name": "a"}, {"name": "b", "type": "shell"}],
        },
        req_id=1,
    )
    assert "error" not in resp
    assert captured[0]["method"] == "POST"
    assert captured[0]["path"] == "/plan/create"
    body = captured[0]["body"]
    assert body["chat_id"] == "chat-1"
    assert body["origin"] == "agent"
    assert body["tasks"][0]["type"] == "noop"
    assert body["tasks"][1]["type"] == "shell"


def test_plan_create_requires_name() -> None:
    server, captured = _server_with({"ok": True})
    resp = server._call_tool("plan_create", {"tasks": [{"name": "a"}]}, req_id=1)
    assert "error" in resp
    assert not captured


def test_plan_list_filters_to_chat() -> None:
    server, captured = _server_with(
        [
            {"id": "p1", "chat_id": "chat-1", "name": "mine"},
            {"id": "p2", "chat_id": "other", "name": "theirs"},
            {"id": "p3", "chat_id": None, "name": "cron"},
        ]
    )
    resp = server._call_tool("plan_list", {}, req_id=1)
    out = _tool_text(resp)
    assert [p["id"] for p in out] == ["p1"]
    assert captured[0]["method"] == "GET"
    assert captured[0]["path"] == "/plan/list"


def test_plan_task_transitions() -> None:
    server, captured = _server_with({"ok": True})
    server._call_tool("plan_task_start", {"plan_id": "p1"}, req_id=1)
    assert captured[0] == {
        "method": "POST",
        "path": "/plan/task/start",
        "body": {"plan_id": "p1"},
    }

    server._call_tool(
        "plan_task_done",
        {"plan_id": "p1", "task_id": "t1", "result": "shipped"},
        req_id=2,
    )
    assert captured[1]["path"] == "/plan/task/done"
    assert captured[1]["body"]["result"] == "shipped"
    assert captured[1]["body"]["log"] == ""

    server._call_tool(
        "plan_task_fail",
        {"plan_id": "p1", "task_id": "t1", "log": "abandoned"},
        req_id=3,
    )
    assert captured[2]["path"] == "/plan/task/fail"
    assert captured[2]["body"]["log"] == "abandoned"


def test_plan_task_done_requires_task_id() -> None:
    server, captured = _server_with({"ok": True})
    resp = server._call_tool("plan_task_done", {"plan_id": "p1"}, req_id=1)
    assert "error" in resp
    assert not captured


def test_skills_index_listed() -> None:
    server = HarnessMcpServer(chat_id="chat-1", harness_url="http://127.0.0.1:1")
    names = {t["name"] for t in server._tools()}
    assert "skills_index" in names


def test_skills_index_returns_catalog_reply() -> None:
    catalog = (
        "## Skill catalog\n"
        "- /review (enabled) — Review staged changes\n"
        "- /body (disabled) — Body state\n"
    )
    server, captured = _server_with({"reply": catalog})
    resp = server._call_tool("skills_index", {}, req_id=1)
    text = resp["result"]["content"][0]["text"]
    assert text == catalog
    assert captured[0] == {
        "method": "GET",
        "path": "/skills/index/chat-1",
        "body": None,
    }


def test_skills_index_propagates_errors() -> None:
    server, captured = _server_with({"error": "HTTP 403: denied"})
    resp = server._call_tool("skills_index", {}, req_id=1)
    assert resp["error"]["message"] == "HTTP 403: denied"
    assert captured[0]["path"] == "/skills/index/chat-1"
