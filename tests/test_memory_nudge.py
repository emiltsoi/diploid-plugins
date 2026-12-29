"""Tests for the memory_nudge plugin."""

from __future__ import annotations

import logging
import time
from pathlib import Path

from diploid_agent.config import (
    Config,
    DiploidConfig,
    HarnessConfig,
    PersonaConfig,
    PlanConfig,
    PluginConfig,
    Secrets,
)
from diploid_agent.models import SessionRecord, WakeEvent
from diploid_agent.plugins.base import TurnInfo
from diploid_agent.plugins.contexts import MemoryTransitionContext

from diploid_plugins.memory_nudge.memory_nudge import MemoryNudgePlugin

CHAT_ID = "chat-1"
CHAT_CAP = 100
PERSONA_CAP = 100


def _make_config(tmp_path: Path) -> Config:
    return Config(
        diploid=DiploidConfig(bin="/bin/echo", model="swe-1-7"),
        persona=PersonaConfig(
            name="test-pilot",
            profile_root=tmp_path / "persona",
        ),
        harness=HarnessConfig(
            sessions_root=tmp_path / "sessions",
            session_store_path=tmp_path / "sessions.jsonl",
            plan=PlanConfig(root=tmp_path / "plans"),
            memory={
                "backend": "file",
                "max_chat_memory_chars": CHAT_CAP,
                "max_persona_memory_chars": PERSONA_CAP,
            },  # type: ignore[arg-type]
            session_prune_enabled=False,
        ),
        secrets=Secrets(WINDSURF_API_KEY="test-key"),
    )


class FakeWakeQueue:
    def __init__(self) -> None:
        self.events: list[WakeEvent] = []
        self._next_id = 0

    def enqueue(self, event: WakeEvent) -> WakeEvent:
        if not event.id:
            self._next_id += 1
            event.id = f"wake-{self._next_id}"
        self.events.append(event)
        return event

    def pending(
        self,
        chat_id: str | None = None,
        now: float | None = None,
    ) -> list[WakeEvent]:
        events = list(self.events)
        if chat_id is not None:
            events = [e for e in events if e.chat_id == chat_id]
        return events

    def complete(self, event_id: str) -> WakeEvent | None:
        for i, e in enumerate(self.events):
            if e.id == event_id:
                return self.events.pop(i)
        return None


class FakeRuntime:
    def __init__(self, config: Config) -> None:
        self.config = config
        self.sessions_root = config.harness.sessions_root
        self.wake_queue = FakeWakeQueue()


def _make_plugin(
    tmp_path: Path,
    runtime: FakeRuntime,
    plugin_config: dict | None = None,
) -> MemoryNudgePlugin:
    config = {"enabled": True, "cooldown_seconds": 1800.0}
    config.update(plugin_config or {})
    return MemoryNudgePlugin(
        PluginConfig(
            name="memory_nudge",
            enabled=True,
            module="diploid_plugins.memory_nudge",
            state_file="chat_memory_nudge.json",
            config=config,
        ),
        CHAT_ID,
        tmp_path,
        runtime=runtime,
    )


def _turn() -> TurnInfo:
    return TurnInfo(
        chat_id=CHAT_ID,
        session_id="s1",
        session_number=1,
        turn_number=1,
        updated_at=time.time(),
        last_stop_reason="completed",
        user_message="hello",
        reply="ok",
    )


def _record() -> SessionRecord:
    return SessionRecord(
        chat_id=CHAT_ID,
        session_number=1,
        session_id="s1",
        model="m1",
        persona="test",
        cwd="/tmp",
        created_at=0.0,
        updated_at=0.0,
    )


def _chat_memory_path(tmp_path: Path) -> Path:
    return tmp_path / "sessions" / CHAT_ID / "chat_MEMORY.md"


def _persona_memory_path(tmp_path: Path) -> Path:
    return tmp_path / "persona" / "MEMORY.md"


def _write_chat_memory(tmp_path: Path, size: int) -> Path:
    path = _chat_memory_path(tmp_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("x" * size, encoding="utf-8")
    return path


def _write_persona_memory(tmp_path: Path, size: int) -> Path:
    path = _persona_memory_path(tmp_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("x" * size, encoding="utf-8")
    return path


def test_after_turn_enqueues_once_and_dedupes(tmp_path: Path) -> None:
    runtime = FakeRuntime(_make_config(tmp_path))
    plugin = _make_plugin(tmp_path, runtime)
    _write_chat_memory(tmp_path, CHAT_CAP + 10)

    plugin.after_turn(_turn())
    plugin.after_turn(_turn())

    events = runtime.wake_queue.events
    assert len(events) == 1
    event = events[0]
    assert event.chat_id == CHAT_ID
    assert event.reason == "memory_nudge"
    assert event.priority == 1
    assert event.silent is True
    assert event.ready is True
    assert event.scheduled_at <= time.time()
    assert event.payload["kind"] == "chat"
    assert event.payload["retry_after"] == 60.0
    assert event.payload["notify"] is True
    text = event.payload["user_message"]
    assert text.startswith("[harness nudge: memory over budget — chat]")
    assert str(_chat_memory_path(tmp_path)) in text
    assert str(CHAT_CAP + 10) in text
    assert str(CHAT_CAP) in text
    assert plugin._state["chat"]["attempts"] == 1
    assert plugin._state["chat"]["last_seen_total"] == CHAT_CAP + 10


def test_under_cap_noop_and_attempts_reset(tmp_path: Path) -> None:
    runtime = FakeRuntime(_make_config(tmp_path))
    plugin = _make_plugin(tmp_path, runtime)
    _write_chat_memory(tmp_path, CHAT_CAP - 10)
    plugin._state["chat"] = {"attempts": 2, "last_nudge_at": 1.0, "escalated": True}

    plugin.after_turn(_turn())

    assert not runtime.wake_queue.events
    assert "chat" not in plugin._state


def test_missing_memory_file_is_noop(tmp_path: Path) -> None:
    runtime = FakeRuntime(_make_config(tmp_path))
    plugin = _make_plugin(tmp_path, runtime)

    plugin.after_turn(_turn())

    assert not runtime.wake_queue.events


def test_cooldown_blocks_rearm_then_rearms(tmp_path: Path) -> None:
    runtime = FakeRuntime(_make_config(tmp_path))
    plugin = _make_plugin(tmp_path, runtime, {"cooldown_seconds": 600.0})
    _write_chat_memory(tmp_path, CHAT_CAP + 10)

    plugin.after_turn(_turn())
    assert len(runtime.wake_queue.events) == 1

    # The wake was consumed (delivered); the file is still over cap.
    runtime.wake_queue.events.clear()
    plugin.after_turn(_turn())
    assert not runtime.wake_queue.events

    # Past the cooldown window it re-arms.
    plugin._state["chat"]["last_nudge_at"] = time.time() - 601.0
    plugin.after_turn(_turn())
    assert len(runtime.wake_queue.events) == 1
    assert plugin._state["chat"]["attempts"] == 2


def test_nudge_turn_chains_next_attempt_while_executor_still_leased(
    tmp_path: Path,
) -> None:
    """Production ordering: the executing row is still pending (leased) during
    the nudge turn's own after_turn; the next attempt chains at now+cooldown."""
    runtime = FakeRuntime(_make_config(tmp_path))
    plugin = _make_plugin(tmp_path, runtime, {"cooldown_seconds": 600.0})
    _write_chat_memory(tmp_path, CHAT_CAP + 10)

    plugin.after_turn(_turn())
    assert len(runtime.wake_queue.events) == 1
    executor = runtime.wake_queue.events[0]
    executor.leased_until = time.time() + 300.0

    nudge_turn = _turn()
    nudge_turn.user_message = executor.payload["user_message"]
    before = time.time()
    plugin.after_turn(nudge_turn)

    assert len(runtime.wake_queue.events) == 2
    chained = runtime.wake_queue.events[1]
    assert chained.payload["kind"] == "chat"
    assert chained.scheduled_at >= before + 600.0 - 0.5
    assert chained.scheduled_at <= time.time() + 600.0
    assert plugin._state["chat"]["attempts"] == 2

    # When wake() returns the executor completes; exactly one nudge remains.
    runtime.wake_queue.complete(executor.id)
    assert runtime.wake_queue.events == [chained]


def test_nudge_turn_extra_pending_row_still_blocks(tmp_path: Path) -> None:
    """Only the executing row is exempt; a second pending row blocks arming."""
    runtime = FakeRuntime(_make_config(tmp_path))
    plugin = _make_plugin(tmp_path, runtime, {"cooldown_seconds": 600.0})
    _write_chat_memory(tmp_path, CHAT_CAP + 10)

    plugin.after_turn(_turn())
    executor = runtime.wake_queue.events[0]
    executor.leased_until = time.time() + 300.0
    plugin._arm(
        "chat",
        _chat_memory_path(tmp_path),
        CHAT_CAP + 10,
        CHAT_CAP,
        plugin._kind_state("chat"),
        time.time(),
        delay=600.0,
    )
    assert len(runtime.wake_queue.events) == 2

    nudge_turn = _turn()
    nudge_turn.user_message = executor.payload["user_message"]
    plugin.after_turn(nudge_turn)

    assert len(runtime.wake_queue.events) == 2


def test_nudge_turn_exhaustion_escalates_on_nudge_turn(tmp_path: Path) -> None:
    runtime = FakeRuntime(_make_config(tmp_path))
    plugin = _make_plugin(tmp_path, runtime, {"max_attempts": 1})
    _write_chat_memory(tmp_path, CHAT_CAP + 10)

    plugin.after_turn(_turn())
    executor = runtime.wake_queue.events[0]
    executor.leased_until = time.time() + 300.0

    nudge_turn = _turn()
    nudge_turn.user_message = executor.payload["user_message"]
    plugin.after_turn(nudge_turn)

    assert nudge_turn.notice is not None
    assert "still over budget after 1 self-prune nudges" in nudge_turn.notice
    assert len(runtime.wake_queue.events) == 1
    assert plugin._state["chat"]["escalated"] is True


def test_nudge_turn_under_cap_resets(tmp_path: Path) -> None:
    runtime = FakeRuntime(_make_config(tmp_path))
    plugin = _make_plugin(tmp_path, runtime)
    _write_chat_memory(tmp_path, CHAT_CAP + 10)
    plugin.after_turn(_turn())
    executor = runtime.wake_queue.events[0]

    # The seat pruned the file during its nudge turn.
    _write_chat_memory(tmp_path, CHAT_CAP - 10)
    nudge_turn = _turn()
    nudge_turn.user_message = executor.payload["user_message"]
    plugin.after_turn(nudge_turn)

    assert "chat" not in plugin._state
    assert len(runtime.wake_queue.events) == 1


def test_attempt_exhaustion_escalates_once(tmp_path: Path) -> None:
    runtime = FakeRuntime(_make_config(tmp_path))
    plugin = _make_plugin(tmp_path, runtime, {"max_attempts": 1})
    path = _write_chat_memory(tmp_path, CHAT_CAP + 10)

    plugin.after_turn(_turn())
    assert len(runtime.wake_queue.events) == 1
    assert plugin._state["chat"]["attempts"] == 1

    # Wake delivered; file still over cap -> escalate via turn.notice.
    runtime.wake_queue.events.clear()
    turn = _turn()
    plugin.after_turn(turn)

    assert turn.notice is not None
    assert "still over budget after 1 self-prune nudges" in turn.notice
    assert str(path) in turn.notice
    assert plugin._state["chat"]["escalated"] is True
    assert not runtime.wake_queue.events

    # Latched: no repeat inside the escalation cooldown.
    turn2 = _turn()
    plugin.after_turn(turn2)
    assert turn2.notice is None

    # After the escalation cooldown the notice repeats.
    plugin._state["chat"]["last_escalated_at"] = time.time() - 90000.0
    turn3 = _turn()
    plugin.after_turn(turn3)
    assert turn3.notice is not None
    assert "Manual prune needed" in turn3.notice


def test_escalation_disabled_by_config(tmp_path: Path) -> None:
    runtime = FakeRuntime(_make_config(tmp_path))
    plugin = _make_plugin(
        tmp_path,
        runtime,
        {"max_attempts": 1, "escalate_to_operator": False},
    )
    _write_chat_memory(tmp_path, CHAT_CAP + 10)

    plugin.after_turn(_turn())
    runtime.wake_queue.events.clear()
    turn = _turn()
    plugin.after_turn(turn)

    assert turn.notice is None


def test_persona_kind_nudge(tmp_path: Path) -> None:
    runtime = FakeRuntime(_make_config(tmp_path))
    plugin = _make_plugin(tmp_path, runtime, {"check_chat": False})
    _write_persona_memory(tmp_path, PERSONA_CAP + 10)

    plugin.after_turn(_turn())

    assert len(runtime.wake_queue.events) == 1
    event = runtime.wake_queue.events[0]
    assert event.payload["kind"] == "persona"
    assert event.payload["user_message"].startswith("[harness nudge: memory over budget — persona]")
    assert str(_persona_memory_path(tmp_path)) in event.payload["user_message"]
    assert "Persona memory" in event.payload["user_message"]


def test_both_kinds_can_be_armed(tmp_path: Path) -> None:
    runtime = FakeRuntime(_make_config(tmp_path))
    plugin = _make_plugin(tmp_path, runtime)
    _write_chat_memory(tmp_path, CHAT_CAP + 10)
    _write_persona_memory(tmp_path, PERSONA_CAP + 10)

    plugin.after_turn(_turn())

    kinds = {e.payload["kind"] for e in runtime.wake_queue.events}
    assert kinds == {"chat", "persona"}


def test_cap_zero_disables_kind(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    config.harness.memory.max_chat_memory_chars = 0
    runtime = FakeRuntime(config)
    plugin = _make_plugin(tmp_path, runtime)
    _write_chat_memory(tmp_path, 10)

    plugin.after_turn(_turn())

    assert not runtime.wake_queue.events


def test_disabled_plugin_is_noop(tmp_path: Path) -> None:
    runtime = FakeRuntime(_make_config(tmp_path))
    plugin = _make_plugin(tmp_path, runtime, {"enabled": False})
    _write_chat_memory(tmp_path, CHAT_CAP + 10)

    plugin.after_turn(_turn())

    assert not runtime.wake_queue.events

    ctx = MemoryTransitionContext(
        chat_id=CHAT_ID,
        record=_record(),
        kind="chat",
        path=_chat_memory_path(tmp_path),
        total=CHAT_CAP + 10,
        cap=CHAT_CAP,
        notice="default",
        suppress_default=False,
    )
    assert plugin.on_chat_memory_transition(ctx) is ctx
    assert ctx.suppress_default is False
    assert ctx.notice == "default"


def test_consult_hook_suppresses_default_when_armable(tmp_path: Path) -> None:
    runtime = FakeRuntime(_make_config(tmp_path))
    plugin = _make_plugin(tmp_path, runtime)
    path = _write_chat_memory(tmp_path, CHAT_CAP + 10)

    ctx = MemoryTransitionContext(
        chat_id=CHAT_ID,
        record=_record(),
        kind="chat",
        path=path,
        total=CHAT_CAP + 10,
        cap=CHAT_CAP,
        notice="default notice",
        suppress_default=False,
    )
    result = plugin.on_chat_memory_transition(ctx)

    assert result is ctx
    assert ctx.suppress_default is True
    assert "a self-prune nudge will fire at turn end" in ctx.notice
    assert f"{CHAT_CAP + 10}/{CHAT_CAP}" in ctx.notice


def test_consult_hook_passes_through_on_down_transition(tmp_path: Path) -> None:
    runtime = FakeRuntime(_make_config(tmp_path))
    plugin = _make_plugin(tmp_path, runtime)

    ctx = MemoryTransitionContext(
        chat_id=CHAT_ID,
        record=_record(),
        kind="chat",
        path=_chat_memory_path(tmp_path),
        total=CHAT_CAP - 10,
        cap=CHAT_CAP,
        notice=None,
        suppress_default=False,
    )
    result = plugin.on_chat_memory_transition(ctx)

    assert result is ctx
    assert ctx.suppress_default is False
    assert ctx.notice is None


def test_consult_hook_when_nudge_pending(tmp_path: Path) -> None:
    runtime = FakeRuntime(_make_config(tmp_path))
    plugin = _make_plugin(tmp_path, runtime)
    _write_persona_memory(tmp_path, PERSONA_CAP + 10)
    plugin.after_turn(_turn())
    assert len(runtime.wake_queue.events) == 1

    ctx = MemoryTransitionContext(
        chat_id=CHAT_ID,
        record=_record(),
        kind="persona",
        path=_persona_memory_path(tmp_path),
        total=PERSONA_CAP + 10,
        cap=PERSONA_CAP,
        notice="default",
        suppress_default=False,
    )
    plugin.on_persona_memory_transition(ctx)

    assert ctx.suppress_default is True
    assert "Persona memory is over budget" in ctx.notice


def test_warns_when_timer_disabled(tmp_path: Path, caplog) -> None:
    config = _make_config(tmp_path)
    config.harness.timer.enabled = False
    runtime = FakeRuntime(config)

    with caplog.at_level(logging.WARNING):
        _make_plugin(tmp_path, runtime)

    assert "harness.timer.enabled" in caplog.text


def test_after_turn_never_raises(tmp_path: Path) -> None:
    runtime = FakeRuntime(_make_config(tmp_path))
    plugin = _make_plugin(tmp_path, runtime)
    _write_chat_memory(tmp_path, CHAT_CAP + 10)

    class BoomQueue(FakeWakeQueue):
        def pending(self, chat_id=None, now=None):
            raise RuntimeError("boom")

    runtime.wake_queue = BoomQueue()
    plugin.after_turn(_turn())  # must not raise

    plugin_none = MemoryNudgePlugin(
        PluginConfig(
            name="memory_nudge",
            enabled=True,
            module="diploid_plugins.memory_nudge",
            state_file="chat_memory_nudge.json",
            config={"enabled": True},
        ),
        CHAT_ID,
        tmp_path,
        runtime=None,
    )
    plugin_none.after_turn(_turn())  # must not raise


def test_state_persists_across_instances(tmp_path: Path) -> None:
    runtime = FakeRuntime(_make_config(tmp_path))
    plugin = _make_plugin(tmp_path, runtime)
    _write_chat_memory(tmp_path, CHAT_CAP + 10)

    plugin.after_turn(_turn())
    assert plugin._state["chat"]["attempts"] == 1

    fresh = _make_plugin(tmp_path, runtime)
    assert fresh._state["chat"]["attempts"] == 1
