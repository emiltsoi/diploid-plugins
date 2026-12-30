"""Tests for the bridge/surface handoff plugin."""

from pathlib import Path

from diploid_agent.config import PluginConfig
from diploid_agent.models import SessionRecord
from diploid_agent.plugins.base import SessionArchiveContext, WakeContext

from diploid_plugins.bridge.bridge import BridgePlugin
from diploid_plugins.bridge.config import BridgeConfig
from diploid_plugins.bridge.manager import BridgeManager


def _make_plugin(tmp_path: Path, chat_id: str = "chat-1") -> BridgePlugin:
    return BridgePlugin(
        PluginConfig(
            name="bridge",
            enabled=True,
            state_file="chat_bridge_state.json",
            max_prompt_chars=512,
        ),
        chat_id,
        tmp_path,
    )


def _waking_context() -> WakeContext:
    return WakeContext(
        chat_id="chat-1",
        record=None,
        now=1.0,
        instance_id="i1",
        instance_started_at=1.0,
        previous_turn_at=None,
        pending_dispatches=[],
    )


def test_manager_writes_bridge_and_surface(tmp_path: Path) -> None:
    mgr = BridgeManager("chat-1", tmp_path, BridgeConfig())
    chat_dir = tmp_path / "chat-1"
    chat_dir.mkdir()
    (chat_dir / "chat_self_state.md").write_text(
        "I am warm and settled.\n\n## next-self\nPick up the thread."
    )
    (chat_dir / "chat_body_state.json").write_text('{"felt_warmth": 0.6, "felt_summary": "mild"}')
    (chat_dir / "chat_working_memory.json").write_text(
        '{"intent": "finish continuity wave", "open_questions": ["what next?"]}'
    )
    (chat_dir / "chat_TASKS.md").write_text(
        "# Tasks\n\n## Open\n- bridge plugin\n- tests\n\n## Done\n- plan"
    )
    (chat_dir / "chat_wake_state.json").write_text(
        '{"last_user_message": "go", "last_assistant_reply": "done"}'
    )

    record = SessionRecord(
        chat_id="chat-1",
        session_number=1,
        session_id="s1",
        model="m1",
        persona="aurelia",
        cwd="/tmp",
        created_at=0.0,
        updated_at=1.0,
        turn_number=3,
    )
    mgr.write_handoff(record)

    bridge = (chat_dir / "chat_bridge.md").read_text()
    surface = (chat_dir / "chat_surface.md").read_text()

    assert "# BRIDGE" in bridge
    assert "I am warm and settled" in bridge
    assert "## Next-Self Handoff" in bridge
    assert "finish continuity wave" in bridge
    assert "bridge plugin" in bridge

    assert "# SURFACE" in surface
    assert "I am warm and settled" in surface
    assert "user asked: go" in surface
    assert "Body: mild" in surface


def test_prompt_block_returns_surface_and_rejects_stale(tmp_path: Path) -> None:
    mgr = BridgeManager("chat-1", tmp_path, BridgeConfig(surface_stale_hours=1.0))
    chat_dir = tmp_path / "chat-1"
    chat_dir.mkdir()
    (chat_dir / "chat_self_state.md").write_text("I am here.")
    (chat_dir / "chat_body_state.json").write_text('{"felt_warmth": 0.0}')
    (chat_dir / "chat_working_memory.json").write_text('{"intent": ""}')
    (chat_dir / "chat_TASKS.md").write_text("")
    (chat_dir / "chat_wake_state.json").write_text("{}")

    mgr.write_handoff(None)
    block = mgr.prompt_block()
    assert block is not None
    assert "## Bridge surface" in block
    assert "I am here" in block

    # Fake a stale mtime.
    import time

    path = chat_dir / "chat_surface.md"
    import os

    os.utime(path, (time.time() - 7200, time.time() - 7200))

    assert mgr.prompt_block() is None


def test_plugin_before_session_archive_writes_surface(tmp_path: Path) -> None:
    p = _make_plugin(tmp_path)
    chat_dir = tmp_path / "chat-1"
    chat_dir.mkdir()
    (chat_dir / "chat_self_state.md").write_text("I am settled.")
    (chat_dir / "chat_body_state.json").write_text('{"felt_warmth": 0.5}')
    (chat_dir / "chat_working_memory.json").write_text('{"intent": ""}')
    (chat_dir / "chat_TASKS.md").write_text("")
    (chat_dir / "chat_wake_state.json").write_text("{}")

    record = SessionRecord(
        chat_id="chat-1",
        session_number=1,
        session_id="s1",
        model="m1",
        persona="aurelia",
        cwd="/tmp",
        created_at=0.0,
        updated_at=1.0,
        turn_number=2,
    )
    p.before_session_archive(SessionArchiveContext(chat_id="chat-1", old_record=record))

    assert (chat_dir / "chat_surface.md").exists()
    assert (chat_dir / "chat_bridge.md").exists()


def _seed_handoff_files(chat_dir: Path) -> None:
    """Write the per-chat state files write_handoff reads."""
    chat_dir.mkdir(exist_ok=True)
    (chat_dir / "chat_self_state.md").write_text(
        "I am warm and settled.\n\n## next-self\nPick up the thread."
    )
    (chat_dir / "chat_body_state.json").write_text('{"felt_warmth": 0.6, "felt_summary": "mild"}')
    (chat_dir / "chat_working_memory.json").write_text(
        '{"intent": "finish continuity wave", "open_questions": ["what next?"]}'
    )
    (chat_dir / "chat_TASKS.md").write_text(
        "# Tasks\n\n## Open\n- bridge plugin\n- tests\n\n## Done\n- plan"
    )
    (chat_dir / "chat_wake_state.json").write_text(
        '{"last_user_message": "go", "last_assistant_reply": "done"}'
    )


def test_self_state_pointer_config_parse(tmp_path: Path) -> None:
    p = BridgePlugin(
        PluginConfig(
            name="bridge",
            enabled=True,
            config={"self_state_pointer": True},
        ),
        "chat-1",
        tmp_path,
    )
    assert p._manager.config.self_state_pointer is True

    default = _make_plugin(tmp_path, chat_id="chat-2")
    assert default._manager.config.self_state_pointer is False


def test_prompt_block_default_mode_byte_identical(tmp_path: Path) -> None:
    chat_dir = tmp_path / "chat-1"
    _seed_handoff_files(chat_dir)
    mgr = BridgeManager("chat-1", tmp_path, BridgeConfig())
    mgr.write_handoff(None)

    assert mgr.prompt_block() == (
        "## Bridge surface\n"
        "\n"
        "I am warm and settled.\n"
        "\n"
        "- user asked: go\n"
        "- Continuing: finish continuity wave\n"
        "- Next self: Pick up the thread.\n"
        "- Body: mild (warmth 0.60)"
    )


def test_prompt_block_self_state_pointer(tmp_path: Path) -> None:
    chat_dir = tmp_path / "chat-1"
    _seed_handoff_files(chat_dir)
    mgr = BridgeManager("chat-1", tmp_path, BridgeConfig(self_state_pointer=True))
    mgr.write_handoff(None)

    block = mgr.prompt_block()
    assert block == (
        "## Bridge surface\n"
        "\n"
        "self_state carried below (State I am resuming from)\n"
        "\n"
        "- user asked: go\n"
        "- Continuing: finish continuity wave\n"
        "- Body: mild (warmth 0.60)"
    )

    # The surface file keeps its full Personal content for other readers.
    surface = (chat_dir / "chat_surface.md").read_text()
    assert "I am warm and settled." in surface
    assert "Next self: Pick up the thread." in surface


def test_prompt_block_pointer_missing_sections(tmp_path: Path) -> None:
    chat_dir = tmp_path / "chat-1"
    chat_dir.mkdir()
    mgr = BridgeManager("chat-1", tmp_path, BridgeConfig(self_state_pointer=True))
    surface_path = chat_dir / "chat_surface.md"

    # No Personal section: render what exists, no dangling pointer.
    surface_path.write_text(
        "# SURFACE\n\n## Where We Left Off\n- user asked: go\n- Body: settled\n"
    )
    block = mgr.prompt_block()
    assert block is not None
    assert "self_state carried below" not in block
    assert "user asked: go" in block

    # Personal alone is not enough — a lone pointer must never be emitted.
    surface_path.write_text("# SURFACE\n\n## Personal\nI am alone.\n")
    block = mgr.prompt_block()
    assert block is not None
    assert "self_state carried below" not in block
    assert "I am alone." in block

    # Nothing to render at all.
    surface_path.write_text("# SURFACE\n\n## Notes\nnothing relevant\n")
    assert mgr.prompt_block() is None


def test_prompt_block_after_waking_uses_surface(tmp_path: Path) -> None:
    p = _make_plugin(tmp_path)
    chat_dir = tmp_path / "chat-1"
    chat_dir.mkdir()
    (chat_dir / "chat_self_state.md").write_text("I am resumed.")
    (chat_dir / "chat_body_state.json").write_text('{"felt_warmth": 0.6, "felt_summary": "mild"}')
    (chat_dir / "chat_working_memory.json").write_text('{"intent": "continue"}')
    (chat_dir / "chat_TASKS.md").write_text("")
    (chat_dir / "chat_wake_state.json").write_text("{}")

    p.before_session_archive(
        SessionArchiveContext(
            chat_id="chat-1",
            old_record=SessionRecord(
                chat_id="chat-1",
                session_number=1,
                session_id="s1",
                model="m1",
                persona="aurelia",
                cwd="/tmp",
                created_at=0.0,
                updated_at=1.0,
                turn_number=1,
            ),
        )
    )
    p.on_waking(_waking_context())

    block = p.prompt_block()
    assert block is not None
    assert "I am resumed" in block
    assert "Body: mild" in block
