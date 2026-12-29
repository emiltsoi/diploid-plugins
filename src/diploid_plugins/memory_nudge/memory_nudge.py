"""Memory-nudge plugin: wake the seat to self-prune over-budget memory files."""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

from diploid_agent._compat import safe_dir_name
from diploid_agent.config import PluginConfig
from diploid_agent.models import WakeEvent
from diploid_agent.plugins.base import StatePlugin, TurnInfo
from diploid_agent.plugins.contexts import MemoryTransitionContext
from diploid_agent.runtime.plugin_runtime import PluginRuntime

logger = logging.getLogger(__name__)

_REASON = "memory_nudge"
_RETRY_AFTER_SECONDS = 60.0
_CHAT_MEMORY_FILENAME = "chat_MEMORY.md"
_KINDS = ("chat", "persona")
_LABELS = {"chat": "Chat", "persona": "Persona"}
_NUDGE_PREFIX = "[harness nudge: memory over budget — "

# The template body only; the kind-marked prefix is prepended in _arm so
# template edits cannot break nudge-turn recognition (see _check_kind).
_DEFAULT_PROMPT_TEMPLATE = (
    "{label} memory at {path} is {total} characters, over the {cap} budget — "
    "older content is being saved but not loaded into context.\n\n"
    "Please read the file and prune it now: compress or drop stale sections, "
    "preserve /promoted facts and open items, and keep a one-line changelog. "
    "Target ≤ {cap} characters. If it cannot be brought under budget, say so — "
    "I will flag it to the operator."
)


def _join_notices(*parts: str | None) -> str | None:
    """Concatenate non-empty notice strings with a blank line between them."""
    joined = "\n\n".join(p for p in parts if p)
    return joined or None


def _nudge_marker(kind: str) -> str:
    """Stable kind-marked prefix that identifies a turn as an executing nudge."""
    return f"{_NUDGE_PREFIX}{kind}]"


class MemoryNudgePlugin(StatePlugin):
    """Enqueue silent self-prune wakes while a memory file exceeds its cap."""

    def __init__(
        self,
        config: PluginConfig,
        chat_id: str,
        sessions_root: Path,
        runtime: PluginRuntime | None = None,
    ) -> None:
        super().__init__(config, chat_id, sessions_root, runtime=runtime)
        self._state = self._load_state()
        cfg = self.config.config or {}
        self._enabled = bool(cfg.get("enabled", False))
        self._check_chat = bool(cfg.get("check_chat", True))
        self._check_persona = bool(cfg.get("check_persona", True))
        self._cooldown_seconds = float(cfg.get("cooldown_seconds", 1800.0))
        self._max_attempts = int(cfg.get("max_attempts", 3))
        self._escalate_to_operator = bool(cfg.get("escalate_to_operator", True))
        self._escalation_cooldown_seconds = float(cfg.get("escalation_cooldown_seconds", 86400.0))
        self._prompt_template = str(cfg.get("prompt_template", _DEFAULT_PROMPT_TEMPLATE))
        if self._enabled and self._runtime is not None:
            timer = getattr(self._runtime.config.harness, "timer", None)
            if timer is not None and not getattr(timer, "enabled", True):
                logger.warning(
                    "memory_nudge enabled for %s but harness.timer.enabled is "
                    "false; queued nudges will never fire",
                    self.chat_id,
                )

    def _load_state(self) -> dict[str, Any]:
        path = self.state_path()
        if path is None or not path.exists():
            return {}
        try:
            return json.loads(path.read_text())
        except (json.JSONDecodeError, OSError):
            return {}

    def _save_state(self) -> None:
        path = self.state_path()
        if path is None:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self._state, indent=2, default=str))

    def _kind_state(self, kind: str) -> dict[str, Any]:
        return self._state.setdefault(kind, {})

    def _kind_enabled(self, kind: str) -> bool:
        return self._check_chat if kind == "chat" else self._check_persona

    def _cap(self, kind: str) -> int:
        memory = self._runtime.config.harness.memory
        if kind == "chat":
            return int(memory.max_chat_memory_chars)
        return int(memory.max_persona_memory_chars)

    def _memory_path(self, kind: str) -> Path:
        if kind == "chat":
            root = Path(self._runtime.sessions_root)
            return root / safe_dir_name(self.chat_id) / _CHAT_MEMORY_FILENAME
        persona = self._runtime.config.persona
        return Path(persona.profile_root) / persona.memory_filename

    def _pending_nudges(self, kind: str) -> list[WakeEvent]:
        if not self._runtime:
            return []
        return [
            event
            for event in self._runtime.wake_queue.pending(chat_id=self.chat_id)
            if event.reason == _REASON and event.payload.get("kind") == kind
        ]

    def after_turn(self, turn: TurnInfo) -> None:
        if not self._enabled or self._runtime is None:
            return
        for kind in _KINDS:
            if not self._kind_enabled(kind):
                continue
            try:
                self._check_kind(kind, turn)
            except Exception:
                logger.exception("memory_nudge %s check failed for %s", kind, self.chat_id)

    def _check_kind(self, kind: str, turn: TurnInfo) -> None:
        cap = self._cap(kind)
        if cap <= 0:
            return
        path = self._memory_path(kind)
        total = len(path.read_text(encoding="utf-8")) if path.exists() else 0
        st = self._kind_state(kind)
        now = time.time()
        is_nudge_turn = turn.user_message.startswith(_nudge_marker(kind))

        if total <= cap:
            # Back under budget: reset the attempt/escalation latch.
            if st:
                self._state.pop(kind, None)
                self._save_state()
            return

        if st.get("last_seen_total") != total:
            st["last_seen_total"] = total
            self._save_state()

        # Dedup: on a nudge turn the executing row is still leased in the
        # queue (lifecycle completes it only after wake() returns), so
        # tolerate exactly that one row; any other pending row still blocks.
        if len(self._pending_nudges(kind)) > (1 if is_nudge_turn else 0):
            return

        attempts = int(st.get("attempts", 0))
        if attempts >= self._max_attempts:
            self._escalate(kind, path, total, cap, attempts, turn, st, now)
            return

        if is_nudge_turn:
            # Chain the next attempt; the cooldown spaces retries, so the arm
            # is scheduled FOR now + cooldown rather than refused.
            self._arm(kind, path, total, cap, st, now, delay=self._cooldown_seconds)
            return

        last_nudge_at = float(st.get("last_nudge_at", 0.0))
        if now - last_nudge_at < self._cooldown_seconds:
            return

        self._arm(kind, path, total, cap, st, now, delay=0.0)

    def _arm(
        self,
        kind: str,
        path: Path,
        total: int,
        cap: int,
        st: dict[str, Any],
        now: float,
        delay: float,
    ) -> None:
        label = _LABELS.get(kind, kind.title())
        body = self._prompt_template.format(path=path, total=total, cap=cap, kind=kind, label=label)
        event = WakeEvent(
            id="",
            chat_id=self.chat_id,
            reason=_REASON,
            priority=1,
            scheduled_at=now + delay,
            payload={
                "user_message": f"{_nudge_marker(kind)}\n\n{body}",
                "kind": kind,
                "retry_after": _RETRY_AFTER_SECONDS,
                "notify": True,
            },
            silent=True,
            created_at=now,
            ready=True,
        )
        self._runtime.wake_queue.enqueue(event)
        st["attempts"] = int(st.get("attempts", 0)) + 1
        st["last_nudge_at"] = now
        st["last_seen_total"] = total
        self._save_state()
        logger.info(
            "memory_nudge armed for %s kind=%s in %.0fs (%d/%d over %d/%d chars)",
            self.chat_id,
            kind,
            delay,
            st["attempts"],
            self._max_attempts,
            total,
            cap,
        )

    def _escalate(
        self,
        kind: str,
        path: Path,
        total: int,
        cap: int,
        attempts: int,
        turn: TurnInfo,
        st: dict[str, Any],
        now: float,
    ) -> None:
        if not self._escalate_to_operator:
            return
        last_escalated_at = float(st.get("last_escalated_at", 0.0))
        if st.get("escalated") and now - last_escalated_at < self._escalation_cooldown_seconds:
            return
        label = _LABELS.get(kind, kind.title())
        turn.notice = _join_notices(
            turn.notice,
            f"{label} memory still over budget after {attempts} self-prune nudges "
            f"({total}/{cap} characters); the seat did not bring it under. "
            f"Manual prune needed — {path}.",
        )
        st["escalated"] = True
        st["last_escalated_at"] = now
        self._save_state()
        logger.info("memory_nudge escalated for %s kind=%s", self.chat_id, kind)

    def _on_transition(
        self, context: MemoryTransitionContext, kind: str
    ) -> MemoryTransitionContext:
        if not self._enabled or not self._kind_enabled(kind):
            return context
        armed = bool(self._pending_nudges(kind))
        armable = (
            context.total > context.cap
            and int(self._kind_state(kind).get("attempts", 0)) < self._max_attempts
        )
        if not (armed or armable):
            return context
        context.suppress_default = True
        label = _LABELS.get(kind, kind.title())
        context.notice = (
            f"{label} memory is over budget ({context.total}/{context.cap} "
            "characters); a self-prune nudge will fire at turn end."
        )
        return context

    def on_chat_memory_transition(
        self, context: MemoryTransitionContext
    ) -> MemoryTransitionContext:
        return self._on_transition(context, "chat")

    def on_persona_memory_transition(
        self, context: MemoryTransitionContext
    ) -> MemoryTransitionContext:
        # Dormant in current core: _check_persona_memory_transition has no
        # call sites in diploid-agent, so this hook never fires today. It is
        # implemented anyway and activates if core wires the call site;
        # persona nudges do not depend on it (the level check reads the
        # persona file directly).
        return self._on_transition(context, "persona")
