# Changelog

## 0.1.5 — 2026-12-30

- **harness**: new `skills_index` MCP tool — returns the full untruncated
  skills catalog (name, enabled state, description, triggers) via
  `GET /skills/index/{chat_id}`; the read-more surface for the bounded
  compact skills index in diploid-agent 0.6.23.

## 0.1.4 — 2026-12-30

- **bridge**: new `self_state_pointer` config option (default off). When
  enabled, the injected prompt block emits a pointer to self-state instead of
  duplicating the Personal / Next-self content, deduplicating context on
  injection.
- **body**: new `body_spec_mode` config option (`every-turn` default).
  `first-prompt` emits the body spec once per plugin lifetime; `never` emits
  state only.
