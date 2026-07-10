# pi-omplike-advisor

A persistent advisor extension for pi: a second model reviews the main agent's work each turn and injects concise advice inline.

## Advisor Extension

The core extension file is [[extensions/advisor.ts]]. It exports a default factory function that registers event hooks, the `/advisor` slash command, and an advisory message renderer.

## Advisor State (on/off)

State is per-session: each session has its own on/off file under `~/.pi/agent/advisor/` (same layout as trace files). Enabled by default; `/advisor off` affects only the current session.

[[extensions/advisor.ts#resolveStateFileFromSession]] derives the per-session path from the session JSONL file. [[extensions/advisor.ts#loadEnabled]] reads the JSON file; returns `true` if absent or no session context. [[extensions/advisor.ts#saveEnabled]] writes `{ enabled }` to the per-session file.

The `enabled` closure variable is set to `true` at registration and overridden at `session_start` from the per-session file. When a per-session file doesn't exist yet, a one-time migration checks the legacy global `~/.pi/agent/.advisor-state.json` — if it says `enabled: false`, that state is inherited into the new per-session file so existing opt-outs are preserved. The legacy file (`LEGACY_STATE_FILE`) is only read for migration, never written.

`_sessionFile` is a module-level var set at `session_start` (and refreshed in `resetAdvisorState`) so `/advisor on|off` can persist to the correct per-session path. Sessions without a `sessionManager` default to enabled and can toggle in-memory only (no persistence).

## Delivery Model

Advice is emitted at three severities with different delivery semantics.

- **nit** — delivered immediately via `steer` + `triggerTurn`, tagged as raised about an earlier step.
- **concern / blocker** — always held on first emission, never steered immediately. Reconfirmed on the next review; survivors delivered by the catch-up block.

When advice is delivered on a terminal (stop) turn, steering it back wakes the agent for a follow-up turn. [[extensions/advisor.ts#formatAdvisoryContent]] appends `finalAnswer` guidance telling the agent to respond with a fresh, self-contained final answer rather than a terse follow-up. The extension tracks `currentTurnTerminal` each `turn_end`, applying it to both the nit path (`deliverAdvice`) and the held-survivor path (`deliverHeld`).

### Terminal-flag race fix

Fixed a race where late nit callbacks read stale `currentTurnTerminal` because the flag was set after an async gap. The fix moves the assignment before the await and clears it on new user turns.

## AdviseTool

The `advise` tool lives only on the advisor agent. Dedupes by normalized note text and severity rank.

[[extensions/advisor.ts#AdviseTool]] — class with `execute()` method.
- Accepts optional `onTrace` callback for tracing `advise` events (deduped, held, delivered).

## AdvisorRuntime

Drives the advisor agent off primary turn deltas, serialized via `#busy`. Self-compacts when context fills.

[[extensions/advisor.ts#AdvisorRuntime]] — class.
- Accepts optional `onTrace` callback for tracing `review`, `hold`, and `compact` events.

## Catch-up Block

`runTurnBlock()` stalls the primary's next step while the advisor catches up. Accepts optional `trace` callback for `block` events.

[[extensions/advisor.ts#runTurnBlock]] — exported function, testable in isolation.
- Passes `terminal` flag through to `deliverHeld` on both the settled and timeout (best-effort) paths, enabling `finalAnswer` guidance when waking a stopped agent.

## Tracing with ADVISOR_TRACE

Per-session JSONL audit trail — opt-in via env vars or `modes.json`, co-located with the session file, no new dependencies.

Activation (in priority order — env vars override file config):
1. `ADVISOR_TRACE=1` / `ADVISOR_TRACE_FILE=/abs/path` (env var)
2. `modes.json` → `modes.advisor.trace` / `modes.advisor.traceFile` (file)

Example `~/.pi/agent/modes.json`:
```json
{
  "modes": {
    "advisor": {
      "provider": "openai-codex",
      "modelId": "gpt-5.5",
      "thinkingLevel": "xhigh",
      "trace": true,
      "traceFile": "/custom/path/advisor-trace.jsonl"
    }
  }
}
```

`traceFile` is optional — when omitted, the trace is co-located with the session file.

The trace file lives under `~/.pi/agent/advisor/`, mirroring the sessions directory structure so it never collides with pi's session discovery:
```
~/.pi/agent/advisor/<project>/<session>.advisor-trace.jsonl
```

### Trace Event Types

Seven typed event types, each a self-contained JSONL line with common envelope `{ ts, seq, advisorModel, type, ...payload }`.

| Type | When emitted | Key fields |
|------|-------------|------------|
| `review` | Each `#drain()` batch completion | outcome, turnsInBatch, heldBefore, heldAfter, stopReason, usage, response (visible text + tool calls; thinking omitted) |
| `advise` | Each `AdviseTool.execute()` call | severity, note, deduped, held |
| `deliver` | Each note steered into primary | severity, note, channel, droppedReason |
| `hold` | Each `runtime.hold()` call | severity, note, escalated |
| `block` | Each `runTurnBlock()` invocation | terminal, hadHeld, result, deliveredCount |
| `compact` | Each advisor self-compaction | trigger (proactive/reactive), ctxPctBefore |
| `session` | Lifecycle (built/reset/dispose) | event, cwd, model |

### Trace Infrastructure

Module-level helpers that power the tracing system. Config is merged from env vars and `modes.json`.

- `loadAdvisorTraceConfig(cwd)` — reads `modes.json` → `modes.advisor.trace` / `modes.advisor.traceFile`; env vars take precedence.
- `loadModeSpecSync(cwd, modeName)` — synchronous variant of `loadModeSpec` for trace config.
- `trace(payload)` — module-level helper; no-op when disabled, try/catch swallowed.
- `resolveTraceFileFromSession(sessionFile)` — derives trace path under `~/.pi/agent/advisor/` mirroring the sessions directory structure. Falls back to co-location if the session file is outside the sessions dir.
- `_traceFile` — module-level var; set from `ctx.sessionManager.getSessionFile()` in `session_start`.
- `AdvisorRuntime.#usageSnapshot()` — serializable usage snapshot for review events.

## /advisor log Command

Slash command that opens a scrollable TUI overlay showing the trace for the current session.

- `AdvisorLogOverlay` class — renders JSONL events with ANSI color by type/severity.
- `showAdvisorLog(logFile, ctx)` — async entry point; calls `ctx.ui.custom()`.
- Color coding: `review:ok` green, `review:failed` red, nit cyan, concern yellow, blocker red, compact magenta.
- Note text shows `note:` label only on the first wrapped line; continuation lines are indented to the same width.
- Requires `ADVISOR_TRACE=1` and the session to have produced at least one event.
- Navigation: ↑↓/jk move by event (jump to first line of next/previous event), PgUp/PgDn, Home/End, `r` refresh, Esc close.
- **Cursor + detail view**: `▶` marks the focused line. Enter opens a detail overlay showing the model's visible response (text + tool calls) for `review` events, or a pretty-printed JSON dump for other event types. Thinking content is omitted (internal reasoning, can be huge). Esc returns to the list. Detail view supports ↑↓/jk/PgUp/PgDn/Home/End scrolling.

## Configuration

The advisor model, system prompt, and project-level guidance can all be overridden without modifying the extension source.

### Advisor Model

Defaults to `openrouter/z-ai/glm-5.2`. Override via `modes.json` `"advisor"` entry.

### System Prompt

Bundled default in `DEFAULT_ADVISOR_SYSTEM_PROMPT`. Override with `~/.pi/agent/system-prompts/advisor.md`.

### Project Guidance

`WATCHDOG.md` in cwd is appended to the advisor's system prompt.

## Environment Variables

All env vars are read once at module load. Trace can also be configured via `modes.json` (see [[lat.md/lat#pi-omplike-advisor#Tracing with ADVISOR_TRACE]]).

| Variable | Default | Purpose |
|----------|---------|---------|
| `ADVISOR_DEBUG` | off | Verbose stderr logging |
| `ADVISOR_COMPACT_AT` | 80 | % of context window at which advisor self-compacts (50–95) |
| `ADVISOR_NO_REVIEW` | off | Skip live model review (used by test harness) |
| `ADVISOR_TRACE` | off | Enable per-session JSONL tracing |
| `ADVISOR_TRACE_FILE` | — | Override trace file path |
| `ADVISOR_TRACE_LEVEL` | 1 | Reserved; 2 = extended fields |

## Tracker

Metadata files managed by automation. See [[last-commit]] for the last reviewed commit.

- [[last-commit]] — commit coverage tracking managed by the documentator.
