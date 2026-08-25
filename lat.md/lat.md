# pi-omplike-advisor

A persistent advisor extension for pi: a second model reviews the main agent's work each turn and injects concise advice inline.

## Advisor Extension

The core extension file is [[extensions/advisor.ts]]. It exports a default factory function that registers event hooks, the `/advisor` slash command, and an advisory message renderer.

## Advisor State (on/off)

State is per-session: each session has its own on/off file under `~/.pi/agent/advisor/` (same layout as trace files). **Disabled by default** (since 2026-08-23); `/advisor on|off` affects only the current session.

[[extensions/advisor.ts#resolveStateFileFromSession]] derives the per-session path from the session JSONL file. [[extensions/advisor.ts#loadEnabled]] reads the JSON file; opt-in — returns `false` if absent or no session context. [[extensions/advisor.ts#saveEnabled]] writes `{ enabled }` to the per-session file (only ever the manual bit).

Two ownership bits feed the single `enabled` gate every guard reads, derived via `recomputeEnabled()`: `manualEnabled` (persisted per session, owned by `/advisor on|off`) and `autoDrainActive` (in-memory only, owned by `/adv` — see [[lat#pi-omplike-advisor#/adv Activation]]). `/advisor on|off` prevails over an open window: `on` clears the window so the drain check can never switch a manual-on back off; `off` kills the window (and any unconsumed pending activation) immediately.

`_sessionFile` is a module-level var set at `session_start` (and refreshed in `resetAdvisorState`) so `/advisor on|off` can persist to the correct per-session path. Sessions without a `sessionManager` default to disabled and can toggle in-memory only (no persistence).

Reload edge: a plain `/reload` does not re-run `resetAdvisorState`, so a persisted `{enabled:true}` is not re-read until the next new/resume/fork — the advisor shows OFF after `/reload` even for opted-in sessions. Workaround: `/advisor on` again.

## /adv Activation

The user-level `/adv <prompt>` command (`~/.pi/agent/extensions/nal.ts`) turns the advisor on semi-persistently by emitting `activate:adv` (or `activate:full`) on the shared `pi.events` bus.

The activator extension emits the payload-free channel, then re-sends the prompt as a follow-up user message — only from an idle agent with an empty queue (mid-run and queued-input activations are rejected with a warning, because a mid-run follow-up folds into the active run without firing `before_agent_start` and the flag would bind to the wrong turn). advisor.ts listens and sets `advEnablePending` — a two-phase enable consumed at the NEXT `before_agent_start` (BEFORE the `!enabled` check), which sets `autoDrainActive = true` and recomputes `enabled`. Never set synchronously in the command path: a mid-stream `/adv` must not retroactively review the in-flight turn. Consumption is unconditional (every prompt), so a pending enable can never dangle or leak.

The window closes by auto-drain, placed in `turn_end` AFTER `runTurnBlock` (never in `flushSettledAdvice`): only when `terminal && autoDrainActive && rt.idle && !rt.hasHeld && lastSettleOutcome === "ok"`. The outcome clause matters: a FAILED batch (3 review errors) is dropped without requeue, leaving the queue empty — idle, nothing held — but failure is not a drain, so `lastSettleOutcome` (set by `flushSettledAdvice`, which fires as `onSettled`, before its own early return) must be `"ok"` for the gate to fire. On success `takeAllAdvice()` has drained the queue; on timeout `rt.idle` is false. The placement is race-free: `turnState` is set synchronously before the `ensureRuntime`/`push` awaits, so a batch settling mid-await can't trick a global flush path into seeing a stale "terminal". Early returns between `push` and `runTurnBlock` (handoff, pending input) skip the drain deliberately — those boundaries are not real.

Transient windows never survive a transcript replacement: `resetAdvisorState` clears `autoDrainActive` and `advEnablePending` unconditionally (the handoff path calls it with no ctx). `/advisor on|off` prevails — see [[lat#pi-omplike-advisor#Advisor State (on/off)]]. Inert without the activator extension **on the bus path**: the listener never fires and no `activate:*` arrives — but the advisor can still be enabled by env-based child activation (below), which sets `manualEnabled` directly. Subagents are separate processes and are NOT activated from the parent over the event bus. The activator extension's own docs live in the user-level lat.md (`~/.pi/lat.md/extensions/nal-extension.md`).

### Env-based child activation

A child subagent session enables the advisor **persistently** via env instead of the bus: a parent launching with `activate: "adv"` (or `"full"`) spawns the child with `PI_ACTIVATE_ADV=1`.

advisor.ts reads the var at the top of `before_agent_start` and applies the exact `/advisor on` sequence: `manualEnabled = true`, `saveEnabled(true)` against the current session file, transient `autoDrainActive`/`advEnablePending` cleared, `recomputeEnabled()`. It is NOT the auto-drain window — the drain gate requires `autoDrainActive`, so it can never switch an env-enabled advisor off. The var is deleted one-shot. Persisted per session file: resuming the child keeps the advisor on, and `/advisor off` (issued inside the child) is the only escape — persisted likewise. Non-propagation is enforced at spawn by pi-subagents (shell `unset` prefix for interactive, env strip in `getSubagentChildProcessEnv` for background), so a grandchild never inherits the flag even if this handler never runs; the in-handler `delete` is the secondary layer. If advisor is not in the child's extension list the var goes unread — silent no-op, no leak.

## Delivery Model

Advice is emitted at three severities with different delivery semantics.

- **nit** — delivered immediately via `steer` + `triggerTurn`, tagged as raised about an earlier step.
- **concern / blocker** — always held on first emission, never steered immediately. Reconfirmed on the next review; survivors delivered by the catch-up block.

When advice is delivered on a terminal (stop) turn, steering it back wakes the agent for a follow-up turn. [[extensions/advisor.ts#formatAdvisoryContent]] appends `finalAnswer` guidance telling the agent to respond with a fresh, self-contained final answer rather than a terse follow-up. The extension tracks `turnState` each `turn_end` (`ended-terminal` vs `ended-nonterminal`), applying it to both the nit path (`deliverAdvice`) and the held-survivor path (`deliverHeld`).

### Pending-input inhibition

Before steering advice in, the delivery layer consults `ctx.hasPendingMessages()` (steering + follow-up queues). Pending input means the loop continues after `turn_end`: the turn is not terminal and advice would land as noise behind that input.

The pending input may be typed by the user or steered by an extension/transport such as matrix-bridge — the probe is a conservative inhibition, not proof of human authorship. It cannot self-inhibit: advisory custom messages go straight to `agent.steer()` and never enter the session queues.

When detected: the nit flush is skipped, held survivors are requeued via `requeueAdvice` (not marked reconfirmed), the catch-up block is skipped entirely, and the `consecutiveBlocks` backoff streak resets (the turn did not block). The probe is refreshed each `turn_end` and stored in the factory closure so late settle callbacks (no ctx) consult the same value; checks happen as late as possible (`flushNits`, `deliverHeld`) to catch input queued during a block-until-settled. The next boundary's delta carries the pending input, so reconfirmation sees the user's correction.

Regression coverage: `advisor.test.mjs` layer 1c drives the real factory (mock `pi` surface) with a stub `hasPendingMessages` ctx. Tests seed the shared queue through the factory's per-instance return value `getRuntimeForTest()` — `deliverAdvice` rejects seeds into an idle runtime by design (`acceptingAdvice` is false until the first review), so tests use `requeueAdvice`. A per-instance seam is required because a module-level one crosses instances when several factories coexist.

### Terminal-flag race fix

Fixed a race where late nit callbacks read stale terminality (the `turnState` flag) because the assignment happened after an async gap. The fix moves the assignment before the await and resets it on new user turns.

## AdviseTool

The `advise` tool lives only on the advisor agent. Dedupes by normalized note text and severity rank.

[[extensions/advisor.ts#AdviseTool]] — class with `execute()` method.
- Accepts optional `onTrace` callback for tracing `advise` events (deduped, held, delivered).

## AdvisorRuntime

Drives the advisor agent off primary turn deltas, serialized via `#busy`. Self-compacts when context fills.

[[extensions/advisor.ts#AdvisorRuntime]] — class.
- Accepts optional `onTrace` callback for tracing `review`, `hold`, and `compact` events.

## Catch-up Block

`runTurnBlock()` stalls the primary's next step while the advisor catches up. Accepts optional `trace` callback for `block` events. Skipped entirely when pending input is detected at `turn_end` — see [[lat#pi-omplike-advisor#Delivery Model#Pending-input inhibition]].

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

## Statusbar Cost Display

The advisor renders live per-session cost in the terminal footer via `ui.setStatus`. The value updates at every turn boundary (catch-up block entry and exit) and at session lifecycle events (start, compact, shutdown).

[[extensions/advisor.ts#STATUS_KEY]] — the status key (`q-advisor`). pi sorts extension statuses alphabetically by key; `q` places the advisor segment after `permissions`/`provider-system-prompt` but before `sub-bar`, yielding a middle position with a leading `│` divider drawn by the status text itself (no trailing bar, to avoid doubling with the sub-bar's own leading divider).

updateStatus — closure that writes `│ Advisor: $N` using `runtime.usage.cost`. Clears the slot when the advisor is off or torn down. Refreshed at: `turn_end` block entry/exit, `session_compact`, `session_start` (new/resume/fork), and `session_shutdown`.

## Structured Content Blocks

`formatTurnDelta` returns `TextContent[]` instead of a pre-escaped markdown string, preserving real newlines in multiline tool arguments so the advisor receives verbatim content.

Previously, `JSON.stringify`-ing a bash heredoc or multiline write body escaped every genuine newline into the literal 2-character sequence `\n`, breaking the advisor's parser.

[[extensions/advisor.ts#renderToolArgs]] renders tool-call arguments verbatim: strings ride as-is with real newlines, the `edits` array shows raw oldText/newText blocks for failed edits, and other values fall back to `safeJson`. Successful edits are still suppressed in favor of the result diff.

[[extensions/advisor.ts#formatTurnDelta]] — exported, returns `TextContent[]`. `buildReviewMessages` assembles a batch of user messages (one per primary turn delta) passed to `agent.prompt(messages)`, keeping each block distinct on the wire.

## Tracker

Metadata files managed by automation. See [[last-commit]] for the last reviewed commit.

- [[last-commit]] — commit coverage tracking managed by the documentator.
