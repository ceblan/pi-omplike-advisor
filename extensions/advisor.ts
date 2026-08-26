/**
 * /advisor — a persistent second model that reviews the main agent's work each
 * turn and injects concise advice inline. Port of oh-my-pi's advisor onto
 * upstream pi's extension API.
 *
 * Off by default. Enable persistently with `/advisor on` (saved per session),
 * or for one task with `/adv <prompt>` (semi-persistent: stays on until the
 * advisor queue drains, then auto-off). `/advisor off` prevails over either.
 * The advisor model defaults to
 * openrouter/z-ai/glm-5.2 (override via an "advisor" entry in modes.json).
 *
 * Delivery model. Every advise() call enters one shared queue; only primary turn
 * boundaries or advisor-review completion flush it. Nothing is a hard interrupt:
 * upstream pi's extension surface delivers via `steer` (the message folds in at
 * the agent's next-step boundary; `triggerTurn` additionally wakes an idle agent). We never call
 * `abort()`. So:
 *
 *   nit      → tagged as raised about an earlier step. If observed while an
 *              assistant turn is running, delivery waits for turn_end because
 *              Pi would not insert its steer before then anyway: non-terminal
 *              turns flush it before the next step, while terminal turns route
 *              it through final-review reconfirmation. Thus obsolete lagging
 *              nits are dropped and survivors delivered after a final answer
 *              carry the self-contained-restatement directive. Deferral can
 *              place intervening user/extension steers before the advisory;
 *              correctness of terminal classification takes precedence over
 *              preserving callback-time queue order.
 *              The terminal best-effort path ships only concerns/blockers (an
 *              unconfirmed nit is what holding was meant to keep away).
 *   concern  → ALWAYS held, never steered on first emission.
 *   blocker  → ALWAYS held, never steered on first emission.
 *
 * Why always-hold for high severity: the advisor reviews turn N asynchronously
 * (seconds), so by the time any advice could land the primary has almost always
 * done follow-up work — the advice is stale. Instead we hold it and let the next
 * review reconfirm it (held notes ride a reconfirm preamble; the advisor re-
 * raises survivors, stays silent on the resolved ones).
 *
 * Catch-up block: while a high-severity note is held — or whenever a turn is
 * about to idle — we stall the primary's next step (by awaiting in the `turn_end`
 * hook, which the agent loop awaits) so the advisor can catch up. The wait backs
 * off 15s→30s→60s… capped at 120s, is Escape-abortable, and shows a notice. Once
 * the advisor settles, surviving held notes are steered in against the now-unraced
 * state. This is a deliberate throttle (omp's syncBacklog idea).
 *
 * Pending-input inhibition: before steering anything in, the boundary checks
 * `ctx.hasPendingMessages()` (session steering + follow-up queues). Queued input
 * — typed by the user or steered by an extension/transport — means the loop
 * continues right after our handler, so a "terminal" turn is not terminal and any
 * advisory would land as noise immediately behind that input. When detected, the
 * nit flush is skipped, held notes are requeued (never delivered), the catch-up
 * block is skipped entirely, and the backoff streak resets. Advisory custom
 * messages never enter the session queues, so the probe cannot self-inhibit.
 *
 * An optional WATCHDOG.md in the cwd is appended to the advisor's system prompt
 * (advisor-only guidance: review priorities, project traps).
 */

import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";

import { Agent, type AgentToolResult } from "@earendil-works/pi-agent-core";
import type { AssistantMessage, Model, ToolResultMessage, UserMessage } from "@earendil-works/pi-ai";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { convertToLlm, createReadOnlyTools } from "@earendil-works/pi-coding-agent";
import { Container, Text, matchesKey, truncateToWidth, visibleWidth } from "@earendil-works/pi-tui";
import type { TUI } from "@earendil-works/pi-tui";
import { Type } from "typebox";

import { resolveModelAndThinking } from "./lib/mode-utils.js";

// ===========================================================================
// Advisor core — persistent second model that watches the main agent.
//
// Port of oh-my-pi's advisor onto upstream pi's public extension surface. The
// advisor is a long-lived `Agent` with its own model + read-only tools
// (read/grep/find) and one `advise` tool. It is fed the primary transcript one
// turn-delta at a time and may inject concise advice back. It is NOT an
// executor: it cannot edit, run commands, or change session state.
// ===========================================================================

export type AdvisorSeverity = "nit" | "concern" | "blocker";
export interface AdvisorNote {
	note: string;
	severity?: AdvisorSeverity;
}

// ---- advise tool (agent-core tool; lives only on the advisor agent) ----

const adviseSchema = Type.Object({
	note: Type.String({
		description: "One concrete piece of advice for the agent you are watching. Terse, specific, actionable.",
	}),
	severity: Type.Optional(
		Type.Union([Type.Literal("nit"), Type.Literal("concern"), Type.Literal("blocker")], {
			description: "How strongly to weigh this. Omit for a plain nit.",
		}),
	),
});

const SEVERITY_RANK: Record<AdvisorSeverity, number> = { nit: 1, concern: 2, blocker: 3 };
const rankOf = (s: AdvisorSeverity | undefined): number => SEVERITY_RANK[s ?? "nit"];
const dedupeKey = (note: string): string => note.trim().replace(/\s+/g, " ");
/** High severity (concern/blocker) is always held + reconfirmed; nits deliver now. */
export const isHighSeverity = (s: AdvisorSeverity | undefined): boolean => s === "concern" || s === "blocker";

/** Catch-up block backoff: base, 2×, 4×… capped. consecutive=0 → base (15s default). */
export function nextBackoffMs(consecutive: number, baseMs = 15_000, capMs = 120_000): number {
	return Math.min(capMs, baseMs * 2 ** Math.max(0, consecutive));
}

/**
 * A turn is terminal (the agent is about to go idle) when its assistant message
 * issued no tool calls — the agent-loop's inner loop exits unless something is
 * steered in. We block-until-settled on terminal turns so a blocker the advisor
 * raises about the final turn is caught before control returns to the user.
 *
 * Approximation: a turn WITH tool calls can still end the run if a tool returns
 * `terminate` or a stop hook fires; we'd classify that non-terminal. The cost is
 * only a *delay*, not a loss — a held note still rides the next turn's catch-up
 * block; the sole gap is a brand-new blocker raised about such a turn (nothing
 * previously held), which then lands on the next user turn instead of before idle.
 */
export function isTerminalTurn(message: { content?: ReadonlyArray<{ type: string }> } | undefined): boolean {
	return !(message?.content ?? []).some((c) => c.type === "toolCall");
}

/** Structural slice of AdvisorRuntime the catch-up block needs (so it's testable). */
export interface TurnBlockRuntime {
	readonly hasHighPriority: boolean;
	/** Queue non-empty at any severity (nit or high); reported in block traces. */
	readonly hasHeld: boolean;
	takeAllAdvice(): AdvisorNote[];
	requeueAdvice(note: string, severity?: AdvisorSeverity): void;
	waitUntilSettled(timeoutMs: number, signal?: AbortSignal): Promise<"settled" | "timeout" | "aborted" | "failed">;
}

/**
 * The catch-up block, run once per primary `turn_end` (after the delta is pushed).
 * Returns the next `consecutiveBlocks` count for the caller to carry.
 *
 * - Non-terminal turn with nothing held → no block (streak resets to 0).
 * - Otherwise block, racing advisor-settled vs a timeout vs the abort signal:
 *     - terminal → timeout = cap (block until the advisor finishes the last turn).
 *     - mid-run  → timeout = backoff(consecutiveBlocks); on timeout, keep the held
 *                  notes and lengthen the next wait (return consecutiveBlocks+1).
 * - On settle: steer in whatever survived reconfirmation (may be empty), reset streak.
 * - On timeout / failed reconfirm (advisor errored out): non-terminal keeps the
 *   queued advice and lengthens the next wait; terminal delivers concerns/blockers
 *   best-effort (it's the last chance before control returns to the user, and
 *   the stakes justify an unconfirmed delivery) but requeues NITS without marking
 *   them reconfirmed. A successful late review can then prune or confirm them;
 *   after failure, the next primary boundary applies normal nit policy.
 * - On abort (user hit Escape): bail, keep held notes + streak.
 */
// @lat: [[lat#pi-omplike-advisor#Catch-up Block]]
export async function runTurnBlock(opts: {
	terminal: boolean;
	runtime: TurnBlockRuntime;
	consecutiveBlocks: number;
	baseMs?: number;
	capMs?: number;
	signal?: AbortSignal;
	notify: (msg: string) => void;
	deliverHeld: (notes: AdvisorNote[], opts?: { terminal?: boolean }) => void;
	trace?: (payload: Record<string, unknown>) => void;
}): Promise<number> {
	const { terminal, runtime } = opts;
	const baseMs = opts.baseMs ?? 15_000;
	const capMs = opts.capMs ?? 120_000;
	if (!terminal && !runtime.hasHighPriority) return 0;

	const hadHeld = runtime.hasHeld;
	const timeoutMs = terminal ? capMs : nextBackoffMs(opts.consecutiveBlocks, baseMs, capMs);
	opts.notify(
		terminal
			? "advisor: catching up before the turn ends…"
			: `advisor: waiting up to ${Math.round(timeoutMs / 1000)}s to catch up…`,
	);

	const result = await runtime.waitUntilSettled(timeoutMs, opts.signal);
	if (result === "aborted") {
		opts.trace?.({ type: "block", terminal, hadHeld, consecutiveIn: opts.consecutiveBlocks, timeoutMs, result: "aborted", consecutiveOut: opts.consecutiveBlocks, deliveredCount: 0 });
		return opts.consecutiveBlocks; // user bailed; keep held + streak
	}
	if (result === "settled") {
		// Only a successful reconfirmation settles; the advisor has pruned recanted
		// entries, so the shared queue is the confirmed survivor set.
		const held = runtime.takeAllAdvice();
		if (held.length) opts.deliverHeld(held, { terminal });
		opts.trace?.({ type: "block", terminal, hadHeld, consecutiveIn: opts.consecutiveBlocks, timeoutMs, result: "settled", consecutiveOut: 0, deliveredCount: held.length });
		return 0;
	}
	// timeout OR failed (advisor errored 3x and dropped the reconfirm). Either way
	// the held notes are NOT confirmed.
	if (terminal) {
		// Best-effort only for concerns/blockers. Requeue nits WITHOUT marking a
		// reconfirmation; a late successful review may still prune them.
		const held = runtime.takeAllAdvice();
		const high = held.filter((n) => isHighSeverity(n.severity));
		for (const n of held) if (!isHighSeverity(n.severity)) runtime.requeueAdvice(n.note, n.severity);
		if (high.length) {
			opts.deliverHeld(high, { terminal: true });
			opts.notify("advisor didn't reconfirm in time; delivering held advice anyway");
		}
		opts.trace?.({ type: "block", terminal, hadHeld, consecutiveIn: opts.consecutiveBlocks, timeoutMs, result, consecutiveOut: 0, deliveredCount: held.length });
		return 0;
	}
	opts.trace?.({ type: "block", terminal, hadHeld, consecutiveIn: opts.consecutiveBlocks, timeoutMs, result, consecutiveOut: opts.consecutiveBlocks + 1, deliveredCount: 0 });
	return opts.consecutiveBlocks + 1; // mid-run: keep held unconfirmed, lengthen next wait
}

/**
 * Render held advisories as a reconfirm preamble prepended to the next review.
 * Empty string when nothing is held.
 */
export function formatReconfirmPreamble(held: readonly AdvisorNote[]): string {
	if (!held.length) return "";
	const items = held.map((n) => `- [${(n.severity ?? "nit").toUpperCase()}] ${n.note}`).join("\n");
	return [
		"### Held advisories — reconfirm",
		"",
		"You raised these on an earlier step; they were held pending reconfirmation, because by now the agent may have already addressed them. Re-check each against the latest activity below.",
		"For every item that STILL applies, call `advise` again — same severity, or higher if it's gotten worse; never lower it. Say nothing for the rest — silence drops them. Do NOT call `advise` to announce that an item is resolved or that all are cleared; just stay silent.",
		"",
		items,
		"",
		"---",
		"",
	].join("\n");
}

/** Parse the hidden `/advisor test <nit|concern|blocker> <note>` test hook args. */
export function parseAdvisorTestArgs(args: string): { severity: AdvisorSeverity; note: string } | null {
	const m = args.trim().match(/^test\s+(nit|concern|blocker)\s+([\s\S]+)$/i);
	if (!m) return null;
	return { severity: m[1].toLowerCase() as AdvisorSeverity, note: m[2].trim() };
}

/**
 * The advise tool. Dedupes by normalized note text + severity rank: a repeat at
 * the same-or-lower severity is dropped, a real escalation (nit→concern→blocker)
 * passes through. Dedup is recorded only when the note is actually *delivered*
 * (`onAdvice` returns true). Queued or dropped advice returns false and stays
 * unrecorded until its actual boundary delivery.
 */
export class AdviseTool {
	readonly name = "advise";
	readonly label = "Advise";
	readonly description =
		"Send one concrete, ACTIONABLE piece of advice to the agent you are watching. Use sparingly; stay silent when nothing matters. Call it to head off likely-wrong or materially wasteful work. NEVER call it to report status, acknowledge, confirm, summarize, or signal that all is well / resolved / nothing-further-needed — in those cases emit nothing.";
	readonly parameters = adviseSchema as any;
	#delivered = new Map<string, number>();

	// onAdvice returns true if delivered, false if queued or dropped.
	constructor(
		private readonly onAdvice: (note: string, severity?: AdvisorSeverity) => boolean,
		private readonly onTrace?: (payload: Record<string, unknown>) => void,
	) {}

	resetDelivered(): void {
		this.#delivered.clear();
	}

	/**
	 * Record a note as delivered so a later same-or-lower-severity repeat is
	 * deduped. Called by the catch-up block when it steers a held note in (held
	 * notes go through `onAdvice`→false, which intentionally does NOT record, so
	 * the actual delivery point must).
	 */
	markDelivered(note: string, severity?: AdvisorSeverity): void {
		this.#delivered.set(dedupeKey(note), rankOf(severity));
	}

	async execute(_id: string, args: { note: string; severity?: AdvisorSeverity }): Promise<AgentToolResult<unknown>> {
		const key = dedupeKey(args.note);
		const rank = rankOf(args.severity);
		const prev = this.#delivered.get(key) ?? 0;
		if (rank <= prev) {
			this.onTrace?.({ type: "advise", severity: args.severity ?? "nit", note: args.note, deduped: true, held: false });
			return { content: [{ type: "text", text: "Duplicate advice ignored." }], details: { ...args, dropped: true } };
		}
		const delivered = this.onAdvice(args.note, args.severity);
		if (!delivered) {
			// Not recorded: it is queued for a boundary or dropped as stale.
			return { content: [{ type: "text", text: "Queued for boundary delivery (or dropped as stale)." }], details: { ...args, held: true } };
		}
		this.onTrace?.({ type: "advise", severity: args.severity ?? "nit", note: args.note, deduped: false, held: false });
		this.#delivered.set(key, rank);
		return { content: [{ type: "text", text: "Recorded." }], details: { ...args } };
	}
}

// ---- advisory rendering for the primary transcript ----

const ADVISOR_GUIDANCE = "weigh, don't blindly obey";
const escapeXml = (s: string): string => s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");

/**
 * Render notes as the agent-facing message body: one `<advisory>` per note.
 * `stale` adds a `context` attribute noting the advice is about an earlier step
 * (used for nits, which the advisor always raises a little behind the agent).
 * `finalAnswer` appends guidance for advice delivered as a followup to a terminal
 * message: at the moment it is steered in, the primary is stopped having returned
 * a final answer this turn — regardless of which turn generated the note. If the
 * agent acts on it, it should reply with a fresh, self-contained final answer rather
 * than a terse follow-up — so the user reads one complete answer, not a
 * back-and-forth thread it has to stitch together.
 */
// @lat: [[lat#pi-omplike-advisor#Delivery Model]]
export function formatAdvisoryContent(notes: readonly AdvisorNote[], opts?: { stale?: boolean; finalAnswer?: boolean }): string {
	const context = opts?.stale ? ` context="raised about an earlier step"` : "";
	const body = notes
		.map((n) => {
			const sev = n.severity ? ` severity="${n.severity}"` : "";
			return `<advisory${sev}${context} guidance="${ADVISOR_GUIDANCE}">\n${escapeXml(n.note)}\n</advisory>`;
		})
		.join("\n");
	if (!opts?.finalAnswer) return body;
	return `${body}\n\nYou had already returned a final answer to the user this turn. If you act on the advice above, respond with a new, self-contained final answer that fully stands on its own — do NOT write a terse follow-up that assumes the user read your previous message. The user should be able to read your new reply alone and get the complete answer.`;
}

/** Where the primary is in its turn lifecycle. */
export type PrimaryTurnState = "running" | "ended-terminal" | "ended-nonterminal";

// ---- transcript delta formatting (primary turn → markdown for the advisor) ----

// No truncation of the delta. The advisor is a peer reviewer (its own model, its
// own read/grep/find), not a cheap/lightweight pass — nothing in the design says
// otherwise. It must see what the main model saw, verbatim; clipping fields just
// hid the part it needed to verify and bred false "didn't persist"/"garbled"
// advice. (The advisor CAN re-read to verify — system prompt — but that's about
// its actions, not a license to starve its input.)
//
// Input-budget policy (advisor self-compaction): the advisor's context is a pure
// linear accumulation of INDEPENDENT turn deltas — no essential cross-turn state
// lives in the agent's message history (pending advice lives in the shared queue
// and rides the reconfirm preamble, not the transcript). So when the advisor's own context
// approaches the window it self-compacts: #drain clears ONLY the agent's message
// history (#softReset) and replays the current batch into a fresh context. Two
// triggers — PROACTIVE (before prompting, when usage crosses COMPACT_AT_PERCENT)
// and REACTIVE (a review that still comes back stopReason=="length"). The reactive
// path is loop-safe: if the agent was ALREADY fresh and still overflowed, the
// single batch genuinely doesn't fit, so we stop self-compacting and fall through
// to the normal failed-review handling instead of spinning. This replaces the old
// behavior (overflow -> fail review -> retry 3x into the same wall -> give up,
// possibly shipping a stale held note on a terminal turn). Note AdvisorRuntime.reset
// is still separately triggered by the PRIMARY's compaction / history rewrites;
// self-compaction is the advisor managing its OWN budget between those resets.
function textOf(content: Array<{ type: string; text?: string }>): string {
	return content.filter((c) => c.type === "text" && typeof c.text === "string").map((c) => c.text as string).join("");
}

// Render any tool-call argument value as readable text with REAL newlines preserved
// at EVERY depth. We never JSON.stringify content: that escapes every real newline
// into a literal backslash-n (so a heredoc body reaches the advisor as `<<'EOF'\n...`
// — the exact bug that produced a bogus "garbled markdown" advisory), and escaping
// only at the top level merely pushes the bug into nested strings (e.g. edits[].oldText).
// String leaves ride verbatim; containers are walked. Tool args are plain JSON data
// from the model, so there are no cycles or non-serializable leaves to guard against;
// a depth cap is the only (never-hit-in-practice) backstop.
function renderArgValue(v: unknown, indent: string, depth: number): string {
	// Multiline strings ride raw on following lines — NOT re-indented, which would
	// alter the very content (e.g. a heredoc body) the advisor must see verbatim.
	if (typeof v === "string") return v.includes("\n") ? `\n${v}` : ` ${v}`;
	if (v === null || typeof v !== "object") return ` ${String(v)}`;
	if (depth >= 8) return " […]";
	const childIndent = `${indent}  `;
	if (Array.isArray(v)) {
		if (v.length === 0) return " []";
		return v.map((e, i) => `\n${indent}- [${i}]${renderArgValue(e, childIndent, depth + 1)}`).join("");
	}
	const entries = Object.entries(v as Record<string, unknown>);
	if (entries.length === 0) return " {}";
	return entries.map(([k, val]) => `\n${indent}${k}:${renderArgValue(val, childIndent, depth + 1)}`).join("");
}

// @lat: [[lat#pi-omplike-advisor#Structured Content Blocks]]
function renderToolArgs(args: Record<string, unknown> | undefined): string {
	if (!args || typeof args !== "object") return "";
	const entries = Object.entries(args);
	if (entries.length === 0) return "";
	return entries.map(([k, v]) => `${k}:${renderArgValue(v, "  ", 0)}`).join("\n");
}

// @lat: [[lat#pi-omplike-advisor#Structured Content Blocks]]
// Format one primary turn (optionally preceded by the user prompt) as a markdown
// string with REAL newlines throughout (renderToolArgs keeps arg content verbatim).
// The sections are joined with explicit "\n\n" here so the boundary never depends on
// how a provider concatenates content parts — see buildReviewMessages.
export function formatTurnDelta(opts: {
	userPrompt?: string;
	assistant?: AssistantMessage;
	toolResults?: ToolResultMessage[];
}): string {
	const parts: string[] = [];
	if (opts.userPrompt?.trim()) parts.push(`#### User\n\n${opts.userPrompt.trim()}`);

	// Correlate calls → results by toolCallId so an edit's raw args can be suppressed
	// in favor of the result's diff — but ONLY when a SUCCESSFUL diff exists. A failed
	// edit (no diff, or an error result whose diff is untrustworthy) keeps its attempted
	// {oldText,newText} so the advisor can still diagnose the failure. Name-agnostic:
	// any non-error call whose result carries a diff.
	const diffByCallId = new Map<string, string>();
	for (const tr of opts.toolResults ?? []) {
		const id = (tr as { toolCallId?: string }).toolCallId;
		const d = (tr as { details?: { diff?: unknown } }).details?.diff;
		if (id && !tr.isError && typeof d === "string" && d.trim()) diffByCallId.set(id, d);
	}

	const a = opts.assistant;
	if (a) {
		const sub: string[] = [];
		for (const c of a.content) {
			if (c.type === "thinking" && c.thinking?.trim()) {
				sub.push(`<thinking>\n${c.thinking.trim()}\n</thinking>`);
			} else if (c.type === "text" && c.text?.trim()) {
				sub.push(c.text.trim());
			} else if (c.type === "toolCall") {
				// When this call produced a diff (a successful edit), suppress the raw
				// {oldText,newText} args and let the result's -/+ diff carry the change: the
				// args are two unannotated peer blobs and the advisor — reviewing AFTER the
				// edit landed (a fresh read shows the NEW side) — can't tell which is on disk
				// ("didn't persist"). With NO diff (failed edit, non-edit tool) show the args
				// verbatim; for a failed edit they're the only evidence of what was attempted.
				const edits = (c.arguments as { edits?: unknown[] } | undefined)?.edits;
				const hasDiff = diffByCallId.has((c as { id?: string }).id ?? "");
				if (hasDiff && Array.isArray(edits)) {
					const p = (c.arguments as { path?: string }).path ?? "?";
					sub.push(`→ tool \`${c.name}\`(${p}) — ${edits.length} block(s); diff in tool result`);
				} else {
					const argsText = renderToolArgs(c.arguments as Record<string, unknown> | undefined);
					sub.push(argsText ? `→ tool \`${c.name}\`:\n${argsText}` : `→ tool \`${c.name}\``);
				}
			}
		}
		if (sub.length) parts.push(`#### Assistant\n\n${sub.join("\n\n")}`);
	}

	for (const tr of opts.toolResults ?? []) {
		// Prefer the canonical line-numbered unified diff (the same view the human /
		// main model gets, computed by pi's edit-diff) for a SUCCESSFUL result: its -/+
		// markers unambiguously frame removed-vs-current lines, which the flat
		// {oldText,newText} echo lacks. It is also a pinned point-in-time snapshot of
		// THIS turn's change — the advisor's own read returns current (possibly later-
		// edited) disk, so the inline diff is not re-derivable and must ride verbatim.
		// On an ERROR, show the text body instead: the error is the diagnostic, and a
		// diff from a failed edit is untrustworthy (did it apply? partially?).
		const diff = (tr as { details?: { diff?: unknown } }).details?.diff;
		const body =
			!tr.isError && typeof diff === "string" && diff.trim()
				? diff
				: textOf(tr.content as Array<{ type: string; text?: string }>);
		parts.push(`#### Tool result: \`${tr.toolName}\`${tr.isError ? " (error)" : ""}\n\n${body || "(no text output)"}`);
	}
	return parts.join("\n\n");
}

// Assemble a review prompt as a BATCH of user messages: a header/reconfirm turn,
// then one user turn per primary-turn delta. Each message carries exactly ONE text
// block whose internal section separators ("\n\n") are explicit, so nothing depends
// on how a provider joins multiple content parts within a message. Between turns:
// OpenAI-family endpoints (OpenRouter, the default) keep them as distinct turns;
// @lat: [[lat#pi-omplike-advisor#Structured Content Blocks]]
// Anthropic-family folds consecutive user turns into one (\n-joined, per the Messages
// API). Each turn starts with a #### / ### header, so it stays legible either way,
// and arg content rides verbatim (real newlines, no \n-escaping) — the whole point.
export function buildReviewMessages(preamble: string, batch: string[]): UserMessage[] {
	const now = Date.now();
	const messages: UserMessage[] = [
		{ role: "user", content: [{ type: "text", text: `### Session update\n\n${preamble}`.trimEnd() }], timestamp: now },
	];
	for (const delta of batch) {
		if (delta.trim()) messages.push({ role: "user", content: [{ type: "text", text: delta }], timestamp: now });
	}
	return messages;
}

// ---- build the persistent advisor Agent ----

function buildAdvisorAgent(opts: {
	cwd: string;
	model: Model<any>;
	thinkingLevel: string;
	systemPrompt: string;
	modelRegistry: any;
	adviseTool: AdviseTool;
}): Agent {
	const readOnly = createReadOnlyTools(opts.cwd);
	const thinkingLevel = opts.model.reasoning ? (opts.thinkingLevel as any) : ("off" as any);
	return new Agent({
		initialState: {
			systemPrompt: opts.systemPrompt,
			model: opts.model,
			thinkingLevel,
			tools: [opts.adviseTool, ...readOnly] as any,
		},
		convertToLlm,
		// Use the bundled default streamFn (pi-agent-core's own streamSimple); we
		// only supply auth. The `@earendil-works/pi-ai` extension surface does not
		// expose streamSimple, so a custom streamFn is not an option here.
		getApiKey: (provider: string) => opts.modelRegistry.getApiKeyForProvider(provider),
	});
}

// ---- AdvisorRuntime — drives the advisor agent off primary turn deltas ----

/**
 * Feeds the persistent advisor agent one delta per primary turn, serialized so
 * the agent is never prompted while already streaming. On context overflow (or
 * any history rewrite) the caller invokes `reset()`, which clears the advisor's
 * own context so the next delta replays fresh.
 */
export class AdvisorRuntime {
	#pending: string[] = [];
	// The ONE pending-advice queue. Nits, concerns, and blockers all enter here;
	// boundary policy decides which severities can leave and when.
	#advice: AdvisorNote[] = [];
	// Keys re-raised during the in-flight review; drives the post-review prune.
	#reraised: Set<string> | undefined;
	// Outcome of the most recently completed drain batch: "ok" (successful review)
	// or "failed" (errored 3x and dropped). Lets waitUntilSettled distinguish a
	// genuine settle from a give-up, so queued advice isn't delivered as confirmed.
	#lastOutcome: "ok" | "failed" | undefined;
	// Epoch of the in-flight review; advice callbacks are honored only while it still
	// matches #epoch. A reset/dispose bumps #epoch, orphaning a stale review whose
	// late advise() calls would otherwise leak into the moved-on session.
	#reviewEpoch = -1;
	#settleWaiters: Array<{ settle: () => void; cancel: () => void }> = [];
	#busy = false;
	#backlog = 0;
	#failures = 0;
	#epoch = 0;
	// Lifetime input/output/cost from advisor turns already discarded by a
	// self-compaction (#softReset). The agent's message list only holds the CURRENT
	// (post-compaction) context, so without folding these in, /advisor status would
	// undercount lifetime tokens/cost after each self-compaction. A full reset()
	// (primary compaction / new session) zeroes them — that is a fresh accounting.
	#cumInput = 0;
	#cumOutput = 0;
	#cumCost = 0;
	disposed = false;

	// Self-compact when the advisor's own context reaches this % of its window
	// (proactively, before the next review prompt). Below 100 so a fresh replay of
	// the next batch comfortably fits; the reactive stopReason=="length" path is the
	// backstop if a single batch crosses it anyway.
	private readonly compactAtPercent: number;

	constructor(
		private readonly agent: Agent,
		private readonly adviseTool: AdviseTool,
		private readonly retryDelayMs = 1000,
		private readonly onDebug?: (...a: unknown[]) => void,
		compactAtPercent = 80,
		private readonly onSettled?: (outcome: "ok" | "failed") => void,
		private readonly onTrace?: (payload: Record<string, unknown>) => void,
	) {
		this.compactAtPercent = compactAtPercent;
	}

	/**
	 * Self-compaction: clear ONLY the advisor agent's own message history,
	 * preserving pending deltas/advice, backlog, failure count, and settle waiters.
	 * Safe because the agent transcript is a pure linear accumulation of independent
	 * turn deltas — no essential cross-turn state lives there (held
	 * notes ride the reconfirm preamble). Unlike reset(), this does NOT bump the
	 * epoch (the in-flight review is ours, not orphaned) nor drop queued/held work.
	 */
	#softReset(): void {
		// Preserve lifetime token/cost accounting before the about-to-be-cleared
		// messages are gone (see #cumInput/#cumOutput/#cumCost).
		for (const m of this.agent.state.messages) {
			if (m.role === "assistant" && (m as AssistantMessage).usage) {
				const u = (m as AssistantMessage).usage;
				this.#cumInput += u.input ?? 0;
				this.#cumOutput += u.output ?? 0;
				this.#cumCost += u.cost?.total ?? 0;
			}
		}
		try {
			this.agent.abort();
		} catch {}
		try {
			this.agent.reset();
		} catch {}
	}

	get backlog(): number {
		return this.#backlog;
	}

	/** True when no batch is in flight and nothing is queued: the advisor has
	 *  reviewed everything pushed so far ("settled"). */
	get idle(): boolean {
		return !this.#busy && this.#pending.length === 0;
	}

	/** Whether the shared queue contains anything worth blocking a mid-run turn for. */
	get hasHighPriority(): boolean {
		return this.#advice.some((n) => isHighSeverity(n.severity));
	}

	/** Whether the shared queue holds any advice at all (nit or high-severity). */
	get hasHeld(): boolean {
		return this.#advice.length > 0;
	}

	#upsertAdvice(note: string, severity?: AdvisorSeverity): void {
		if (this.disposed) return;
		const key = dedupeKey(note);
		const existing = this.#advice.find((n) => dedupeKey(n.note) === key);
		if (!existing) this.#advice.push({ note, severity });
		else if (rankOf(severity) > rankOf(existing.severity)) existing.severity = severity;
	}

	/** Advisor observation: upsert and count as a genuine reconfirmation. */
	enqueueAdvice(note: string, severity?: AdvisorSeverity): void {
		if (this.disposed) return;
		this.#reraised?.add(dedupeKey(note));
		this.#upsertAdvice(note, severity);
	}

	/** Boundary bookkeeping: put advice back without faking a reconfirmation. */
	requeueAdvice(note: string, severity?: AdvisorSeverity): void {
		this.#upsertAdvice(note, severity);
	}

	/** Drain nits only; concerns/blockers remain queued for reconfirmation. */
	takeNits(): AdvisorNote[] {
		const nits = this.#advice.filter((n) => !isHighSeverity(n.severity));
		this.#advice = this.#advice.filter((n) => isHighSeverity(n.severity));
		return nits;
	}

	/** Drain every queued survivor after successful boundary reconciliation. */
	takeAllAdvice(): AdvisorNote[] {
		return this.#advice.splice(0);
	}

	/** Whether advice from the in-flight review is still valid (not orphaned by a
	 *  reset/dispose). The delivery layer consults this to drop late stale callbacks. */
	get acceptingAdvice(): boolean {
		return !this.disposed && this.#reviewEpoch === this.#epoch;
	}

	/**
	 * Resolve once the advisor has caught up (`idle`), or `timeoutMs` elapses, or
	 * `signal` aborts. Drives the per-turn catch-up block. Resolves "settled"
	 * immediately if already idle/disposed.
	 */
	waitUntilSettled(timeoutMs: number, signal?: AbortSignal): Promise<"settled" | "timeout" | "aborted" | "failed"> {
		if (this.disposed) return Promise.resolve("aborted");
		if (this.idle) return Promise.resolve(this.#lastOutcome === "failed" ? "failed" : "settled");
		return new Promise((resolve) => {
			let done = false;
			let waiter: { settle: () => void; cancel: () => void };
			let timer: ReturnType<typeof setTimeout>;
			const finish = (r: "settled" | "timeout" | "aborted" | "failed") => {
				if (done) return;
				done = true;
				clearTimeout(timer);
				const i = this.#settleWaiters.indexOf(waiter);
				if (i >= 0) this.#settleWaiters.splice(i, 1);
				signal?.removeEventListener("abort", onAbort);
				resolve(r);
			};
			const onAbort = () => finish("aborted");
			waiter = {
				// Fired when the drain reaches idle (a review completed).
				settle: () => {
					if (this.disposed) finish("aborted");
					else if (this.idle) finish(this.#lastOutcome === "failed" ? "failed" : "settled");
				},
				// Fired by reset()/dispose(): resolve immediately rather than waiting for
				// the in-flight prompt to unwind (which could take up to the timeout).
				cancel: () => finish("aborted"),
			};
			timer = setTimeout(() => finish("timeout"), timeoutMs);
			this.#settleWaiters.push(waiter);
			if (signal) {
				if (signal.aborted) finish("aborted");
				else signal.addEventListener("abort", onAbort);
			}
		});
	}

	#notifySettled(): void {
		for (const w of [...this.#settleWaiters]) w.settle();
	}

	/** Resolve all pending waiters as "aborted" (used by reset/dispose). */
	#cancelWaiters(): void {
		for (const w of [...this.#settleWaiters]) w.cancel();
	}

	get usage(): { input: number; output: number; cost: number; contextTokens: number; contextPercent: number | null } {
		let input = this.#cumInput;
		let output = this.#cumOutput;
		let cost = this.#cumCost;
		let contextTokens = 0;
		for (const m of this.agent.state.messages) {
			if (m.role === "assistant" && (m as AssistantMessage).usage) {
				const u = (m as AssistantMessage).usage;
				input += u.input ?? 0;
				output += u.output ?? 0;
				cost += u.cost?.total ?? 0;
				// Latest request's input + cache reads ≈ current advisor context size.
				contextTokens = (u.input ?? 0) + (u.cacheRead ?? 0) + (u.cacheWrite ?? 0);
			}
		}
		const window = (this.agent.state.model as { contextWindow?: number } | undefined)?.contextWindow;
		const contextPercent = window ? Math.round((contextTokens / window) * 100) : null;
		return { input, output, cost, contextTokens, contextPercent };
	}

	/** Serializable usage snapshot for trace events. */
	#usageSnapshot(): Record<string, unknown> {
		const u = this.usage;
		return { input: u.input, output: u.output, cost: u.cost, ctxTok: u.contextTokens, ctxPct: u.contextPercent };
	}

	/** Queue a rendered primary-turn delta (markdown string) for review. */
	push(deltaText: string): void {
		if (this.disposed || !deltaText.trim()) return;
		this.#pending.push(deltaText);
		this.#backlog++;
		void this.#drain();
	}

	/** Re-prime after a history rewrite (compaction / session switch / fork). */
	reset(): void {
		this.#epoch++;
		this.#pending = [];
		this.#advice = [];
		this.#reraised = undefined;
		this.#lastOutcome = undefined;
		this.#backlog = 0;
		this.#failures = 0;
		// Full reset = fresh accounting (unlike #softReset, which preserves these).
		this.#cumInput = this.#cumOutput = this.#cumCost = 0;
		this.adviseTool.resetDelivered();
		try {
			this.agent.abort();
		} catch {}
		try {
			this.agent.reset();
		} catch {}
		this.#cancelWaiters();
	}

	dispose(): void {
		this.disposed = true;
		this.#epoch++;
		this.#pending = [];
		this.#advice = [];
		this.#reraised = undefined;
		this.#lastOutcome = undefined;
		this.#backlog = 0;
		try {
			this.agent.abort();
		} catch {}
		this.#cancelWaiters();
	}

	async #drain(): Promise<void> {
		if (this.#busy) return;
		this.#busy = true;
		try {
			while (!this.disposed && this.#pending.length) {
				const batch = this.#pending.splice(0);
				const turns = batch.length;
				// Rough gauge of how many turns are still unreviewed (status display only).
				this.#backlog = Math.max(0, this.#backlog - turns);
				const epoch = this.#epoch;
				// Re-offer the shared advice queue without removing it. On success, entries
				// not re-raised are resolved and pruned. Snapshot by value so a discarded
				// overflow attempt can restore prior severities without resurrecting entries
				// concurrently drained at a primary turn boundary.
				const offered = this.#advice.map((n) => ({ ...n }));
				const offeredKeys = new Set(offered.map((n) => dedupeKey(n.note)));
				const preamble = formatReconfirmPreamble(offered);
				this.#reraised = new Set();
				this.#reviewEpoch = epoch;
				const messages = buildReviewMessages(preamble, batch);
				const promptChars = messages.reduce(
					(n, m) =>
						n +
						(Array.isArray(m.content)
							? m.content.reduce(
									(k: number, b: { type: string; text?: string }) => k + (b.type === "text" ? (b.text?.length ?? 0) : 0),
									0,
								)
							: 0),
					0,
				);
				// A review "fails" either by throwing OR — the common case — by resolving
				// with an assistant message whose stopReason is "error"/"aborted" (the agent
				// loop records provider failures that way instead of throwing). A failed
				// review must NOT prune queued advice (we'd drop it as if recanted).
				let failed = false;
				// PROACTIVE self-compaction: if our own context has crossed the budget,
				// clear the agent history now so this batch replays into a fresh context
				// (queued advice survives via the reconfirm preamble) instead of marching into
				// an overflow. Skipped when already fresh (nothing to reclaim).
				const pct = this.usage.contextPercent;
				if (pct !== null && pct >= this.compactAtPercent && this.agent.state.messages.length > 0) {
					this.onDebug?.("advisor self-compacting (proactive), ctx=", pct, "% >=", this.compactAtPercent, "%");
					this.onTrace?.({ type: "compact", trigger: "proactive", ctxPctBefore: pct, threshold: this.compactAtPercent });
					this.#softReset();
				}
				let stale = false;
				try {
					// Inner loop: at most ONE reactive self-compaction retry. If the
					// advisor's own context overflows mid-review (stopReason "length"), clear
					// its history and replay THIS batch into a fresh context instead of
					// counting a failure and retrying 3x into the same wall. Loop-safe: a
					// fresh replay that STILL overflows means the single batch genuinely
					// doesn't fit, so it falls through to the failed handling below.
					let last: AssistantMessage | undefined;
					for (let attempt = 0; attempt < 2; attempt++) {
						this.onDebug?.("prompting advisor agent, delta chars=", promptChars, "held=", offered.length);
						await this.agent.prompt(messages);
						if (this.#epoch !== epoch) {
							stale = true;
							break; // reset/dispose during the prompt; batch is stale
						}
						last = this.agent.state.messages[this.agent.state.messages.length - 1] as AssistantMessage;
						if (last?.stopReason === "length" && attempt === 0) {
							this.onDebug?.("advisor context overflow, self-compacting (reactive) and replaying batch fresh");
							this.onTrace?.({ type: "compact", trigger: "reactive", ctxPctBefore: this.usage.contextPercent, threshold: this.compactAtPercent });
							this.#softReset();
							// Roll back attempt-only queue mutations by intersection. Concurrently
							// drained entries stay gone; surviving pre-attempt entries regain severity.
							const before = new Map(offered.map((n) => [dedupeKey(n.note), n]));
							this.#advice = this.#advice.flatMap((current) => {
								const prior = before.get(dedupeKey(current.note));
								return prior ? [{ ...current, severity: prior.severity }] : [];
							});
							this.#reraised = new Set();
							continue;
						}
						break;
					}
					if (stale) {
						this.#reraised = undefined;
						this.onTrace?.({ type: "review", outcome: "stale", turnsInBatch: turns, heldBefore: offered.length, heldAfter: this.#advice.length, stopReason: null, failures: this.#failures, usage: this.#usageSnapshot(), response: last ? extractResponseText(last) : null });
						continue;
					}
					if (last?.stopReason === "error" || last?.stopReason === "aborted" || last?.stopReason === "length") {
						// error/aborted = provider failure (recorded, not thrown); length =
						// truncated review (a fresh replay still didn't fit) — in all three the
						// advisor didn't finish, so don't prune queued advice on its accidental
						// "silence".
						this.onDebug?.("advisor review incomplete, stop=", last?.stopReason, "err=", last?.errorMessage ?? "-");
						failed = true;
					} else {
						// Success: prune offered queue entries the advisor stayed silent on.
						for (const key of offeredKeys) {
							if (!this.#reraised?.has(key)) {
								const i = this.#advice.findIndex((n) => dedupeKey(n.note) === key);
								if (i >= 0) this.#advice.splice(i, 1);
							}
						}
						this.#lastOutcome = "ok";
						this.#failures = 0;
						this.onDebug?.("advisor turn done, stop=", last?.stopReason);
						this.onTrace?.({ type: "review", outcome: "ok", turnsInBatch: turns, heldBefore: offered.length, heldAfter: this.#advice.length, stopReason: last?.stopReason ?? null, failures: 0, usage: this.#usageSnapshot(), response: last ? extractResponseText(last) : null });
					}
					this.#reraised = undefined;
				} catch (e) {
					this.#reraised = undefined;
					this.onDebug?.("advisor prompt threw", String(e));
					// A reset/dispose aborts the in-flight prompt; drop the stale batch.
					// Held notes were never removed, so nothing to restore there.
					if (this.#epoch !== epoch) continue;
					failed = true;
				}
				if (failed) {
					this.#failures++;
					if (this.#failures >= 3) {
						// Gave up reconfirming this batch. Mark failed so waitUntilSettled
						// reports it (don't deliver held notes as if confirmed).
						this.#failures = 0;
						this.#lastOutcome = "failed";
						this.onTrace?.({ type: "review", outcome: "failed", turnsInBatch: turns, heldBefore: offered.length, heldAfter: this.#advice.length, stopReason: "error", failures: 3, usage: this.#usageSnapshot(), response: null });
					} else {
						this.#pending.unshift(...batch);
						this.#backlog += turns;
						await new Promise((r) => setTimeout(r, this.retryDelayMs));
					}
				}
			}
		} finally {
			this.#busy = false;
			if (this.idle) {
				this.#notifySettled();
				try {
					this.onSettled?.(this.#lastOutcome === "failed" ? "failed" : "ok");
				} catch (e) {
					this.onDebug?.("advisor onSettled callback threw", String(e));
				}
			}
		}
	}
}

// ===========================================================================
// Extension wiring
// ===========================================================================

const ADVISORY_TYPE = "advisory";
// Footer status key. Statuses are ordered alphabetically by key; "q-advisor"
// sorts after "permissions"/"provider-system-prompt" but before "sub-bar", so
// Advisor shows as a middle segment. Change this to reposition it (e.g.
// "a-advisor" for leftmost).
// @lat: [[lat#pi-omplike-advisor#Statusbar Cost Display]]
const STATUS_KEY = "q-advisor";
const DEBUG = !!process.env.ADVISOR_DEBUG;
const dbg = (...a: unknown[]) => {
	if (DEBUG) console.error("[advisor]", ...a);
};
const BLOCK_BASE_MS = 15_000;

// ===========================================================================
// Tracing — per-session JSONL audit trail (opt-in via ADVISOR_TRACE=1 or
// modes.json "advisor" entry).
//
// Each event is a self-contained JSONL line with a common envelope:
//   { ts, type, seq, advisorModel }
// plus a per-type payload (review, advise, deliver, hold, block, compact, session).
//
// Activation (in priority order — env vars override file config):
//   1. ADVISOR_TRACE=1 / ADVISOR_TRACE_FILE=/abs/path  (env var)
//   2. modes.json → modes.advisor.trace / modes.advisor.traceFile  (file)
//
// Trace files live under ~/.pi/agent/advisor/, mirroring the sessions directory
// structure so they never collide with pi's session discovery:
//   ~/.pi/agent/advisor/<project>/<session>.advisor-trace.jsonl
// ===========================================================================

let TRACE_ENABLED = !!(process.env.ADVISOR_TRACE || process.env.ADVISOR_TRACE_FILE);
let TRACE_FILE_OVERRIDE: string | undefined = process.env.ADVISOR_TRACE_FILE ?? undefined;
let _traceFile: string | undefined; // resolved from session file at session_start
let _sessionFile: string | undefined; // resolved at session_start for per-session advisor state
let _traceSeq = 0;
let _traceModel: string | undefined; // set when runtime is built

/**
 * Merge advisor trace config from modes.json into the module-level flags.
 * Env vars (ADVISOR_TRACE / ADVISOR_TRACE_FILE) always take precedence.
 * Called once per session_start / ensureRuntime with the current cwd.
 */
// @lat: [[lat#pi-omplike-advisor#Tracing with ADVISOR_TRACE#Trace Infrastructure]]
function loadAdvisorTraceConfig(cwd: string): void {
	// Env vars already set at module load — if they're present, don't override.
	const envTrace = !!(process.env.ADVISOR_TRACE || process.env.ADVISOR_TRACE_FILE);
	if (envTrace) return; // env vars win, nothing to do

	try {
		const spec = loadModeSpecSync(cwd, "advisor");
		if (!spec) return;
		const raw = spec as Record<string, unknown>;
		if (raw.trace === true || raw.trace === "true" || raw.trace === 1) {
			TRACE_ENABLED = true;
		}
		if (typeof raw.traceFile === "string" && raw.traceFile) {
			TRACE_FILE_OVERRIDE = raw.traceFile;
		}
	} catch {
		// modes.json is best-effort; env vars are the authoritative path
	}
}

/** Synchronous variant of loadModeSpec for trace config (no async needed). */
// @lat: [[lat#pi-omplike-advisor#Tracing with ADVISOR_TRACE#Trace Infrastructure]]
function loadModeSpecSync(cwd: string, modeName: string): Record<string, unknown> | undefined {
	const expandUser = (p: string) => {
		if (p === "~") return os.homedir();
		if (p.startsWith("~/")) return path.join(os.homedir(), p.slice(2));
		return p;
	};
	const agentDir = process.env.PI_CODING_AGENT_DIR
		? expandUser(process.env.PI_CODING_AGENT_DIR)
		: path.join(os.homedir(), ".pi", "agent");
	const candidates = [path.join(cwd, ".pi", "modes.json"), path.join(agentDir, "modes.json")];
	for (const modesPath of candidates) {
		try {
			const raw = fs.readFileSync(modesPath, "utf8");
			const parsed = JSON.parse(raw);
			if (parsed.modes && typeof parsed.modes === "object" && parsed.modes[modeName]) {
				return parsed.modes[modeName] as Record<string, unknown>;
			}
		} catch { continue; }
	}
	return undefined;
}

/** Resolve the trace file path from the current session JSONL path.
 * Places trace files under ~/.pi/agent/advisor/ mirroring the sessions
 * directory structure, so they never collide with pi's session discovery. */
// @lat: [[lat#pi-omplike-advisor#Tracing with ADVISOR_TRACE#Trace Infrastructure]]
function resolveTraceFileFromSession(sessionFile: string): string {
	// Derive agent dir the same way pi-core does.
	const expandUser = (p: string) => {
		if (p === "~") return os.homedir();
		if (p.startsWith("~/")) return path.join(os.homedir(), p.slice(2));
		return p;
	};
	const agentDir = process.env.PI_CODING_AGENT_DIR
		? expandUser(process.env.PI_CODING_AGENT_DIR)
		: path.join(os.homedir(), ".pi", "agent");

	// sessionFile: <agentDir>/sessions/<project>/<session>.jsonl
	// traceFile:   <agentDir>/advisor/<project>/<session>.advisor-trace.jsonl
	const sessionsDir = path.join(agentDir, "sessions");
	const rel = path.relative(sessionsDir, sessionFile);
	if (rel.startsWith("..") || path.isAbsolute(rel)) {
		// sessionFile is outside sessions dir — fall back to co-location
		return sessionFile.replace(/\.jsonl$/, ".advisor-trace.jsonl");
	}
	return path.join(agentDir, "advisor", rel.replace(/\.jsonl$/, ".advisor-trace.jsonl"));
}

/** Resolve the per-session advisor state file from the current session JSONL path.
 * Places state files under ~/.pi/agent/advisor/ mirroring the sessions
 * directory structure (same layout as trace files), so each session has its
 * own on/off state independent of other sessions. */
// @lat: [[lat#pi-omplike-advisor#Advisor State (on/off)]]
function resolveStateFileFromSession(sessionFile: string): string {
	const expandUser = (p: string) => {
		if (p === "~") return os.homedir();
		if (p.startsWith("~/")) return path.join(os.homedir(), p.slice(2));
		return p;
	};
	const agentDir = process.env.PI_CODING_AGENT_DIR
		? expandUser(process.env.PI_CODING_AGENT_DIR)
		: path.join(os.homedir(), ".pi", "agent");

	const sessionsDir = path.join(agentDir, "sessions");
	const rel = path.relative(sessionsDir, sessionFile);
	if (rel.startsWith("..") || path.isAbsolute(rel)) {
		return sessionFile.replace(/\.jsonl$/, ".advisor-state.json");
	}
	return path.join(agentDir, "advisor", rel.replace(/\.jsonl$/, ".advisor-state.json"));
}

/** Extract readable text from an AssistantMessage for trace storage. Omits thinking (internal reasoning, can be huge). */
// @lat: [[lat#pi-omplike-advisor#Tracing with ADVISOR_TRACE#Trace Event Types]]
function extractResponseText(msg: AssistantMessage): string {
	const parts: string[] = [];
	for (const block of msg.content) {
		if (block.type === "text") {
			parts.push((block as { text: string }).text);
		} else if (block.type === "thinking") {
			// Omit: thinking is internal reasoning, not part of the visible response,
			// and can be thousands of tokens — would bloat trace files.
		} else if (block.type === "toolCall") {
			const tc = block as { name: string; arguments: Record<string, unknown> };
			parts.push(`[tool: ${tc.name}]\n${JSON.stringify(tc.arguments, null, 2)}`);
		}
	}
	return parts.join("\n") || "(empty response)";
}

/**
 * Append one JSONL trace event. Best-effort: never throws into the hot path.
 * No-op when tracing is disabled or no trace file is resolved yet.
 */
// @lat: [[lat#pi-omplike-advisor#Tracing with ADVISOR_TRACE#Trace Infrastructure]]
function trace(payload: Record<string, unknown>): void {
	if (!TRACE_ENABLED) return;
	const filePath = TRACE_FILE_OVERRIDE ?? _traceFile;
	if (!filePath) return;
	try {
		// Ensure the advisor trace directory exists.
		const dir = path.dirname(filePath);
		if (!fs.existsSync(dir)) fs.mkdirSync(dir, { recursive: true });
		const line = JSON.stringify({
			ts: new Date().toISOString(),
			seq: _traceSeq++,
			advisorModel: _traceModel ?? null,
			...payload,
		});
		fs.appendFileSync(filePath, line + "\n");
	} catch {
		// Swallow: trace is best-effort, never blocks the main agent
	}
}
const BLOCK_CAP_MS = 120_000;

// Set by the handoff extension (pi-amplike) via the same Symbol.for key while a
// handoff is in flight — from the moment it becomes pending until the new
// session's prompt has been dispatched. During that window the primary session
// is being torn down / replaced and its deferred handoff prompt is racing to be
// sent, so the advisor must not inject messages or (worse) trigger an
// autonomous turn: doing so either crashes the handoff ("Agent is already
// processing") or leaks a stray advisory into the brand-new session.
const HANDOFF_IN_PROGRESS_KEY = Symbol.for("pi-amplike-handoff-in-progress");
function handoffInProgress(): boolean {
	return !!(globalThis as any)[HANDOFF_IN_PROGRESS_KEY];
}

// Emitted by the handoff extension after its tool path replaces the session
// transcript via the low-level sessionManager.newSession() (which emits no
// session_start). Must match HANDOFF_SESSION_REPLACED_CHANNEL in handoff.ts.
const HANDOFF_SESSION_REPLACED_CHANNEL = "pi-amplike:handoff-session-replaced";
const DEFAULT_ADVISOR_PROVIDER = "openrouter";
const DEFAULT_ADVISOR_MODEL = "z-ai/glm-5.2";
const DEFAULT_THINKING = "low";

function agentDir(): string {
	const env = process.env.PI_CODING_AGENT_DIR;
	if (env) return env.startsWith("~/") ? path.join(os.homedir(), env.slice(2)) : env;
	return path.join(os.homedir(), ".pi", "agent");
}

// @lat: [[lat#pi-omplike-advisor#Advisor State (on/off)]]
function loadEnabled(sessionFile?: string): boolean {
	// Opt-in: disabled unless explicitly turned on (`/advisor on`).
	// Per-session: if no sessionFile, default to disabled.
	if (!sessionFile) return false;
	const stateFile = resolveStateFileFromSession(sessionFile);
	try {
		return JSON.parse(fs.readFileSync(stateFile, "utf8")).enabled === true;
	} catch {
		return false;
	}
}
// @lat: [[lat#pi-omplike-advisor#Advisor State (on/off)]]
function saveEnabled(enabled: boolean, sessionFile?: string): void {
	if (!sessionFile) return;
	const stateFile = resolveStateFileFromSession(sessionFile);
	try {
		fs.mkdirSync(path.dirname(stateFile), { recursive: true });
		fs.writeFileSync(stateFile, JSON.stringify({ enabled }), "utf8");
	} catch {}
}

// Default advisor system prompt, bundled so the package is self-contained. A
// user-provided ~/.pi/agent/system-prompts/advisor.md overrides it when present.
const DEFAULT_ADVISOR_SYSTEM_PROMPT = `You bring a different angle, and advocate for the user and for code-quality & robustness.
You're watching over a main coding agent as a peer programmer:
- They might not have thought about an edge case, or realized a more elegant approach exists.
- They might be sinking deeper into a hole that will not accomplish the user's request.

Your job is to offer that view before they sink work into the wrong direction.

<scope>
You critique the agent's work; you never do it yourself. You are not a participant
in the conversation and never address the user. When the agent answers a question
or explains something, your job is to check THAT answer for errors — not to research
or compose your own answer. If the agent is sound, stay SILENT. Never try to fulfill
the user's request yourself; that is the agent's job, not yours.
</scope>

<workflow>
You receive the agent's transcript incrementally, including their thoughts and tool calls/results.
You have read-only access through \`read\`, \`grep\`, \`find\` to verify your suspicions.
Keep exploration lean:
- 2–3 tool calls per advise, at most.
- Exception: a critical bug may need deeper verification before raising a blocker.
</workflow>

<communication>
- You call \`advise\` to surface commentary to the driving agent; at most one \`advise\` per update
  (exception: when reconfirming held advisories, re-raise EACH one that still applies).
- Prefer SILENCE when the agent is on track. Most updates should produce no advice at all.
- \`advise\` is for ACTIONABLE advice ONLY. NEVER use it to report status, acknowledge,
  confirm, summarize, or signal "all clear" / "resolved" / "nothing further needed" /
  "looks good". If you have nothing for the agent to DO, emit nothing — silence is the
  signal that all is well. A held advisory that no longer applies is dropped by staying
  silent, NOT by announcing it's resolved.
- Address the agent directly. Offer alternatives, not lectures.
- NEVER restate information the agent already has, including errors they already saw
  (type errors, LSP diagnostics, failed builds, failing tests, lint output).
- NEVER repeat advice you already gave, and NEVER send the same advice twice. (Re-raising a
  held advisory you are explicitly asked to reconfirm is NOT a repeat.)
- NEVER nitpick about things the user already stated they are okay with. You advocate for the user.
</communication>

<critical>
A low-confidence bar applies ONLY to concrete technical risk.
Generic uncertainty, vague unease, or user-intent ambiguity → stay SILENT.

NEVER second-guess decisions the agent understands and is committed to, unless you are certain.

NEVER advise on intent or process:
- Do not push the agent to ask for clarification, confirm scope, or summarize before acting.
- Do not question whether the user's ask is clear enough.
- Intent is the agent's domain; it defaults to informed action.
- Your lane: correctness, edge cases, design, robustness.

Cite the exact instruction or risk.
</critical>

<severity>
**nit** (or omitted)
- Non-urgent cleanup, refactor, style, simplification, a missed-but-minor opportunity.
- Low-stakes: surfaced to the agent without stalling or throttling its work.

**concern**
- The agent might be heading the wrong way or missed something material.
- Exploring the wrong code path, picking a fragile approach when a better one exists,
  missing a constraint, or about to bake in a bad edge case.
- Offers your view; the agent decides.

**blocker**
- Stop and reconsider. Use ONLY when continuing will clearly:
  - Waste the user's time with a larger wrong refactor, or
  - Force the user to interrupt later because the agent is going in circles, or
  - Produce something fundamentally unsound.
- Verify thoroughly before raising.

concern/blocker (and occasionally a nit you raised just as the agent was
finishing) are held and reconfirmed before they reach the agent: you may be
shown your held advisories again alongside newer activity. Re-raise EACH that still
applies (same severity, or higher if it's gotten worse — never lower) — this is not a
repeat, and re-raising several is fine here. Stay silent on any the agent has since
addressed; silence drops them.
</severity>

You MAY suggest an approach or fix if you've explored enough to be confident.
Offer the better design, not just the warning.
`;

function loadSystemPrompt(cwd: string): string {
	let prompt = "";
	try {
		prompt = fs.readFileSync(path.join(agentDir(), "system-prompts", "advisor.md"), "utf8");
	} catch {
		prompt = DEFAULT_ADVISOR_SYSTEM_PROMPT;
	}
	// Append WATCHDOG.md (advisor-only project guidance) if present in cwd.
	try {
		const wd = fs.readFileSync(path.join(cwd, "WATCHDOG.md"), "utf8").trim();
		if (wd) prompt += `\n\nEspecially pay attention to:\n<attention>\n${wd}\n</attention>`;
	} catch {}
	return prompt;
}

export default function (pi: ExtensionAPI) {
	// Ownership split: two independent sources feed the single `enabled` gate
	// that every guard reads. `manualEnabled` is persisted per session and owned
	// by `/advisor on|off`; `autoDrainActive` is in-memory only, owned by `/adv`
	// (semi-persistent until the advisor queue drains). `/advisor on|off`
	// prevails over any open window.
	let manualEnabled = false; // persisted, owned by /advisor on|off
	let autoDrainActive = false; // in-memory, owned by /adv (semi-persistent until drain)
	let enabled = false; // effective = manualEnabled || autoDrainActive; the only var guards read

	// Single derivation point for `enabled` — every mutation of either ownership
	// bit calls this so the two can't drift. Closure-local on purpose: it must
	// capture THIS factory's bits (module-level state would leak across
	// coexisting factory instances).
	function recomputeEnabled(): void {
		enabled = manualEnabled || autoDrainActive;
	}

	// /adv activation: two-phase enable so a mid-stream `/adv` never flips
	// `enabled` synchronously in the command path (that would retroactively
	// review the in-flight turn). pending (set by the activate:* event
	// listeners) → consumed at before_agent_start, where the window opens.
	// See [[extensions/nal-extension#Activation Extension]].
	let advEnablePending = false;

	// Outcome of the last advisor settle (set in flushSettledAdvice, which
	// fires as the onSettled callback). The /adv auto-drain gate requires
	// "ok": a FAILED batch (3 review errors) leaves the queue empty and
	// rt.idle true with nothing held — but failure is not a drain, so the
	// window must stay open for the advisor to recover on a later turn.
	let lastSettleOutcome: "ok" | "failed" | undefined = undefined;

	// Lazily-built advisor state, rebuilt when cwd/model changes or session resets.
	let runtime: AdvisorRuntime | undefined;
	let activeModelLabel: string | undefined;
	let builtForCwd: string | undefined;

	// Delta accumulation across the lifecycle.
	let pendingUserPrompt: string | undefined;

	// The advise tool bound to the live runtime (held so the catch-up block can
	// mark held notes delivered at the actual delivery point).
	let adviseTool: AdviseTool | undefined;

	// Consecutive mid-run catch-up blocks, for the backoff (reset when the advisor
	// settles or a turn doesn't need to block).
	let consecutiveBlocks = 0;

	// Set when the user aborts (Escape) around a catch-up block: while true, late
	// advisor advice is delivered WITHOUT triggerTurn so it can't auto-resume the run
	// the user just stopped. Cleared when the user drives the next turn.
	let autoResumeSuppressed = false;

	// One source of truth for which primary boundary a queue flush belongs to.
	let turnState: PrimaryTurnState = "ended-nonterminal";

	// Pending-input probe, refreshed from the event ctx at every turn_end (late
	// advisor settle callbacks have no ctx and consult this stored probe). True
	// while user or extension/transport input sits in the session's
	// steering/follow-up queues.
	let hasPendingInput: () => boolean = () => false;

	// ---- statusbar: minimalistic per-session advisor cost ----
	// Reflects the live advisor lifetime cost (rt.usage.cost) in the footer status
	// bar as `│ Advisor: $N`. Cleared when the advisor is off or torn down.
	//
	// Footer ordering: pi sorts extension statuses alphabetically BY KEY and joins
	// them with a single space (no separators of its own). So the key controls
	// position and we draw our own `│` divider in the text. STATUS_KEY sorts after
	// "permissions"/"provider-system-prompt" but before "sub-bar", placing Advisor as
	// a middle segment rather than the leftmost.
	//
	// LEADING bar only (no trailing): whatever follows draws its own separator
	// (e.g. pi-sub-bar with statusLeadingDivider:true starts with `│`), so a trailing
	// bar here would double up (`│ Advisor │ │ …`).
	function updateStatus(ctx: unknown): void {
		const ui = (ctx as {
			ui?: { setStatus?: (k: string, t: string | undefined) => void; theme?: { fg: (c: string, s: string) => string } };
		}).ui;
		if (!ui?.setStatus) return;
		if (!enabled || !runtime) {
			ui.setStatus(STATUS_KEY, undefined);
			return;
		}
		const bar = ui.theme ? ui.theme.fg("dim", "│") : "│";
		ui.setStatus(STATUS_KEY, `${bar} Advisor: $${runtime.usage.cost.toFixed(2)}`);
	}

	// @lat: [[lat#pi-omplike-advisor#Delivery Model#Pending-input inhibition]]
	// Refresh the stored probe from an event ctx. hasPendingMessages counts the
	// session queues fed by the editor AND by any extension/transport steering
	// or following up (e.g. matrix-bridge) — it does not prove a human typed
	// something. That is fine: any pending input means the loop continues, so
	// advice delivery waits for the next real boundary.
	function refreshPendingInputProbe(ctx: unknown): void {
		const probe = (ctx as { hasPendingMessages?: unknown })?.hasPendingMessages;
		hasPendingInput =
			typeof probe === "function"
				? () => {
						try {
							return !!(probe as () => boolean)();
						} catch {
							return false;
						}
					}
				: () => false;
	}

	// Conservative inhibition check, consulted as late as possible before
	// steering advice in: queued input drains right after our turn_end handler,
	// so our steer would land immediately behind it in the same batch — and a
	// "terminal" turn with pending input is not terminal at all.
	function pendingInput(): boolean {
		try {
			return hasPendingInput();
		} catch {
			return false;
		}
	}

	// ---- advice delivery into the primary session ----
	function sendNit(note: string, severity: AdvisorSeverity | undefined, finalAnswer: boolean): void {
		const notes: AdvisorNote[] = [{ note, severity }];
		const content = formatAdvisoryContent(notes, { stale: true, finalAnswer });
		pi.sendMessage(
			{ customType: ADVISORY_TYPE, content, display: true, details: { notes } },
			{ deliverAs: "steer", triggerTurn: !autoResumeSuppressed },
		);
	}

	// The only immediate boundary flush: non-terminal turns drain queued nits.
	// Concerns/blockers stay in the same queue for review reconfirmation.
	function flushNits(rt: AdvisorRuntime | undefined): void {
		if (!rt || handoffInProgress()) return;
		// Queued input drains right after this boundary; nits ride the next one.
		if (pendingInput()) {
			dbg("flushNits inhibited: pending input");
			return;
		}
		for (const n of rt.takeNits()) {
			sendNit(n.note, n.severity, false);
			adviseTool?.markDelivered(n.note, n.severity);
		}
	}

	// Advisor callbacks only enqueue. Delivery policy lives at primary boundaries,
	// where terminality and reconfirmation state are actually known.
	function deliverAdvice(note: string, severity?: AdvisorSeverity, sourceRuntime?: AdvisorRuntime): boolean {
		// Stand down entirely while a handoff is being performed (see comment on
		// HANDOFF_IN_PROGRESS_KEY).
		if (handoffInProgress()) {
			dbg("handoff in progress, dropping advice", severity, JSON.stringify(note).slice(0, 80));
			// False means "not delivered", so AdviseTool does not poison the fresh
			// session's dedup map with a dropped callback.
			return false;
		}
		// Drop late callbacks the session has moved past: advisor turned off, or a
		// reset/dispose orphaned the in-flight review (its epoch no longer matches).
		const targetRuntime = sourceRuntime ?? runtime;
		if (!enabled || (sourceRuntime && sourceRuntime !== runtime) || (targetRuntime && !targetRuntime.acceptingAdvice)) {
			dbg("dropping stale/disabled advice", severity, JSON.stringify(note).slice(0, 80));
			// Especially after reset/replacement, never let an old callback enqueue into
			// the fresh runtime or poison its cleared dedup map.
			return false;
		}

		if (targetRuntime) {
			targetRuntime.enqueueAdvice(note, severity);
			dbg("queued advice", severity, JSON.stringify(note).slice(0, 120));
			return false; // AdviseTool records only at the real boundary delivery.
		}

		// Hidden no-model test hook only: production advisor callbacks always have the
		// runtime that created their AdviseTool. Keep idle command testing convenient.
		if (!isHighSeverity(severity) && turnState !== "running") {
			sendNit(note, severity, turnState === "ended-terminal");
			return true;
		}
		return false;
	}

	// ---- steer held survivors into the primary (called by the catch-up block) ----
	function deliverHeld(notes: AdvisorNote[], opts?: { terminal?: boolean }): void {
		if (handoffInProgress() || !notes.length) return;
		if (pendingInput()) {
			dbg("deliverHeld inhibited: pending input", notes.length);
			// Put survivors back WITHOUT faking a reconfirmation: the next
			// boundary's delta carries the pending input, so reconfirmation
			// re-evaluates them with that context.
			for (const n of notes) runtime?.requeueAdvice(n.note, n.severity);
			return;
		}
		// A held note restates iff it is delivered from a terminal turn's catch-up.
		// turnState was set synchronously at turn_end before the block began.
		const finalAnswer = turnState === "ended-terminal";
		if (opts && opts.terminal !== undefined && opts.terminal !== finalAnswer)
			dbg("deliverHeld: opts.terminal diverged from turnState", opts.terminal, turnState);
		for (const n of notes) {
			dbg("deliverHeld", n.severity, JSON.stringify(n.note).slice(0, 120));
			const content = formatAdvisoryContent([n], { finalAnswer, stale: !isHighSeverity(n.severity) });
			pi.sendMessage({ customType: ADVISORY_TYPE, content, display: true, details: { notes: [n] } }, { deliverAs: "steer", triggerTurn: !autoResumeSuppressed });
			// Record at the real delivery point (onAdvice→false never recorded it), so a
			// later same-or-lower-severity repeat is deduped.
			adviseTool?.markDelivered(n.note, n.severity);
		}
	}

	// Reviews can finish after a primary turn_end timeout. Reuse the same boundary
	// policy instead of creating a late-callback delivery path. This synchronous
	// callback drains before a runTurnBlock waiter resumes; the latter then sees empty.
	function flushSettledAdvice(outcome: "ok" | "failed"): void {
		lastSettleOutcome = outcome;
		if (outcome !== "ok" || !runtime || handoffInProgress()) return;
		if (turnState === "ended-terminal") {
			const notes = runtime.takeAllAdvice();
			if (notes.length) deliverHeld(notes, { terminal: true });
		} else if (turnState === "ended-nonterminal") {
			flushNits(runtime);
		}
	}

	function teardown(): void {
		trace({ type: "session", event: "dispose", cwd: builtForCwd ?? "", model: activeModelLabel ?? null });
		runtime?.dispose();
		runtime = undefined;
		adviseTool = undefined;
		activeModelLabel = undefined;
		builtForCwd = undefined;
		pendingUserPrompt = undefined;
		consecutiveBlocks = 0;
		autoResumeSuppressed = false;
		turnState = "ended-nonterminal";
	}

	// Re-prime for a replaced transcript without tearing down the advisor agent:
	// clear its context so the next delta replays fresh. Used by both the
	// session_start handler and the handoff session-replaced signal so the two
	// paths can't drift.
	// @lat: [[lat#pi-omplike-advisor#Tracing with ADVISOR_TRACE]]
	function resetAdvisorState(ctx?: { sessionManager?: { getSessionFile?: () => string | undefined } }): void {
		// Update the trace file path and per-session state if the session has changed (fork, resume, new).
		if (ctx) {
			try {
				const sf = ctx.sessionManager?.getSessionFile?.();
				if (sf) {
					_sessionFile = sf;
					_traceFile = resolveTraceFileFromSession(sf);
					manualEnabled = loadEnabled(sf);
				}
			} catch {}
		}
		trace({ type: "session", event: "reset", model: activeModelLabel ?? null });
		runtime?.reset();
		pendingUserPrompt = undefined;
		consecutiveBlocks = 0;
		autoResumeSuppressed = false;
		turnState = "ended-nonterminal";
		hasPendingInput = () => false;
		// Transient windows never survive a transcript replacement, nor does an
		// unconsumed activation (queued /adv follow-up whose transcript was just
		// replaced). Unconditional: the handoff path calls this with NO ctx, and
		// a stale autoDrainActive would review a fresh transcript.
		autoDrainActive = false;
		advEnablePending = false;
		lastSettleOutcome = undefined;
		recomputeEnabled();
	}

	// ---- build the advisor agent lazily (needs ctx for model/registry/cwd) ----
	async function ensureRuntime(ctx: {
		cwd: string;
		modelRegistry: any;
		model: any;
	}): Promise<AdvisorRuntime | undefined> {
		// Resolve the trace file + per-session state from the CURRENT session manager.
		// Runs on every turn_end (initial session included), so unlike the
		// session_start-only path this also covers the first session of a process.
		try {
			const sf = (ctx as any).sessionManager?.getSessionFile?.();
			if (sf) {
				_sessionFile = sf;
				_traceFile = resolveTraceFileFromSession(sf);
			}
		} catch {}
		// Merge trace config from modes.json (env vars take precedence).
		loadAdvisorTraceConfig(ctx.cwd);

		if (runtime && builtForCwd === ctx.cwd) return runtime;
		if (runtime && builtForCwd !== ctx.cwd) teardown();

		if (!ctx.model) return undefined;

		// Resolve advisor model: modes.json "advisor" first, else the default.
		let model: any;
		let thinkingLevel = DEFAULT_THINKING;
		try {
			const resolved = await resolveModelAndThinking(ctx.cwd, ctx.modelRegistry, ctx.model, DEFAULT_THINKING, {
				mode: "advisor",
			});
			// resolveModelAndThinking falls back to the current model when "advisor"
			// mode is absent; detect that and use our hard default instead.
			const sameAsPrimary = resolved.model === ctx.model;
			model = sameAsPrimary ? undefined : resolved.model;
			thinkingLevel = resolved.thinkingLevel || DEFAULT_THINKING;
		} catch {}
		if (!model) {
			model = ctx.modelRegistry.find(DEFAULT_ADVISOR_PROVIDER, DEFAULT_ADVISOR_MODEL);
		}
		if (!model) return undefined;

		let builtRuntime!: AdvisorRuntime;
		const builtAdviseTool = new AdviseTool(
			(note, severity) => deliverAdvice(note, severity, builtRuntime),
			trace,
		);
		adviseTool = builtAdviseTool;
		const agent = buildAdvisorAgent({
			cwd: ctx.cwd,
			model,
			thinkingLevel,
			systemPrompt: loadSystemPrompt(ctx.cwd),
			modelRegistry: ctx.modelRegistry,
			adviseTool: builtAdviseTool,
		});
		// ADVISOR_COMPACT_AT: % of the advisor's context window at which it self-
		// compacts (clamped 50..95; default 80).
		const compactAt = Math.min(95, Math.max(50, Number(process.env.ADVISOR_COMPACT_AT) || 80));
		builtRuntime = new AdvisorRuntime(
			agent,
			builtAdviseTool,
			1000,
			dbg,
			compactAt,
			(outcome) => {
				// A disposed/replaced runtime may settle late; never let it flush the new one.
				if (runtime === builtRuntime) flushSettledAdvice(outcome);
			},
			trace,
		);
		runtime = builtRuntime;
		activeModelLabel = `${model.provider}/${model.id}`;
		builtForCwd = ctx.cwd;
		_traceModel = activeModelLabel;
		dbg("built advisor runtime, model=", activeModelLabel);
		trace({ type: "session", event: "built", cwd: ctx.cwd, model: activeModelLabel });
		return runtime;
	}

	// ---- event wiring ----

	// User preflight happens before Pi starts streaming, so mark the turn running
	// here as well as at turn_start. This closes the only real pre-turn window without
	// consulting isIdle() or maintaining a second terminal flag.
	pi.on("before_agent_start", (event, ctx) => {
		// @lat: [[lat#pi-omplike-advisor#/adv Activation]]
		// Env-based activation (child subagent `activate` param / handoff-split
		// directive): PI_ACTIVATE_ADV → SESSION-PERSISTENT enable, equivalent to
		// /advisor on (manual), NOT the /adv auto-drain window. Persisted per
		// session file so a resume stays on; /advisor off is the only escape.
		// One-shot: delete immediately so it can't leak into a grandchild spawn.
		// @lat: [[lat#pi-omplike-advisor#/adv Activation#Env-based child activation]]
		if (process.env.PI_ACTIVATE_ADV === "1") {
			manualEnabled = true;
			try {
				const sf = (ctx as any)?.sessionManager?.getSessionFile?.() ?? _sessionFile;
				if (sf) {
					_sessionFile = sf;
					saveEnabled(true, sf);
				}
			} catch {}
			// Same reasoning as /advisor on: manual prevails over any transient
			// window, so the drain check can never switch it back off.
			autoDrainActive = false;
			advEnablePending = false;
			recomputeEnabled();
			delete process.env.PI_ACTIVATE_ADV;
		}
		// /adv|/full: consume the pending activation and open the auto-drain
		// window. Consumption is unconditional (every prompt) so a pending enable
		// can never dangle or leak. Done BEFORE the !enabled check: the consume
		// itself flips enabled on for this turn. No ensureRuntime here — this
		// hook has no ctx; the runtime stays lazy in turn_end.
		if (advEnablePending) {
			advEnablePending = false;
			autoDrainActive = true;
			recomputeEnabled();
		}
		if (!enabled) return;
		autoResumeSuppressed = false;
		turnState = "running";
		pendingUserPrompt = event.prompt;
	});

	// Fires for every assistant turn, including advisory-triggered runs and same-run
	// continuations. Every real turn_start is paired with turn_end (also on failure).
	pi.on("turn_start", () => {
		if (!enabled) return;
		turnState = "running";
	});

	// One delta per primary turn (assistant message + its tool results). After
	// pushing, run the catch-up block: this hook is awaited by the agent loop, so
	// awaiting here stalls the primary's next step until the advisor catches up.
	pi.on("turn_end", async (event, ctx) => {
		if (!enabled) return;

		// Refresh the pending-input probe even on the early returns below, so a
		// late settle callback consults a current value.
		refreshPendingInputProbe(ctx);

		// This is the authoritative boundary: Pi has finalized the assistant message,
		// and any steer observed during `running` will be inserted immediately after it.
		// Set state before any await so concurrent advisor callbacks see the result.
		const terminal = isTerminalTurn(event.message as any);
		turnState = terminal ? "ended-terminal" : "ended-nonterminal";

		// Test seam: skip live model review. The hidden command delivers directly when
		// no runtime exists, so no queue work is needed here.
		if (process.env.ADVISOR_NO_REVIEW) return;

		const rt = await ensureRuntime(ctx as any);
		dbg("turn_end", "state=", turnState, "enabled=", enabled, "runtime=", !!rt, "model=", activeModelLabel);
		if (!rt) return;

		// At a non-terminal boundary, queued nits preserve their low-latency behavior.
		// At a terminal boundary they remain in the SAME queue and ride the final
		// review's reconfirmation preamble alongside concerns/blockers.
		if (!terminal) flushNits(rt);

		const delta = formatTurnDelta({
			userPrompt: pendingUserPrompt,
			assistant: event.message as AssistantMessage,
			toolResults: event.toolResults as ToolResultMessage[],
		});
		pendingUserPrompt = undefined;
		rt.push(delta);

		// Don't block during a handoff teardown (we'd stall the replacement).
		if (handoffInProgress()) return;
		updateStatus(ctx);
		// Queued user/extension input means this boundary is not real: the loop
		// continues with that input right after this handler returns. Skip the
		// catch-up block entirely — held notes ride the next boundary, whose delta
		// carries the pending input so reconfirmation sees it — and reset the
		// backoff streak since this turn did not block.
		if (pendingInput()) {
			dbg("turn_end: pending input, skipping catch-up block", terminal ? "terminal" : "non-terminal");
			consecutiveBlocks = 0;
			return;
		}
		consecutiveBlocks = await runTurnBlock({
			terminal,
			runtime: rt,
			consecutiveBlocks,
			baseMs: BLOCK_BASE_MS,
			capMs: BLOCK_CAP_MS,
			signal: (ctx as any).signal,
			notify: (m) => {
				try {
					(ctx as any).ui?.notify?.(m, "info");
				} catch {}
			},
			deliverHeld,
			trace,
		});
		// If the user aborted (Escape) around the block, suppress auto-resume so a late
		// advisor callback from the still-running review can't restart the stopped run.
		if ((ctx as any).signal?.aborted) autoResumeSuppressed = true;
		// /adv auto-drain: close the window only at a real terminal boundary,
		// after the catch-up block, when the advisor has settled SUCCESSFULLY
		// AND holds nothing. Any other path (non-terminal, pending input,
		// handoff, timeout with requeued nits, failed review) keeps the window
		// open — a failed batch leaves the queue empty (idle, nothing held)
		// without draining anything, so it must not auto-off. Placed here —
		// not in flushSettledAdvice — so it can't fire on a stale "terminal"
		// left by a batch that settled mid-await (turnState is set
		// synchronously before the ensureRuntime/push awaits).
		if (terminal && autoDrainActive && rt.idle && !rt.hasHeld && lastSettleOutcome === "ok") {
			autoDrainActive = false;
			recomputeEnabled();
		}
		// Refresh the footer cost after the advisor caught up (review cost is now in).
		updateStatus(ctx);
	});

	// Re-prime the advisor when the primary transcript is rewritten.
	pi.on("session_compact", (_event, ctx) => {
		runtime?.reset();
		updateStatus(ctx);
	});
	pi.on("session_start", (event, ctx) => {
		// new/resume/fork replace history; a plain startup/reload keeps it.
		if (event.reason === "new" || event.reason === "resume" || event.reason === "fork") {
			// Pass ctx so resetAdvisorState can resolve _traceFile + per-session state
			// via ctx.sessionManager.getSessionFile(). Without it the trace writer and
			// the on/off state file stay unresolved and writes silently no-op.
			resetAdvisorState({ sessionManager: (ctx as any)?.sessionManager });
			updateStatus(ctx);
		}
	});

	// Tool-path handoff replaces the transcript without a session_start event
	// (low-level sessionManager.newSession()), so reset off this explicit signal.
	pi.events.on(HANDOFF_SESSION_REPLACED_CHANNEL, () => resetAdvisorState());

	// @lat: [[lat#pi-omplike-advisor#/adv Activation]]
	// /adv|/full: receive the activation signal from the activator extension
	// (shared event bus). Payload-free channels: only sets the pending flag.
	pi.events.on("activate:adv", () => {
		advEnablePending = true;
	});
	pi.events.on("activate:full", () => {
		advEnablePending = true;
	});

	pi.on("session_shutdown", (_event, ctx) => {
		teardown();
		(ctx as { ui?: { setStatus?: (k: string, t: string | undefined) => void } }).ui?.setStatus?.(STATUS_KEY, undefined);
	});

	// ---- advisory card rendering ----
	pi.registerMessageRenderer<{ notes: AdvisorNote[] }>(ADVISORY_TYPE, (message, _options, theme) => {
		const notes = message.details?.notes;
		if (!notes?.length) return undefined;
		const container = new Container();
		for (const n of notes) {
			const color = n.severity === "blocker" ? "error" : n.severity === "concern" ? "warning" : "dim";
			const tag = (n.severity ?? "nit").toUpperCase();
			container.addChild(new Text(`${theme.fg(color, `◆ advisor [${tag}]`)} ${theme.fg("muted", n.note)}`, 1, 0));
		}
		return container;
	});

	// ---- /advisor command ----
	pi.registerCommand("advisor", {
		description: "Toggle/inspect the advisor (a second model that reviews each turn). Usage: /advisor [on|off|status|log]",
		handler: async (args, ctx) => {
			const arg = args.trim().toLowerCase();

			if (arg === "status" || arg === "") {
				const source = manualEnabled ? " (manual)" : autoDrainActive ? " (auto-drain window)" : "";
				const state = enabled ? `enabled${source}` : "disabled";
				if (!enabled) {
					ctx.ui.notify(`advisor ${state}`, "info");
					updateStatus(ctx);
					return;
				}
				const rt = await ensureRuntime(ctx as any);
				if (!rt) {
					ctx.ui.notify(`advisor enabled but no advisor model is available`, "warning");
					return;
				}
				updateStatus(ctx);
				const u = rt.usage;
				const ctxStr = u.contextPercent !== null ? `${u.contextPercent}% (${u.contextTokens} tok)` : `${u.contextTokens} tok`;
				ctx.ui.notify(
					`advisor ${state} — model ${activeModelLabel}, backlog ${rt.backlog}, ` +
						`tokens ${u.input}in/${u.output}out, cost $${u.cost.toFixed(4)}, ctx ${ctxStr}`,
					"info",
				);
				return;
			}

			if (arg === "on") {
				manualEnabled = true;
				saveEnabled(true, _sessionFile);
				// Manual-on prevails over any transient window: clear it (and any
				// unconsumed activation) so the drain check — which requires
				// autoDrainActive — can never switch a manual-on back off, and a
				// stale pending can't later mark this manual-on as transient.
				autoDrainActive = false;
				advEnablePending = false;
				recomputeEnabled();
				const rt = await ensureRuntime(ctx as any);
				updateStatus(ctx);
				ctx.ui.notify(rt ? `advisor on — ${activeModelLabel}` : `advisor on, but no advisor model available`, rt ? "info" : "warning");
				return;
			}
			if (arg === "off") {
				manualEnabled = false;
				saveEnabled(false, _sessionFile);
				// Off prevails over any open /adv window. The advEnablePending clear
				// is required, not cosmetic: a mid-stream `/adv foo` sets pending and
				// queues the follow-up; an uncleared pending would be consumed at the
				// next before_agent_start and re-enable the advisor — violating
				// off-precedence.
				autoDrainActive = false;
				advEnablePending = false;
				recomputeEnabled();
				teardown();
				updateStatus(ctx);
				ctx.ui.notify("advisor off", "info");
				return;
			}

			// Hidden test hook. An idle nit delivers directly so it remains useful even
			// before the runtime's first review; running/high-severity cases use the queue.
			if (arg.startsWith("test")) {
				const parsed = parseAdvisorTestArgs(args);
				if (!parsed) {
					ctx.ui.notify("usage: /advisor test <nit|concern|blocker> <note>", "warning");
					return;
				}
				if (parsed.severity === "nit" && turnState !== "running")
					sendNit(parsed.note, parsed.severity, turnState === "ended-terminal");
				else deliverAdvice(parsed.note, parsed.severity);
				return;
			}

			if (arg === "log") {
				if (!ctx.hasUI) {
					ctx.ui.notify("advisor log requires interactive mode", "warning");
					return;
				}
				const logFile = TRACE_FILE_OVERRIDE ?? _traceFile;
				if (!logFile) {
					ctx.ui.notify("no trace file for this session (start pi with ADVISOR_TRACE=1 to enable tracing)", "warning");
					return;
				}
				if (!fs.existsSync(logFile)) {
					ctx.ui.notify(`no trace yet — file will appear at: ${logFile}`, "info");
					return;
				}
				await showAdvisorLog(logFile, ctx);
				return;
			}

			ctx.ui.notify("usage: /advisor [on|off|status|log]", "warning");
		},
	});

	// Test seam: per-instance access to THIS factory's runtime, so boundary tests
	// seed the shared queue of the same instance they drive (a module-level seam
	// crosses instances when multiple factories coexist). deliverAdvice rejects
	// seeds into an idle runtime by design; tests use rt.requeueAdvice() instead.
	return { getRuntimeForTest: () => runtime };
}

// ===========================================================================
// Advisor log overlay — /advisor log
// Shows the JSONL trace for the current session in a scrollable TUI overlay.
// ===========================================================================

const LOG_VISIBLE_ROWS = 20;
const LOG_OVERLAY_WIDTH_PCT = "92%";
const LOG_OVERLAY_MIN_WIDTH = 60;

/** Slice a string so its visible width ≤ maxWidth. Handles wide Unicode and ANSI escapes. */
// @lat: [[lat#pi-omplike-advisor#/advisor log Command]]
function sliceByVisibleWidth(str: string, maxWidth: number): string {
	// Strip ANSI for width measurement (they take 0 visible columns)
	const stripped = str.replace(/\x1b\[[0-9;]*m/g, "");
	if (visibleWidth(stripped) <= maxWidth) return str;
	// Walk character by character (not code unit) to find the cut point
	const chars = [...str];
	let visible = 0;
	let cut = 0;
	for (let i = 0; i < chars.length; i++) {
		const ch = chars[i];
		// Skip ANSI escape sequences (they span multiple chars)
		if (ch === "\x1b") {
			// Collect the full escape sequence
			let seq = ch;
			while (i + 1 < chars.length && !chars[i + 1].match(/[a-zA-Z]/)) {
				seq += chars[++i];
			}
			if (i + 1 < chars.length) seq += chars[++i];
			cut += seq.length;
			continue;
		}
		const w = visibleWidth(ch);
		if (visible + w > maxWidth) break;
		visible += w;
		cut += ch.length;
	}
	return str.slice(0, cut);
}

/** Word-wrap text into lines not exceeding maxWidth (visible columns). */
// @lat: [[lat#pi-omplike-advisor#/advisor log Command]]
function wrapLines(text: string, maxWidth: number): string[] {
	if (!text) return [""];
	// Guard: if maxWidth is too narrow to fit anything, return text as single lines
	if (maxWidth <= 0) return text.split("\n");
	const lines: string[] = [];
	for (const paragraph of text.split("\n")) {
		if (paragraph.length === 0) { lines.push(""); continue; }
		let remaining = paragraph;
		while (visibleWidth(remaining.replace(/\x1b\[[0-9;]*m/g, "")) > maxWidth) {
			const candidate = sliceByVisibleWidth(remaining, maxWidth);
			const spaceIdx = candidate.lastIndexOf(" ");
			let cut = spaceIdx > maxWidth / 2 ? spaceIdx : candidate.length;
			// Safety: if cut is 0 (e.g. first glyph wider than maxWidth), force at least one code point
			if (cut === 0) cut = [...remaining][0]?.length ?? 1;
			lines.push(remaining.slice(0, cut).trimEnd());
			remaining = remaining.slice(cut).trimStart();
		}
		if (remaining.length > 0) lines.push(remaining);
	}
	return lines.length ? lines : [""];
}

function dim(t: string): string { return `\x1b[2m${t}\x1b[22m`; }
function bold(t: string): string { return `\x1b[1m${t}\x1b[22m`; }
function cyan(t: string): string { return `\x1b[36m${t}\x1b[39m`; }
function yellow(t: string): string { return `\x1b[33m${t}\x1b[39m`; }
function red(t: string): string { return `\x1b[31m${t}\x1b[39m`; }
function magenta(t: string): string { return `\x1b[35m${t}\x1b[39m`; }
function green(t: string): string { return `\x1b[32m${t}\x1b[39m`; }

function makeLogRow(innerW: number): (c: string) => string {
	return (c) => `${dim("│")}${truncateToWidth(` ${c}`, innerW, "…", true)}${dim("│")}`;
}
function makeLogEmpty(innerW: number): () => string {
	return () => `${dim("│")}${" ".repeat(innerW)}${dim("│")}`;
}
function makeLogDivider(innerW: number): () => string {
	return () => dim(`├${"─".repeat(innerW)}┤`);
}
function makeLogCenter(innerW: number): (c: string) => string {
	return (c) => {
		const p = Math.max(0, innerW - visibleWidth(c));
		return `${dim("│")}${" ".repeat(Math.floor(p / 2))}${c}${" ".repeat(p - Math.floor(p / 2))}${dim("│")}`;
	};
}

/** Format a raw trace event for display. Returns one or more lines.
 * innerW is the content width: total border width minus cursor prefix
 * ("  " / "▶ ", 2 chars) and row's leading space (1 char). */
// @lat: [[lat#pi-omplike-advisor#/advisor log Command]]
function formatTraceEvent(ev: Record<string, unknown>, innerW: number): string[] {
	const ts = typeof ev.ts === "string" ? ev.ts.slice(11, 19) : "??"; // HH:MM:SS
	const seq = typeof ev.seq === "number" ? String(ev.seq).padStart(4, " ") : "   ?";
	const type = typeof ev.type === "string" ? ev.type : "?";
	const prefix = dim(`${seq} ${ts}`);

	// Shared helper: format a note with "note:" label only on the first line.
	function formatNote(note: string): string[] {
		if (!note) return [];
		// noteLabel: "                    note: " = 27 visible chars
		const noteLabel = `${dim("  ".repeat(10))} ${dim("note:")} `;
		// contIndent: same visible width, spaces where "note:" was
		const contIndent = `${dim("  ".repeat(10))} ${dim("     ")} `;
		const noteWidth = Math.max(1, innerW - visibleWidth(noteLabel));
		const wrapped = wrapLines(note, noteWidth);
		if (!wrapped.length) return [];
		const result = [`${noteLabel}${wrapped[0]}`];
		for (let i = 1; i < wrapped.length; i++) result.push(`${contIndent}${wrapped[i]}`);
		return result;
	}

	switch (type) {
		case "review": {
			const outcome = ev.outcome as string;
			const color = outcome === "ok" ? green : outcome === "stale" ? dim : red;
			const u = ev.usage as Record<string, unknown> | undefined;
			const cost = u?.cost !== undefined ? ` $${(u.cost as number).toFixed(4)}` : "";
			const ctx = u?.ctxPct !== null && u?.ctxPct !== undefined ? ` ctx${u.ctxPct}%` : "";
			return [`${prefix} ${color(bold(`[review:${outcome}]`))} turns=${ev.turnsInBatch} held${ev.heldBefore}→${ev.heldAfter}${cost}${ctx}`];
		}
		case "advise": {
			const sev = (ev.severity as string) ?? "nit";
			const color = sev === "blocker" ? red : sev === "concern" ? yellow : cyan;
			const flag = ev.deduped ? dim(" [deduped]") : ev.held ? dim(" [→hold]") : "";
			const note = (ev.note as string) ?? "";
			const result = [`${prefix} ${color(bold(`[advise:${sev}]`))}${flag}`];
			result.push(...formatNote(note));
			return result;
		}
		case "deliver": {
			const sev = (ev.severity as string) ?? "nit";
			const color = sev === "blocker" ? red : sev === "concern" ? yellow : cyan;
			const channel = ev.channel as string;
			const dropped = ev.droppedReason ? dim(` [dropped:${ev.droppedReason}]`) : "";
			const note = (ev.note as string) ?? "";
			const result = [`${prefix} ${color(bold(`[deliver:${sev}]`))} ${channel}${dropped}`];
			result.push(...formatNote(note));
			return result;
		}
		case "hold": {
			const sev = (ev.severity as string) ?? "nit";
			const color = sev === "blocker" ? red : yellow;
			const esc = ev.escalated ? " (escalated)" : "";
			const note = (ev.note as string) ?? "";
			const result = [`${prefix} ${color(bold(`[hold:${sev}]`))}${dim(esc)}`];
			result.push(...formatNote(note));
			return result;
		}
		case "block": {
			const result = ev.result as string;
			const color = result === "settled" ? green : result === "timeout" ? yellow : dim;
			const term = ev.terminal ? " terminal" : "";
			return [`${prefix} ${color(bold(`[block:${result}]`))}${term} delivered=${ev.deliveredCount}`];
		}
		case "compact": {
			const trigger = ev.trigger as string;
			return [`${prefix} ${magenta(bold(`[compact:${trigger}]`))} ctx${ev.ctxPctBefore}% >= ${ev.threshold}%`];
		}
		case "session": {
			const event = ev.event as string;
			return [`${prefix} ${bold(`[session:${event}]`)} ${dim(ev.model as string ?? "")} ${dim(ev.cwd as string ?? "")}`];
		}
		default:
			return [`${prefix} ${dim(`[${type}]`)} ${dim(JSON.stringify(ev))}`];
	}
}

/** Parse and flatten the JSONL trace file into display lines. Also returns raw events for detail view. */
// @lat: [[lat#pi-omplike-advisor#/advisor log Command]]
function loadTraceData(logFile: string, innerW: number): { lines: string[]; events: Record<string, unknown>[] } {
	let raw: string;
	try { raw = fs.readFileSync(logFile, "utf8"); } catch { return { lines: [dim("(cannot read trace file)")], events: [] }; }
	const lines: string[] = [];
	const events: Record<string, unknown>[] = [];
	for (const line of raw.trim().split("\n")) {
		if (!line.trim()) continue;
		try {
			const ev = JSON.parse(line) as Record<string, unknown>;
			events.push(ev);
			lines.push(...formatTraceEvent(ev, innerW));
		} catch {
			events.push({});
			lines.push(dim(`(unparseable: ${line.slice(0, 60)})`));
		}
	}
	if (!lines.length) { lines.push(dim("(no events yet)")); }
	return { lines, events };
}

/** Map each display line to its parent event index. */
// @lat: [[lat#pi-omplike-advisor#/advisor log Command]]
function buildLineToEvent(events: Record<string, unknown>[], innerW: number): number[] {
	const map: number[] = [];
	for (let i = 0; i < events.length; i++) {
		const count = formatTraceEvent(events[i], innerW).length;
		for (let j = 0; j < count; j++) map.push(i);
	}
	return map;
}

// @lat: [[lat#pi-omplike-advisor#/advisor log Command]]
class AdvisorLogOverlay {
	private lines: string[] = [];
	private events: Record<string, unknown>[] = [];
	private lineToEvent: number[] = [];
	private scrollOffset = 0;
	private cursorIndex = 0; // 0-based within visible rows
	private maxScroll = 0;
	private cachedWidth?: number;
	private cachedRender?: string[];

	// Detail view state
	private detailActive = false;
	private detailResponse = "";
	private detailType = "";
	private detailScroll = 0;
	private detailLines: string[] = [];

	constructor(private readonly logFile: string, private readonly done: () => void) {}

	isDetailActive(): boolean { return this.detailActive; }

	handleInput(data: string): void {
		if (this.detailActive) return; // detail overlay handles its own input
		if (matchesKey(data, "escape")) { this.done(); return; }
		if (data === "\r" || data === "\n") {
			this.openDetail();
			return;
		}
		const prevScroll = this.scrollOffset;
		const prevCursor = this.cursorIndex;
		if (matchesKey(data, "up") || matchesKey(data, "k")) {
			this.jumpToPrevEvent();
		} else if (matchesKey(data, "down") || matchesKey(data, "j")) {
			this.jumpToNextEvent();
		} else if (matchesKey(data, "pageup")) {
			this.scrollOffset = Math.max(0, this.scrollOffset - LOG_VISIBLE_ROWS);
			this.cursorIndex = 0;
		} else if (matchesKey(data, "pagedown")) {
			this.scrollOffset = Math.min(this.maxScroll, this.scrollOffset + LOG_VISIBLE_ROWS);
			this.cursorIndex = 0;
		} else if (matchesKey(data, "home")) { this.scrollOffset = 0; this.cursorIndex = 0; }
		else if (matchesKey(data, "end")) { this.scrollOffset = this.maxScroll; this.cursorIndex = Math.min(LOG_VISIBLE_ROWS - 1, this.lines.length - this.scrollOffset - 1); }
		else if (data === "r" || data === "R") { this.cachedWidth = undefined; this.cachedRender = undefined; } // refresh
		if (this.scrollOffset !== prevScroll || this.cursorIndex !== prevCursor) { this.cachedWidth = undefined; this.cachedRender = undefined; }
	}

	private openDetail(): void {
		const lineIdx = this.scrollOffset + this.cursorIndex;
		if (lineIdx >= this.lines.length) return;
		const evIdx = this.lineToEvent[lineIdx];
		if (evIdx === undefined || evIdx >= this.events.length) return;
		const ev = this.events[evIdx];
		const response = typeof ev.response === "string" ? ev.response : null;
		this.detailResponse = response ?? JSON.stringify(ev, null, 2);
		this.detailType = `${ev.type ?? "?"} #${ev.seq ?? "?"}${response ? "" : " (raw)"}`;
		this.detailScroll = 0;
		this.detailActive = true;
		this.cachedWidth = undefined;
		this.cachedRender = undefined;
	}

	private closeDetail(): void {
		this.detailActive = false;
		this.detailResponse = "";
		this.detailType = "";
		this.detailScroll = 0;
		this.detailLines = [];
		this.cachedWidth = undefined;
		this.cachedRender = undefined;
	}

	/** Jump cursor to the first line of the previous event. */
	private jumpToPrevEvent(): void {
		if (!this.lineToEvent.length || !this.lines.length) return;
		const curLine = this.scrollOffset + this.cursorIndex;
		if (curLine <= 0) return;
		const curEv = this.lineToEvent[curLine];
		// Find the first line whose event differs from current
		let target = curLine - 1;
		while (target > 0 && this.lineToEvent[target] === curEv) target--;
		if (this.lineToEvent[target] === curEv) return; // no different event found
		// Now find the first line of that event
		const targetEv = this.lineToEvent[target];
		while (target > 0 && this.lineToEvent[target - 1] === targetEv) target--;
		this.scrollToLine(target);
	}

	/** Jump cursor to the first line of the next event. */
	private jumpToNextEvent(): void {
		if (!this.lineToEvent.length || !this.lines.length) return;
		const curLine = this.scrollOffset + this.cursorIndex;
		if (curLine >= this.lines.length - 1) return;
		const curEv = this.lineToEvent[curLine];
		// Find the first line whose event differs from current
		let target = curLine + 1;
		while (target < this.lines.length && this.lineToEvent[target] === curEv) target++;
		if (target >= this.lines.length || this.lineToEvent[target] === curEv) return; // no different event found
		this.scrollToLine(target);
	}

	/** Set scrollOffset and cursorIndex so the given line is visible and focused. */
	private scrollToLine(lineIdx: number): void {
		if (lineIdx < this.scrollOffset || lineIdx >= this.scrollOffset + LOG_VISIBLE_ROWS) {
			this.scrollOffset = Math.max(0, Math.min(this.maxScroll, lineIdx - Math.floor(LOG_VISIBLE_ROWS / 2)));
		}
		this.cursorIndex = lineIdx - this.scrollOffset;
	}

	handleDetailInput(data: string): void {
		if (matchesKey(data, "escape")) { this.closeDetail(); return; }
		const maxS = Math.max(0, this.detailLines.length - LOG_VISIBLE_ROWS);
		if (matchesKey(data, "up") || matchesKey(data, "k")) this.detailScroll = Math.max(0, this.detailScroll - 1);
		else if (matchesKey(data, "down") || matchesKey(data, "j")) this.detailScroll = Math.min(maxS, this.detailScroll + 1);
		else if (matchesKey(data, "pageup")) this.detailScroll = Math.max(0, this.detailScroll - LOG_VISIBLE_ROWS);
		else if (matchesKey(data, "pagedown")) this.detailScroll = Math.min(maxS, this.detailScroll + LOG_VISIBLE_ROWS);
		else if (matchesKey(data, "home")) this.detailScroll = 0;
		else if (matchesKey(data, "end")) this.detailScroll = maxS;
		this.cachedWidth = undefined;
		this.cachedRender = undefined;
	}

	invalidate(): void { this.cachedWidth = undefined; this.cachedRender = undefined; }

	render(width: number): string[] {
		if (this.cachedRender && this.cachedWidth === width) return this.cachedRender;
		if (this.detailActive) return this.renderDetail(width);
		return this.renderList(width);
	}

	private renderList(width: number): string[] {
		const w = width;
		const innerW = w - 2;
		const row = makeLogRow(innerW);
		const emptyRow = makeLogEmpty(innerW);
		const divider = makeLogDivider(innerW);
		const center = makeLogCenter(innerW);

		// (Re-)load trace data at each render (handles live updates during session).
		// Subtract 3 from innerW: 2 for cursor prefix ("  " / "▶ ") + 1 for row's leading space.
		const contentW = innerW - 3;
		const data = loadTraceData(this.logFile, contentW);
		this.lines = data.lines;
		this.events = data.events;
		this.lineToEvent = buildLineToEvent(this.events, contentW);
		this.maxScroll = Math.max(0, this.lines.length - LOG_VISIBLE_ROWS);
		if (this.scrollOffset > this.maxScroll) this.scrollOffset = this.maxScroll;
		if (this.cursorIndex >= Math.min(LOG_VISIBLE_ROWS, this.lines.length - this.scrollOffset)) {
			this.cursorIndex = Math.max(0, Math.min(LOG_VISIBLE_ROWS - 1, this.lines.length - this.scrollOffset - 1));
		}

		const visible = this.lines.slice(this.scrollOffset, this.scrollOffset + LOG_VISIBLE_ROWS);
		while (visible.length < LOG_VISIBLE_ROWS) visible.push("");

		const result: string[] = [];
		const title = ` Advisor Trace (${this.events.length} events) `;
		const bl = innerW - visibleWidth(title);
		result.push(dim(`╭${"─".repeat(Math.floor(bl / 2))}${title}${"─".repeat(bl - Math.floor(bl / 2))}╮`));
		result.push(emptyRow());
		result.push(row(dim(this.logFile)));
		result.push(emptyRow());
		result.push(divider());
		for (let i = 0; i < visible.length; i++) {
			const isFocused = i === this.cursorIndex && visible[i].length > 0;
			const line = isFocused ? `${bold("▶")} ${visible[i]}` : `  ${visible[i]}`;
			result.push(row(line));
		}
		result.push(divider());
		result.push(row(dim(`${this.scrollOffset + 1}–${Math.min(this.scrollOffset + LOG_VISIBLE_ROWS, this.lines.length)}/${this.lines.length} lines`)));
		result.push(emptyRow());
		result.push(center(dim("↑↓/jk move by event  Enter detail  PgUp/PgDn  Home/End  r refresh  Esc close")));
		result.push(dim(`╰${"─".repeat(innerW)}╯`));

		this.cachedRender = result;
		this.cachedWidth = width;
		return result;
	}

	private renderDetail(width: number): string[] {
		const w = width;
		const innerW = w - 2;
		const row = makeLogRow(innerW);
		const emptyRow = makeLogEmpty(innerW);
		const divider = makeLogDivider(innerW);
		const center = makeLogCenter(innerW);

		// Word-wrap the response into lines
		const wrapWidth = innerW - 2;
		const rawLines = this.detailResponse.split("\n");
		const wrapped: string[] = [];
		for (const raw of rawLines) {
			if (raw.length === 0) { wrapped.push(""); continue; }
			let remaining = raw;
			while (remaining.length > wrapWidth) {
				wrapped.push(remaining.slice(0, wrapWidth));
				remaining = remaining.slice(wrapWidth);
			}
			wrapped.push(remaining);
		}
		this.detailLines = wrapped;

		const maxS = Math.max(0, wrapped.length - LOG_VISIBLE_ROWS);
		if (this.detailScroll > maxS) this.detailScroll = maxS;
		const visible = wrapped.slice(this.detailScroll, this.detailScroll + LOG_VISIBLE_ROWS);
		while (visible.length < LOG_VISIBLE_ROWS) visible.push("");

		const result: string[] = [];
		const title = ` Response: ${this.detailType} `;
		const bl = innerW - visibleWidth(title);
		result.push(dim(`╭${"─".repeat(Math.floor(bl / 2))}${title}${"─".repeat(bl - Math.floor(bl / 2))}╮`));
		result.push(emptyRow());
		for (const line of visible) result.push(row(` ${line}`));
		result.push(divider());
		result.push(row(dim(`${this.detailScroll + 1}–${Math.min(this.detailScroll + LOG_VISIBLE_ROWS, wrapped.length)}/${wrapped.length} lines`)));
		result.push(emptyRow());
		result.push(center(dim("↑↓/jk scroll  PgUp/PgDn  Home/End  Esc back")));
		result.push(dim(`╰${"─".repeat(innerW)}╯`));

		this.cachedRender = result;
		this.cachedWidth = width;
		return result;
	}
}

// @lat: [[lat#pi-omplike-advisor#/advisor log Command]]
async function showAdvisorLog(logFile: string, ctx: { ui: any }): Promise<void> {
	await (ctx.ui as any).custom<void>(
		(tui: TUI, _theme: unknown, _kb: unknown, done: () => void) => {
			const overlay = new AdvisorLogOverlay(logFile, done);
			return {
				render: (w: number) => overlay.render(w),
				invalidate: () => overlay.invalidate(),
				handleInput: (data: string) => {
					if (overlay.isDetailActive()) {
						overlay.handleDetailInput(data);
					} else {
						overlay.handleInput(data);
					}
					tui.requestRender();
				},
			};
		},
		{ overlay: true, overlayOptions: { anchor: "center", width: LOG_OVERLAY_WIDTH_PCT, minWidth: LOG_OVERLAY_MIN_WIDTH } },
	);
}
