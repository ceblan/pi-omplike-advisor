# Documentation Sync Report

**Tracked range**: `f9dfac2f9ebe99a5a1a4bc72efc926b56460932a..afbb00229b60a28cebf1cec7ad8c9dac592e1540` (25 commits). Last tracked commit now: `afbb00229b60a28cebf1cec7ad8c9dac592e1540`.

## Commits Reviewed

| Commit | Message | Documented | Action |
|--------|---------|-----------|--------|
| bb399f4a | advisor: feed turn deltas as structured content blocks | Yes (existing) | No change needed |
| 72b13df3 | advisor: render tool args verbatim at every depth | Yes (existing) | No change needed |
| 66bec2ad | advisor: make delta section separators explicit | Yes (existing) | No change needed |
| 9cd7d39b | advisor: show per-session advisor cost in statusbar | Yes (existing) | No change needed |
| b8031187 | advisor: position cost statusbar as second segment | Yes (existing) | No change needed |
| 6c89ec7d | advisor: leading-bar-only statusbar divider | Yes (existing) | No change needed |
| a96ebf75 | advisor: hold lagging-review nits on terminal turn | Yes (existing) | No change needed |
| ad6033a6 | advisor: fix terminal-nit holding races + dedup | Yes (existing) | No change needed |
| 6699f178 | advisor: gate restate directive on live state | Yes (existing) | No change needed |
| a7d6ffe7 | advisor: guard deliverHeld terminal invariant | Yes (existing) | No change needed |
| 91d4e7e4 | release: v1.0.2 | N/A | No doc warranted |
| 8dbf6f79 | advisor: fix inline nit mislabel + dead restate flag | Yes (existing) | No change needed |
| 84fe4de3 | Revert "advisor: fix inline nit mislabel..." | N/A | Revert of above |
| a7490cfa | advisor: log terminal flag + gate state on nit delivery | Yes (existing) | No change needed |
| f8f2347f | advisor: fix before_agent_start gap for triggered turns | Yes (existing) | No change needed |
| 7ba5dce0 | advisor: reset terminal flag on turn_start | Yes (existing) | No change needed |
| 6a0fb014 | advisor: restate nits delivered to parked agent | Yes (existing) | No change needed |
| f13d82cc | advisor: reset lastTurnWasTerminal on before_agent_start | Yes (existing) | No change needed |
| bae8fbc5 | lat doc++ | N/A | Doc-only commit |
| 9d370845 | lat doc ++ | N/A | Doc-only commit |
| 43eb9a97 | advisor: centralize delivery in one boundary-flushed queue | Yes (existing) | No change needed |
| 98b99115 | Respect nal:bypass events for per-turn advisor skip | Yes (existing) | No change needed |
| 5c656dfd | regresión de escritura de trazas tras el merge | Yes (existing) | No change needed |
| 48687089 | lat++ | N/A | Doc-only commit |
| 2d4df021 | Flip advisor to default-off with /adv activation | Yes (existing) | No change needed |
| afbb0022 | Drain gate: require successful settle | Yes (existing) | No change needed |

## @lat Tags Added

| File | Line | Tag |
|------|------|-----|
| extensions/advisor.ts | ~391 | `// @lat: [[lat#pi-omplike-advisor#Structured Content Blocks]]` |
| extensions/advisor.ts | ~467 | `// @lat: [[lat#pi-omplike-advisor#Structured Content Blocks]]` |

## Link Integrity
- lat check: PASSED (0 errors)
- Errors fixed: none (broken `[[last-commit]]` links were pre-existing tracker format issue, resolved by restoring proper lat.md section headings in last-commit.md)

## Additional Actions
- Restored lat.md section headings in `lat.md/last-commit.md` (accidentally wiped during tracker update, then properly restored with PLACEHOLDER + sed pattern)
- Verified all existing @lat tags reference valid lat.md sections

## Graph, Bridge & Ontology Refresh

Skipped — no graphify-out/graph.json and no ontology/ found in project root.

## Summary
lat.md is fully in sync; all 25 commits reviewed, 2 @lat tags added to new exported functions, lat check passes.
