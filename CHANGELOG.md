# Changelog

All notable changes to this project are documented in this file. The format is
based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this
project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

Entries before v0.4.13 are summarised from their release tags; the versions in
that range were not all documented in full at the time.

## [Unreleased]

### Fixed

- **A stop for a thinking or text block closed the most recent tool call, and an argument fragment for a block that had not opened yet was written into another call's.** Two paths still let a call reach the executor with the wrong arguments, both found by review after the per-index routing above and both reproduced before being fixed. Anthropic emits `content_block_stop` for every block type, so a stop naming an index with no open tool block closed `last` — the newest tool block — and dispatched it with the arguments it had so far, usually none: the `missing required property` symptom. The stop now closes only a block it names. Separately, `parseOpenAIFrame` emits no start for a chunk carrying only `arguments`, so a fragment for an index whose block had not opened resolved to the newest open block and put one call's arguments on another's — the concatenation defect. Fragments are now held against their index and applied when the block starts. Both fallbacks were dead weight: an index-less adapter keys its block at index 0, so the lookup resolves without them. `llm.Accumulator` carried the same two shapes and is fixed the same way. Each fix has a test that fails without it (`harness/query.go`, `llm/accumulate.go`, `harness/parallel_tool_test.go`, `llm/accumulate_orphan_test.go`).

## [0.4.15] - 2026-12-14

### Fixed

- **The parallel tool-call tests asserted on the accumulator, not the executor, so they passed against the broken loop.** `llm.Accumulator.Message()` substitutes `{}` for an empty or invalid buffer, and `Terminal.Messages` is the accumulator's own view: it held the correct arguments even while the harness dispatched `{}` and a concatenated pair. The tests now record the input bytes the tool executor is handed, through the existing `recordingTool` helper, and reverting `harness/query.go` fails them with the production symptom verbatim — `executor received ["{}" "{\"command\":\"echo one\"}"]`. A three-block case pins dispatch order, since a later block's arguments can complete first while execution must still follow call order.

Cut as a new tag rather than moving v0.4.14: a published tag cannot be re-pointed without invalidating the `go.sum` hash of every module that already resolved it.

## [0.4.14] - 2026-12-14

### Fixed

- **Every parallel tool call ran with empty arguments, or with the next call's arguments concatenated onto its own.** The Anthropic streaming API opens every `tool_use` block *before* it streams any of their arguments:

  ```
  START idx=1 tool_use, START idx=2 tool_use,
  DELTA idx=1, STOP idx=1, DELTA idx=2, STOP idx=2
  ```

  The adapter dropped the frame's `index`, so the loop had only "the block I am building" and closed it whenever the next start arrived. Block 1 was therefore dispatched at `START idx=2` with an empty buffer (coerced to `{}`), and block 2's buffer received both calls' JSON concatenated. On recorded production responses, all 14 parallel calls across 6 responses were dispatched as `{}` instead of their real arguments.

### Added

- `SEToolUseStop` (`tool_use_stop`) — an explicit end-of-block-arguments event, emitted from Anthropic's `content_block_stop` and from the Responses API's `response.output_item.done` for a `function_call` item. Introduced as a new event rather than changing `SEToolInputJSON` semantics so index-less adapters keep their behaviour through the `ToolIndex == 0` / `toolPos[0]` / `last` fallbacks.

### Changed

- The Anthropic adapter parses the frame's `index` and carries `ToolIndex` on `SEToolUseStart` and `SEToolInputJSON`; the OpenAI adapter now carries the `tool_calls` index on argument deltas too (it already did on start).
- The accumulator routes an argument fragment to the block recorded for its index instead of appending to the last block, falling back to the last block when the index was never seen.
- The harness loop replaces its single buffer with one per block, keyed by index, and dispatches strictly from the head of the opened order so tools still run in the order the model called them. Index-less adapters fall back to the block in flight for both argument routing and the end signal.

### Tests

- `TestProductionParallelToolFrames` replays the recorded production frames (vendored under `llm/testdata`) and compares each call's arguments against what the wire carried per block, not just `json.Valid`. `TestOpenAIParallelToolCallsKeepTheirOwnArguments` pins the index-interleaved OpenAI shape.

## [0.4.13] - 2026-11-30

### Fixed

- Guard the shared tool context against concurrent access (`fix(harness)`).

## [0.4.4] - 2026-10-13

Merged three external fixes: usage reclamation from a zero baseline, Gemini `thought_signature` passthrough, and overflow-pointer/truncation alignment.

## [0.4.3] - 2026-09-29

Global fallback truncation for tool output — `harness` `execOne` routes every tool through an idempotent `CaptureOnce`, so no tool can overflow the context.

## [0.4.2] - 2026-09-28

Fix thinking/tool message reconstruction after a noa compaction being rejected by the provider (repeated 400s, blocked intents).

## [0.4.1] - 2026-09-19

Fix noa mis-counting context usage on long tasks, which caused repeated compaction and spinning.

## [0.4.0] - 2026-09-15

Noa: model-driven context compaction.

## [0.3.8] - 2026-09-12

`web_search`: add a DeepSeek backend.

## [0.3.7] - 2026-09-10

Trim the `shell_*` tool descriptions.

## [0.3.6] - 2026-09-09

`harness`: a wall-clock deadline interrupts a running tool and moves straight into wrap-up.

## [0.3.5] - 2026-09-09

`llm`: retry count and interval are configurable.

## [0.3.4] - 2026-09-07

`mcp`: MCP tool output gains `Capture` truncation and spill-to-disk.

## [0.3.3] - 2026-08-31

`llm`: OpenAI output cap supports `max_completion_tokens`.

## [0.3.2] - 2026-08-27

`compaction`: edge cases for the `MessagesForAPI` pairing fix.

## [0.3.1] - 2026-08-25

`reasoning_content` round-trip fix, and the OpenAI Responses API format (`FormatOpenAIResponses`).

## [0.3.0] - 2026-08-25

True non-streaming support (`Provider.Complete`).

## [0.2.9] - 2026-08-14

`compaction`: restructured into the micro/auto/reactive mechanisms.

## [0.2.8] - 2026-08-11

Prevent an empty assistant message from triggering a provider 400; default output raised from 8192 to 32768.

## [0.2.7] - 2026-07-25

`llm`: fix token-usage double-counting (Anthropic input/cache counted twice) and unify OpenAI-style input semantics.

## [0.2.6] - 2026-07-25

`grep`: 1:1 parameters with a ripgrep backend, plus a Go fallback.

## [0.2.5] - 2026-07-25

`tool`: mark `Capture` spill output with a persisted-output tag.

## [0.2.4] - 2026-07-25

`todo`: re-surface the todo list as a throttled system-reminder.

## [0.2.3] - 2026-07-25

Windows PowerShell shell, and paging for `Read` truncation.

## [0.2.2] - 2026-07-25

`webfetch`: reject static-asset URLs (`.js`, `.css`, images, fonts, media).

## [0.2.1] - 2026-07-25

Tighten the WebFetch/WebSearch tool descriptions and drop redundant prompts.

## [0.2.0] - 2026-07-25

Skills survive context compaction.
