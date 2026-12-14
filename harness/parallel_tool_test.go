package harness

import (
	"fmt"
	"testing"

	"github.com/Autumn-27/norma/llm"
	"github.com/Autumn-27/norma/permission"
	"github.com/Autumn-27/norma/tool"
)

// parallelToolTurn builds the event sequence Anthropic actually emits for a
// batch of parallel tool calls: every block is opened before any of their
// arguments stream, and each block's arguments are followed by that block's own
// content_block_stop. This ordering is taken from a real production response
// (START idx=1, START idx=2, DELTA idx=1, STOP idx=1, DELTA idx=2, STOP idx=2).
func parallelToolTurn(calls ...[3]string) []llm.StreamEvent {
	var evs []llm.StreamEvent
	for i, c := range calls {
		evs = append(evs, llm.StreamEvent{
			Type: llm.SEToolUseStart, ToolID: c[0], ToolName: c[1], ToolIndex: i,
		})
	}
	for i, c := range calls {
		evs = append(evs, llm.StreamEvent{
			Type: llm.SEToolInputJSON, Text: c[2], ToolIndex: i,
		})
		evs = append(evs, llm.StreamEvent{Type: llm.SEToolUseStop, ToolIndex: i})
	}
	evs = append(evs,
		llm.StreamEvent{Type: llm.SEMessageDelta, StopReason: "tool_use"},
		llm.StreamEvent{Type: llm.SEMessageStop},
	)
	return evs
}

// TestParallelToolCallsReachTheExecutorWithTheirOwnArguments is the regression
// test for the defect behind the two dominant production tool errors:
//
//	invalid character '{' after top-level value   (two calls' JSON concatenated)
//	missing required property "…"                 (a call dispatched with "{}")
//
// It asserts on what the tool executor actually received (recordingTool), not
// on Terminal.Messages: the accumulator keeps the right arguments even when the
// harness dispatches the wrong payload, so a term.Messages assertion passes
// against the broken loop and proves nothing.
func TestParallelToolCallsReachTheExecutorWithTheirOwnArguments(t *testing.T) {
	var got []string
	m := &scriptedModel{turns: [][]llm.StreamEvent{
		parallelToolTurn(
			[3]string{"c1", "probe", `{"command":"echo one"}`},
			[3]string{"c2", "probe", `{"command":"echo two"}`},
		),
		textTurn("done"),
	}}
	in := QueryInput{
		Messages:       []llm.Message{llm.UserText("go")},
		Tools:          tool.NewRegistry(recordingTool(&got)),
		PermissionMode: permission.ModeBypass,
		WorkingDir:     t.TempDir(),
	}
	term := drain(t, in, QueryDeps{CallModel: m.call})
	if term.Reason != ReasonCompleted {
		t.Fatalf("terminal=%+v", term)
	}

	want := []string{`{"command":"echo one"}`, `{"command":"echo two"}`}
	if fmt.Sprint(got) != fmt.Sprint(want) {
		t.Errorf("executor received %q, want %q", got, want)
	}
}

// TestSingleToolCallReachesTheExecutorUnchanged pins the pre-existing
// single-call path: an adapter that never emits SEToolUseStop (the Responses
// API, Gemini's compatibility endpoint) must still dispatch its one call with
// full arguments.
func TestSingleToolCallReachesTheExecutorUnchanged(t *testing.T) {
	var got []string
	m := &scriptedModel{turns: [][]llm.StreamEvent{
		toolTurn("c1", "probe", `{"command":"echo hi"}`),
		textTurn("done"),
	}}
	in := QueryInput{
		Messages:       []llm.Message{llm.UserText("go")},
		Tools:          tool.NewRegistry(recordingTool(&got)),
		PermissionMode: permission.ModeBypass,
		WorkingDir:     t.TempDir(),
	}
	drain(t, in, QueryDeps{CallModel: m.call})
	if len(got) != 1 || got[0] != `{"command":"echo hi"}` {
		t.Fatalf("executor received %q, want one call with its arguments", got)
	}
}

// TestIndexlessAdapterReachesTheExecutor covers the Responses API shape: every
// start and every argument delta carries no index (all zero) and the blocks are
// strictly sequential. Each call must reach the executor with its own arguments.
func TestIndexlessAdapterReachesTheExecutor(t *testing.T) {
	var got []string
	m := &scriptedModel{turns: [][]llm.StreamEvent{
		{
			{Type: llm.SEToolUseStart, ToolID: "c1", ToolName: "probe"},
			{Type: llm.SEToolInputJSON, Text: `{"command":`},
			{Type: llm.SEToolInputJSON, Text: `"echo one"}`},
			{Type: llm.SEToolUseStop},
			{Type: llm.SEToolUseStart, ToolID: "c2", ToolName: "probe"},
			{Type: llm.SEToolInputJSON, Text: `{"command":"echo two"}`},
			{Type: llm.SEToolUseStop},
			{Type: llm.SEMessageDelta, StopReason: "tool_use"},
			{Type: llm.SEMessageStop},
		},
		textTurn("done"),
	}}
	in := QueryInput{
		Messages:       []llm.Message{llm.UserText("go")},
		Tools:          tool.NewRegistry(recordingTool(&got)),
		PermissionMode: permission.ModeBypass,
		WorkingDir:     t.TempDir(),
	}
	drain(t, in, QueryDeps{CallModel: m.call})
	want := []string{`{"command":"echo one"}`, `{"command":"echo two"}`}
	if fmt.Sprint(got) != fmt.Sprint(want) {
		t.Errorf("executor received %q, want %q", got, want)
	}
}

// TestParallelToolCallsExecuteInCallOrder pins that dispatch follows the order
// the model opened the blocks, even when a later block's arguments complete
// first — the property the flush queue exists to preserve.
func TestParallelToolCallsExecuteInCallOrder(t *testing.T) {
	var got []string
	m := &scriptedModel{turns: [][]llm.StreamEvent{
		{
			{Type: llm.SEToolUseStart, ToolID: "c1", ToolName: "probe", ToolIndex: 0},
			{Type: llm.SEToolUseStart, ToolID: "c2", ToolName: "probe", ToolIndex: 1},
			{Type: llm.SEToolUseStart, ToolID: "c3", ToolName: "probe", ToolIndex: 2},
			// block 2's arguments complete first, then block 0, then block 1
			{Type: llm.SEToolInputJSON, Text: `{"command":"three"}`, ToolIndex: 2},
			{Type: llm.SEToolUseStop, ToolIndex: 2},
			{Type: llm.SEToolInputJSON, Text: `{"command":"one"}`, ToolIndex: 0},
			{Type: llm.SEToolUseStop, ToolIndex: 0},
			{Type: llm.SEToolInputJSON, Text: `{"command":"two"}`, ToolIndex: 1},
			{Type: llm.SEToolUseStop, ToolIndex: 1},
			{Type: llm.SEMessageDelta, StopReason: "tool_use"},
			{Type: llm.SEMessageStop},
		},
		textTurn("done"),
	}}
	in := QueryInput{
		Messages:       []llm.Message{llm.UserText("go")},
		Tools:          tool.NewRegistry(recordingTool(&got)),
		PermissionMode: permission.ModeBypass,
		WorkingDir:     t.TempDir(),
	}
	drain(t, in, QueryDeps{CallModel: m.call})
	want := []string{`{"command":"one"}`, `{"command":"two"}`, `{"command":"three"}`}
	if fmt.Sprint(got) != fmt.Sprint(want) {
		t.Errorf("executor order = %q, want %q (call order, not completion order)", got, want)
	}
}

// TestNonToolBlockStopDoesNotCloseAToolCall pins that only a stop naming an open
// tool block closes one. Anthropic emits content_block_stop for thinking and
// text blocks too, so an index that names no open tool block must be ignored;
// closing the most recent tool block instead dispatched it with the arguments
// it had so far — usually none, the "missing required property" symptom.
func TestNonToolBlockStopDoesNotCloseAToolCall(t *testing.T) {
	var got []string
	m := &scriptedModel{turns: [][]llm.StreamEvent{
		{
			{Type: llm.SEToolUseStart, ToolID: "c1", ToolName: "probe", ToolIndex: 0},
			{Type: llm.SEToolUseStart, ToolID: "c2", ToolName: "probe", ToolIndex: 1},
			// a text block at index 2 stops before either tool's arguments
			{Type: llm.SEToolUseStop, ToolIndex: 2},
			{Type: llm.SEToolInputJSON, Text: `{"command":"one"}`, ToolIndex: 0},
			{Type: llm.SEToolUseStop, ToolIndex: 0},
			{Type: llm.SEToolInputJSON, Text: `{"command":"two"}`, ToolIndex: 1},
			{Type: llm.SEToolUseStop, ToolIndex: 1},
			{Type: llm.SEMessageDelta, StopReason: "tool_use"},
			{Type: llm.SEMessageStop},
		},
		textTurn("done"),
	}}
	in := QueryInput{
		Messages:       []llm.Message{llm.UserText("go")},
		Tools:          tool.NewRegistry(recordingTool(&got)),
		PermissionMode: permission.ModeBypass,
		WorkingDir:     t.TempDir(),
	}
	drain(t, in, QueryDeps{CallModel: m.call})
	want := []string{`{"command":"one"}`, `{"command":"two"}`}
	if fmt.Sprint(got) != fmt.Sprint(want) {
		t.Errorf("executor received %q, want %q (a text block's stop must not close a tool call)", got, want)
	}
}

// TestArgumentsBeforeTheirStartStillReachTheCall pins that a fragment naming an
// index whose block has not opened is held for that block rather than written
// into another call's buffer. The OpenAI parser emits no start for a chunk
// carrying only `arguments`, and falling back to the newest open block put one
// call's arguments on another — the concatenation defect again.
func TestArgumentsBeforeTheirStartStillReachTheCall(t *testing.T) {
	var got []string
	m := &scriptedModel{turns: [][]llm.StreamEvent{
		{
			{Type: llm.SEToolUseStart, ToolID: "c1", ToolName: "probe", ToolIndex: 0},
			{Type: llm.SEToolInputJSON, Text: `{"command":"one"}`, ToolIndex: 0},
			{Type: llm.SEToolUseStop, ToolIndex: 0},
			{Type: llm.SEToolInputJSON, Text: `{"command":"two"}`, ToolIndex: 1},
			{Type: llm.SEToolUseStart, ToolID: "c2", ToolName: "probe", ToolIndex: 1},
			{Type: llm.SEToolUseStop, ToolIndex: 1},
			{Type: llm.SEMessageDelta, StopReason: "tool_use"},
			{Type: llm.SEMessageStop},
		},
		textTurn("done"),
	}}
	in := QueryInput{
		Messages:       []llm.Message{llm.UserText("go")},
		Tools:          tool.NewRegistry(recordingTool(&got)),
		PermissionMode: permission.ModeBypass,
		WorkingDir:     t.TempDir(),
	}
	drain(t, in, QueryDeps{CallModel: m.call})
	want := []string{`{"command":"one"}`, `{"command":"two"}`}
	if fmt.Sprint(got) != fmt.Sprint(want) {
		t.Errorf("executor received %q, want %q (a fragment must not land on another call)", got, want)
	}
}
