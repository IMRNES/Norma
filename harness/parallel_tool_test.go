package harness

import (
	"encoding/json"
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

// TestParallelToolCallsKeepTheirOwnArguments is the regression test for the
// defect that produced the two dominant production tool errors:
//
//	invalid character '{' after top-level value   (two calls' JSON concatenated)
//	missing required property "…"                 (a call dispatched with "{}")
//
// Before the per-index buffers, the first block's arguments were written into
// the second block's buffer and the first block was dispatched empty.
func TestParallelToolCallsKeepTheirOwnArguments(t *testing.T) {
	m := &scriptedModel{turns: [][]llm.StreamEvent{
		parallelToolTurn(
			[3]string{"c1", "Bash", `{"command":"echo one"}`},
			[3]string{"c2", "Bash", `{"command":"echo two"}`},
		),
		textTurn("done"),
	}}
	in := QueryInput{
		Messages:       []llm.Message{llm.UserText("go")},
		Tools:          tool.NewRegistry(tool.NewBash()),
		PermissionMode: permission.ModeBypass,
		WorkingDir:     t.TempDir(),
	}
	term := drain(t, in, QueryDeps{CallModel: m.call})
	if term.Reason != ReasonCompleted {
		t.Fatalf("terminal=%+v", term)
	}

	// The assistant turn must carry both tool_use blocks, each with its own
	// complete, valid arguments.
	var got []llm.ContentBlock
	for _, msg := range term.Messages {
		for _, b := range msg.Content {
			if b.Type == llm.BlockToolUse {
				got = append(got, b)
			}
		}
	}
	if len(got) != 2 {
		t.Fatalf("tool_use blocks = %d, want 2: %+v", len(got), got)
	}
	want := []string{`{"command":"echo one"}`, `{"command":"echo two"}`}
	for i, b := range got {
		if b.ID != []string{"c1", "c2"}[i] {
			t.Errorf("block %d id = %q, want %q", i, b.ID, []string{"c1", "c2"}[i])
		}
		var v any
		if err := json.Unmarshal(b.Input, &v); err != nil {
			t.Fatalf("block %d input is not valid JSON (%v): %s", i, err, b.Input)
		}
		if string(b.Input) != want[i] {
			t.Errorf("block %d input = %s, want %s", i, b.Input, want[i])
		}
	}
}

// TestParallelToolCallsRunInCallOrder guards the ordering the flush queue
// preserves: even though block 1's arguments may complete first, tools must be
// dispatched in the order the model opened them.
func TestParallelToolCallsRunInCallOrder(t *testing.T) {
	m := &scriptedModel{turns: [][]llm.StreamEvent{
		parallelToolTurn(
			[3]string{"c1", "Bash", `{"command":"echo one"}`},
			[3]string{"c2", "Bash", `{"command":"echo two"}`},
		),
		textTurn("done"),
	}}
	in := QueryInput{
		Messages:       []llm.Message{llm.UserText("go")},
		Tools:          tool.NewRegistry(tool.NewBash()),
		PermissionMode: permission.ModeBypass,
		WorkingDir:     t.TempDir(),
	}
	term := drain(t, in, QueryDeps{CallModel: m.call})

	// Tool results are appended in dispatch order; each must answer its own call.
	var resultIDs []string
	for _, msg := range term.Messages {
		for _, b := range msg.Content {
			if b.Type == llm.BlockToolResult {
				resultIDs = append(resultIDs, b.ToolUseID)
			}
		}
	}
	if len(resultIDs) != 2 {
		t.Fatalf("tool results = %d, want 2: %+v", len(resultIDs), resultIDs)
	}
	if resultIDs[0] != "c1" || resultIDs[1] != "c2" {
		t.Errorf("result order = %v, want [c1 c2]", resultIDs)
	}
}

// TestSingleToolCallUnchanged pins the pre-existing single-call path: an
// adapter that never emits SEToolUseStop (the Responses API, Gemini's
// compatibility endpoint) must still dispatch its one call with full arguments.
func TestSingleToolCallUnchanged(t *testing.T) {
	m := &scriptedModel{turns: [][]llm.StreamEvent{
		toolTurn("c1", "Bash", `{"command":"echo hi"}`),
		textTurn("done"),
	}}
	in := QueryInput{
		Messages:       []llm.Message{llm.UserText("go")},
		Tools:          tool.NewRegistry(tool.NewBash()),
		PermissionMode: permission.ModeBypass,
		WorkingDir:     t.TempDir(),
	}
	term := drain(t, in, QueryDeps{CallModel: m.call})
	var got []llm.ContentBlock
	for _, msg := range term.Messages {
		for _, b := range msg.Content {
			if b.Type == llm.BlockToolUse {
				got = append(got, b)
			}
		}
	}
	if len(got) != 1 {
		t.Fatalf("tool_use blocks = %d, want 1", len(got))
	}
	if string(got[0].Input) != `{"command":"echo hi"}` {
		t.Errorf("input = %s", got[0].Input)
	}
}
