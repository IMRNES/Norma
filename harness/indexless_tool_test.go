package harness

import (
	"testing"

	"github.com/Autumn-27/norma/llm"
	"github.com/Autumn-27/norma/permission"
	"github.com/Autumn-27/norma/tool"
)

// TestIndexlessAdapterSequentialToolCalls covers the Responses API shape: every
// tool_use start and every argument delta carries no index (all zero), and the
// blocks are strictly sequential — start, arguments, stop, start, arguments,
// stop. Each call must still receive its own arguments and be dispatched in
// order.
func TestIndexlessAdapterSequentialToolCalls(t *testing.T) {
	m := &scriptedModel{turns: [][]llm.StreamEvent{
		{
			{Type: llm.SEToolUseStart, ToolID: "c1", ToolName: "Bash"},
			{Type: llm.SEToolInputJSON, Text: `{"command":`},
			{Type: llm.SEToolInputJSON, Text: `"echo one"}`},
			{Type: llm.SEToolUseStop},
			{Type: llm.SEToolUseStart, ToolID: "c2", ToolName: "Bash"},
			{Type: llm.SEToolInputJSON, Text: `{"command":"echo two"}`},
			{Type: llm.SEToolUseStop},
			{Type: llm.SEMessageDelta, StopReason: "tool_use"},
			{Type: llm.SEMessageStop},
		},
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
	var got []llm.ContentBlock
	for _, msg := range term.Messages {
		for _, b := range msg.Content {
			if b.Type == llm.BlockToolUse {
				got = append(got, b)
			}
		}
	}
	if len(got) != 2 {
		t.Fatalf("tool_use blocks = %d, want 2", len(got))
	}
	want := []string{`{"command":"echo one"}`, `{"command":"echo two"}`}
	for i, b := range got {
		if b.ID != []string{"c1", "c2"}[i] {
			t.Errorf("block %d id = %q", i, b.ID)
		}
		if string(b.Input) != want[i] {
			t.Errorf("block %d input = %s, want %s", i, b.Input, want[i])
		}
	}
}
