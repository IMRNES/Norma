package llm

import (
	"encoding/json"
	"testing"
)

// TestAccumulatorHoldsArgumentsThatArriveBeforeTheirStart pins that a fragment
// naming an index whose block has not started is held for that block rather
// than appended to the newest one. The OpenAI parser emits no start for a chunk
// carrying only `arguments`, so the previous fallback put one call's arguments
// onto another call's block — the same concatenation defect the per-index
// routing was added to fix.
func TestAccumulatorHoldsArgumentsThatArriveBeforeTheirStart(t *testing.T) {
	acc := NewAccumulator()
	acc.Add(StreamEvent{Type: SEToolUseStart, ToolID: "c0", ToolName: "Read", ToolIndex: 0})
	acc.Add(StreamEvent{Type: SEToolInputJSON, Text: `{"path":"a"}`, ToolIndex: 0})
	// c1's arguments arrive before its start.
	acc.Add(StreamEvent{Type: SEToolInputJSON, Text: `{"path":"b"}`, ToolIndex: 1})
	acc.Add(StreamEvent{Type: SEToolUseStart, ToolID: "c1", ToolName: "Read", ToolIndex: 1})
	acc.Add(StreamEvent{Type: SEMessageStop})

	want := map[string]string{"c0": "a", "c1": "b"}
	seen := 0
	for _, b := range acc.Message().Content {
		if b.Type != BlockToolUse {
			continue
		}
		seen++
		var got map[string]string
		if err := json.Unmarshal(b.Input, &got); err != nil {
			t.Errorf("%s input %q is not valid JSON: %v", b.ID, b.Input, err)
			continue
		}
		if got["path"] != want[b.ID] {
			t.Errorf("%s carries path %q, want %q (raw input %q)", b.ID, got["path"], want[b.ID], b.Input)
		}
	}
	if seen != 2 {
		t.Fatalf("got %d tool_use blocks, want 2", seen)
	}
}
