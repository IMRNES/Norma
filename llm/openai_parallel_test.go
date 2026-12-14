package llm

import (
	"encoding/json"
	"testing"
)

// openAIChunk builds one OpenAI streaming chunk carrying tool_calls deltas.
func openAIChunk(t *testing.T, deltas ...map[string]any) string {
	t.Helper()
	ch := map[string]any{
		"choices": []any{map[string]any{"delta": map[string]any{"tool_calls": deltas}}},
	}
	b, err := json.Marshal(ch)
	if err != nil {
		t.Fatal(err)
	}
	return string(b)
}

// TestOpenAIParallelToolCallsKeepTheirOwnArguments pins the OpenAI adapter's
// parallel-call behaviour. Its wire format interleaves by index (each delta names
// the call it belongs to), which the accumulator must honour rather than
// appending everything to the most recently started block.
func TestOpenAIParallelToolCallsKeepTheirOwnArguments(t *testing.T) {
	frames := []string{
		openAIChunk(t, map[string]any{"index": 0, "id": "c1", "function": map[string]any{"name": "Bash", "arguments": `{"command":`}}),
		openAIChunk(t, map[string]any{"index": 1, "id": "c2", "function": map[string]any{"name": "Bash", "arguments": `{"command":`}}),
		openAIChunk(t, map[string]any{"index": 0, "function": map[string]any{"arguments": `"echo one"}`}}),
		openAIChunk(t, map[string]any{"index": 1, "function": map[string]any{"arguments": `"echo two"}`}}),
	}
	acc := NewAccumulator()
	for _, f := range frames {
		evs, _, _, _ := parseOpenAIFrame(f, map[int]bool{})
		for _, ev := range evs {
			acc.Add(ev)
		}
	}
	var got []ContentBlock
	for _, b := range acc.Message().Content {
		if b.Type == BlockToolUse {
			got = append(got, b)
		}
	}
	if len(got) != 2 {
		t.Fatalf("tool blocks = %d, want 2", len(got))
	}
	want := []string{`{"command":"echo one"}`, `{"command":"echo two"}`}
	for i, b := range got {
		if string(b.Input) != want[i] {
			t.Errorf("block %d input = %s, want %s", i, b.Input, want[i])
		}
	}
}
