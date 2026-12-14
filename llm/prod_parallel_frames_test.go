package llm

import (
	"encoding/json"
	"os"
	"strings"
	"testing"
)

// TestProductionParallelToolFrames assembles the real Anthropic SSE frames of
// every production response that carried two or more parallel tool_use blocks,
// through the actual frame parser and accumulator, and requires each call's
// arguments to match what the wire streamed for that block.
//
// The fixture is real `raw_response` text recorded by artex's llm_records,
// trimmed to the frames that carry tool-call structure (text and thinking deltas
// dropped, which changes no block boundary or argument byte).
//
// Asserting on json.Valid alone is not enough: Message() substitutes "{}" for an
// empty or invalid buffer, so a call whose arguments were lost or concatenated
// still looks parseable. The expected value is therefore rebuilt from the frames
// by block index, independently of the code under test.
func TestProductionParallelToolFrames(t *testing.T) {
	const path = "testdata/anthropic_parallel_tools.txt"
	data, err := os.ReadFile(path)
	if err != nil {
		t.Skipf("production fixture not present: %v", err)
	}
	recs := strings.Split(string(data), "\n@@RECORD@@\n")

	var responses, calls int
	for i, rec := range recs {
		acc := NewAccumulator()
		want := map[int]string{} // block index -> arguments, straight from the wire
		names := map[int]string{}
		var order []int
		for _, ln := range strings.Split(rec, "\n") {
			ln = strings.TrimSpace(ln)
			if !strings.HasPrefix(ln, "data:") {
				continue
			}
			pl := strings.TrimSpace(ln[5:])
			if pl == "" || pl == "[DONE]" {
				continue
			}
			var f struct {
				Type         string `json:"type"`
				Index        int    `json:"index"`
				ContentBlock struct {
					Type string `json:"type"`
					Name string `json:"name"`
				} `json:"content_block"`
				Delta struct {
					Type        string `json:"type"`
					PartialJSON string `json:"partial_json"`
				} `json:"delta"`
			}
			if json.Unmarshal([]byte(pl), &f) != nil {
				continue
			}
			switch f.Type {
			case "content_block_start":
				if f.ContentBlock.Type == "tool_use" {
					if _, seen := want[f.Index]; !seen {
						order = append(order, f.Index)
					}
					names[f.Index] = f.ContentBlock.Name
				}
			case "content_block_delta":
				if f.Delta.Type == "input_json_delta" {
					want[f.Index] += f.Delta.PartialJSON
				}
			}
			ev, ok, perr := parseAnthropicFrame(pl)
			if perr != nil || !ok {
				continue
			}
			acc.Add(ev)
		}
		if len(order) < 2 {
			continue
		}
		responses++

		var got []ContentBlock
		for _, b := range acc.Message().Content {
			if b.Type == BlockToolUse {
				got = append(got, b)
			}
		}
		if len(got) != len(order) {
			t.Fatalf("response %d: %d tool blocks, wire opened %d", i, len(got), len(order))
		}
		for k, idx := range order {
			calls++
			// Compare normalised JSON so key order/whitespace is irrelevant.
			var wantV, gotV any
			if err := json.Unmarshal([]byte(want[idx]), &wantV); err != nil {
				t.Fatalf("response %d block %d: fixture itself is invalid: %v", i, idx, err)
			}
			if err := json.Unmarshal(got[k].Input, &gotV); err != nil {
				t.Errorf("response %d block %d (%s): dispatched input is invalid JSON (%v): %.120s",
					i, idx, names[idx], err, string(got[k].Input))
				continue
			}
			if !jsonEqual(wantV, gotV) {
				t.Errorf("response %d block %d (%s): dispatched %s, wire carried %s",
					i, idx, names[idx], string(got[k].Input), want[idx])
			}
		}
	}
	if responses == 0 {
		t.Fatal("fixture held no parallel-tool responses; the test proved nothing")
	}
	t.Logf("parallel responses=%d calls=%d", responses, calls)
}

func jsonEqual(a, b any) bool {
	x, _ := json.Marshal(a)
	y, _ := json.Marshal(b)
	return string(x) == string(y)
}
