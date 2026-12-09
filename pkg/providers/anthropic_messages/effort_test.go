// PicoClaw - Ultra-lightweight personal AI agent
// License: MIT
//
// Copyright (c) 2026 PicoClaw contributors

package anthropicmessages

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"reflect"
	"testing"
)

// A model entry's thinking_level becomes output_config.effort, and only the
// Messages API's own effort values are sent. No thinking parameter is ever
// sent: Opus 5.5 rejects both {type: "disabled"} and budget_tokens.
func TestBuildRequestBody_Effort(t *testing.T) {
	tests := []struct {
		name       string
		level      any // nil: no thinking_level in the options
		wantEffort string
	}{
		{name: "no thinking_level sends no effort", level: nil},
		{name: "low", level: "low", wantEffort: "low"},
		{name: "medium", level: "medium", wantEffort: "medium"},
		{name: "high", level: "high", wantEffort: "high"},
		{name: "xhigh", level: "xhigh", wantEffort: "xhigh"},
		{name: "max", level: "max", wantEffort: "max"},
		{name: "case and spaces are normalized", level: " High ", wantEffort: "high"},
		{name: "off sends no effort", level: "off"},
		{name: "adaptive sends no effort", level: "adaptive"},
		{name: "empty sends no effort", level: ""},
		{name: "unknown level sends no effort", level: "extreme"},
		{name: "non-string level sends no effort", level: 3},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			options := map[string]any{"max_tokens": 1024}
			if tt.level != nil {
				options["thinking_level"] = tt.level
			}
			got, err := buildRequestBody(
				[]Message{{Role: "user", Content: "hi"}},
				nil,
				"claude-opus-5-5",
				options,
			)
			if err != nil {
				t.Fatalf("buildRequestBody() error: %v", err)
			}

			if _, ok := got["thinking"]; ok {
				t.Fatalf("thinking = %v, want no thinking parameter", got["thinking"])
			}
			if _, ok := got["effort"]; ok {
				t.Fatalf("effort sent at the top level: %v", got["effort"])
			}

			outputConfig, hasOutputConfig := got["output_config"]
			if tt.wantEffort == "" {
				if hasOutputConfig {
					t.Fatalf("output_config = %v, want none", outputConfig)
				}
				return
			}
			want := map[string]any{"effort": tt.wantEffort}
			if !reflect.DeepEqual(outputConfig, want) {
				t.Fatalf("output_config = %#v, want %#v", outputConfig, want)
			}
		})
	}
}

func TestProviderSupportsThinking(t *testing.T) {
	if !NewProvider("k", "https://api.example.com", "").SupportsThinking() {
		t.Fatal("SupportsThinking() = false, want true")
	}
}

// The request that goes over the wire carries the effort inside
// output_config, and nothing else about thinking.
func TestProviderChat_SendsEffortOnTheWire(t *testing.T) {
	tests := []struct {
		name    string
		options map[string]any
		want    map[string]any // the request's output_config; nil: absent
	}{
		{
			name:    "thinking_level high",
			options: map[string]any{"max_tokens": 1024, "thinking_level": "high"},
			want:    map[string]any{"effort": "high"},
		},
		{
			name:    "no thinking_level",
			options: map[string]any{"max_tokens": 1024},
			want:    nil,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var body map[string]any
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				raw, err := io.ReadAll(r.Body)
				if err != nil {
					t.Errorf("reading request body: %v", err)
				}
				if err := json.Unmarshal(raw, &body); err != nil {
					t.Errorf("request body is not JSON: %v", err)
				}
				w.Header().Set("Content-Type", "application/json")
				_, _ = w.Write([]byte(`{"id":"msg_1","type":"message","role":"assistant",` +
					`"content":[{"type":"text","text":"ok"}],"stop_reason":"end_turn",` +
					`"model":"claude-opus-5-5","usage":{"input_tokens":1,"output_tokens":1}}`))
			}))
			defer server.Close()

			provider := NewProvider("test-key", server.URL, "")
			resp, err := provider.Chat(
				context.Background(),
				[]Message{{Role: "user", Content: "hi"}},
				nil,
				"claude-opus-5-5",
				tt.options,
			)
			if err != nil {
				t.Fatalf("Chat() error: %v", err)
			}
			if resp.Content != "ok" {
				t.Fatalf("Chat() content = %q, want %q", resp.Content, "ok")
			}

			if _, ok := body["thinking"]; ok {
				t.Fatalf("request sent thinking = %v, want none", body["thinking"])
			}
			got, ok := body["output_config"]
			if tt.want == nil {
				if ok {
					t.Fatalf("request sent output_config = %v, want none", got)
				}
				return
			}
			if !reflect.DeepEqual(got, tt.want) {
				t.Fatalf("request output_config = %#v, want %#v", got, tt.want)
			}
		})
	}
}
