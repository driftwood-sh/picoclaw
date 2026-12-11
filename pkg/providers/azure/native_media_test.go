package azure

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"

	"github.com/sipeed/picoclaw/pkg/providers/nativemedia"
	"github.com/sipeed/picoclaw/pkg/providers/nativemedia/mediatest"
	"github.com/sipeed/picoclaw/pkg/providers/protocoltypes"
)

// fakeOpenAI serves the Files API and the Responses API: each /responses
// request gets the next scripted reply.
type fakeOpenAI struct {
	t       *testing.T
	mu      sync.Mutex
	replies []func(w http.ResponseWriter)
	bodies  []map[string]any
	uploads []map[string]string
	deleted []string
	nextID  int
}

func newFakeOpenAI(t *testing.T, replies ...func(w http.ResponseWriter)) (*fakeOpenAI, *Provider) {
	t.Helper()
	f := &fakeOpenAI{t: t, replies: replies}
	server := httptest.NewServer(http.HandlerFunc(f.serve))
	t.Cleanup(server.Close)
	return f, NewProvider("sk-test", server.URL, "", "", WithResponsesAPIPath("v1/responses"))
}

func (f *fakeOpenAI) serve(w http.ResponseWriter, r *http.Request) {
	f.mu.Lock()
	defer f.mu.Unlock()
	if r.Header.Get("Authorization") != "Bearer sk-test" {
		f.t.Errorf("%s %s without the bearer token", r.Method, r.URL.Path)
	}
	switch {
	case r.Method == http.MethodPost && r.URL.Path == "/v1/files":
		if err := r.ParseMultipartForm(32 << 20); err != nil {
			f.t.Errorf("upload is not multipart: %v", err)
		}
		fields := map[string]string{}
		for k, v := range r.MultipartForm.Value {
			fields[k] = v[0]
		}
		file, header, err := r.FormFile("file")
		if err != nil {
			f.t.Errorf("upload has no file: %v", err)
		} else {
			data, _ := io.ReadAll(file)
			fields["filename"] = header.Filename
			fields["content_type"] = header.Header.Get("Content-Type")
			fields["size"] = fmt.Sprint(len(data))
		}
		f.uploads = append(f.uploads, fields)
		f.nextID++
		_ = json.NewEncoder(w).Encode(map[string]any{"id": fmt.Sprintf("file-%d", f.nextID), "object": "file"})
	case r.Method == http.MethodDelete && strings.HasPrefix(r.URL.Path, "/v1/files/"):
		f.deleted = append(f.deleted, strings.TrimPrefix(r.URL.Path, "/v1/files/"))
		_ = json.NewEncoder(w).Encode(map[string]any{"deleted": true})
	case r.Method == http.MethodPost && r.URL.Path == "/v1/responses":
		var body map[string]any
		_ = json.NewDecoder(r.Body).Decode(&body)
		f.bodies = append(f.bodies, body)
		if len(f.replies) == 0 {
			f.t.Errorf("unexpected request %d to /v1/responses", len(f.bodies))
			w.WriteHeader(http.StatusInternalServerError)
			return
		}
		reply := f.replies[0]
		f.replies = f.replies[1:]
		reply(w)
	default:
		f.t.Errorf("unexpected %s %s", r.Method, r.URL.Path)
		w.WriteHeader(http.StatusNotFound)
	}
}

func replyJSON(body map[string]any) func(w http.ResponseWriter) {
	return func(w http.ResponseWriter) {
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(body)
	}
}

func replyStatus(status int, body string) func(w http.ResponseWriter) {
	return func(w http.ResponseWriter) {
		w.WriteHeader(status)
		_, _ = io.WriteString(w, body)
	}
}

func response(output []map[string]any, inputTokens, cached int) map[string]any {
	return map[string]any{
		"id": "resp", "object": "response", "status": "completed", "output": output,
		"usage": map[string]any{
			"input_tokens": inputTokens, "output_tokens": 3, "total_tokens": inputTokens + 3,
			"input_tokens_details": map[string]any{"cached_tokens": cached},
		},
	}
}

// withCacheWrite reports n of a response's input tokens as cache writes.
func withCacheWrite(body map[string]any, n int) map[string]any {
	usage := body["usage"].(map[string]any)
	usage["input_tokens_details"].(map[string]any)["cache_write_tokens"] = n
	return body
}

func textOutput(text string) []map[string]any {
	return []map[string]any{{
		"type": "message", "id": "msg", "role": "assistant",
		"content": []map[string]any{{"type": "output_text", "text": text}},
	}}
}

func toolsOf(body map[string]any) []string {
	tools, _ := body["tools"].([]any)
	types := make([]string, 0, len(tools))
	for _, tool := range tools {
		m, _ := tool.(map[string]any)
		name, _ := m["name"].(string)
		types = append(types, fmt.Sprint(m["type"], ":", name, ":", m["execution"]))
	}
	return types
}

func asJSON(v any) string {
	raw, _ := json.Marshal(v)
	return string(raw)
}

var nativeOpts = map[string]any{nativemedia.OptionKey: []string{"video", "audio"}}

var functionTool = []ToolDefinition{{
	Type: "function",
	Function: protocoltypes.ToolFunctionDefinition{
		Name: "noop", Description: "Does nothing.", Parameters: map[string]any{"type": "object"},
	},
}}

func TestChat_WithoutNativeMediaSendsNoVideoTool(t *testing.T) {
	f, p := newFakeOpenAI(t, replyJSON(response(textOutput("hi"), 5, 0)))
	_, err := p.Chat(context.Background(), []Message{{Role: "user", Content: "hi"}}, functionTool,
		"gpt-6.2-sol", map[string]any{})
	if err != nil {
		t.Fatal(err)
	}
	if got := toolsOf(f.bodies[0]); len(got) != 1 || got[0] != "function:noop:<nil>" {
		t.Fatalf("tools = %q, want only the function tool", got)
	}
}

func TestChat_NativeVideoModelDeclaresVideoReadWithFunctionTools(t *testing.T) {
	f, p := newFakeOpenAI(t, replyJSON(response(textOutput("hi"), 5, 0)))
	if _, err := p.Chat(context.Background(), []Message{{Role: "user", Content: "hi"}}, functionTool,
		"gpt-6.3-astra", nativeOpts); err != nil {
		t.Fatal(err)
	}
	// Declared with every function-tool request, video or not, so the
	// cached prompt prefix does not change when a video appears.
	want := []string{"function:noop:<nil>", "video_read::client"}
	if got := toolsOf(f.bodies[0]); asJSON(got) != asJSON(want) {
		t.Fatalf("tools = %q, want %q", got, want)
	}
}

func TestChat_ServesClientVideoReadsUntilTheModelAnswers(t *testing.T) {
	video := mediatest.Video(t, t.TempDir(), "demo film.mp4", 2, true)
	ref := nativemedia.LocalRef("video/mp4", video)
	id := videoID(video)

	f, p := newFakeOpenAI(t,
		replyJSON(withCacheWrite(response([]map[string]any{
			{"type": "reasoning", "id": "rs_1", "summary": []any{}, "encrypted_content": "E1"},
			{
				"type":      "video_metadata_call",
				"id":        "vmc_1",
				"call_id":   "call_meta",
				"execution": "client",
				"video_id":  id,
			},
		}, 100, 0), 90)),
		replyJSON(response([]map[string]any{{
			"type": "video_read_call", "id": "vrc_1", "call_id": "call_read", "execution": "client", "video_id": id,
			"status": "completed", "start_seconds": 0, "end_seconds": 2, "modalities": []string{"frames", "audio"},
			"frames": map[string]any{"fps": 1, "size": map[string]any{"width": 64, "height": 48}}, "compression": 0.05,
		}}, 200, 100)),
		replyJSON(response(textOutput("A test pattern with a tone."), 900, 200)),
	)
	messages := []Message{
		{Role: "user", Content: "watch it"},
		{Role: "user", Content: "[Loaded video from tool result above]", Media: []string{ref}},
	}
	out, err := p.Chat(context.Background(), messages, functionTool, "gpt-6.3-astra", nativeOpts)
	if err != nil {
		t.Fatal(err)
	}
	if out.Content != "A test pattern with a tone." {
		t.Fatalf("content = %q", out.Content)
	}
	if len(f.bodies) != 3 {
		t.Fatalf("made %d requests, want 3", len(f.bodies))
	}
	first := asJSON(f.bodies[0])
	if !strings.Contains(first, `"type":"input_video_reference"`) || !strings.Contains(first, `"video_id":"`+id+`"`) ||
		strings.Contains(first, video) {
		t.Fatalf("first request does not reference the video (or leaks its path): %s", first)
	}

	// Round 2: everything before, the model's output, and the metadata.
	second := inputItems(f.bodies[1])
	last := second[len(second)-1]
	if last["type"] != "video_metadata_call_output" || last["call_id"] != "call_meta" {
		t.Fatalf("round 2 ends with %v, want the metadata output", last)
	}
	meta, _ := last["output"].(map[string]any)
	if meta["width"] != float64(320) || meta["has_audio"] != true {
		t.Fatalf("metadata = %v", meta)
	}
	if second[len(second)-3]["encrypted_content"] != "E1" {
		t.Fatalf("round 2 does not replay the model's reasoning before its call: %v", second[len(second)-3])
	}

	// Round 3: the read's frames and audio.
	third := inputItems(f.bodies[2])
	readOut := third[len(third)-1]
	if readOut["type"] != "video_read_call_output" || readOut["status"] != "completed" {
		t.Fatalf("round 3 ends with %v", readOut)
	}
	payload, _ := readOut["output"].(map[string]any)
	frames, _ := payload["frames"].([]any)
	audio, _ := payload["audio"].(map[string]any)
	if len(frames) != 2 || audio == nil ||
		!strings.HasPrefix(fmt.Sprint(audio["audio_url"]), "data:audio/wav;base64,") {
		t.Fatalf("read output has %d frames and audio %v", len(frames), audio != nil)
	}
	for _, body := range f.bodies {
		if got := toolsOf(body); asJSON(got) != asJSON([]string{"function:noop:<nil>", "video_read::client"}) {
			t.Fatalf("tools changed between rounds: %q", got)
		}
	}

	// Usage covers every round, cache writes included, so spend is not
	// undercounted.
	want := protocoltypes.UsageInfo{
		PromptTokens: 810, CacheReadInputTokens: 300, CacheCreationInputTokens: 90,
		CompletionTokens: 9, TotalTokens: 1209,
	}
	if out.Usage == nil || *out.Usage != want {
		t.Fatalf("usage = %+v, want %+v (the three rounds summed)", out.Usage, want)
	}
}

func TestChat_VideoReadsBesideFunctionCallsReturnTheFunctionCalls(t *testing.T) {
	video := mediatest.Video(t, t.TempDir(), "clip.mp4", 1, false)
	f, p := newFakeOpenAI(t, replyJSON(response([]map[string]any{
		{
			"type":      "video_metadata_call",
			"id":        "vmc",
			"call_id":   "call_meta",
			"execution": "client",
			"video_id":  videoID(video),
		},
		{"type": "function_call", "id": "fc", "call_id": "call_fn", "name": "noop", "arguments": "{}"},
	}, 10, 0)))
	out, err := p.Chat(context.Background(), []Message{
		{
			Role:    "user",
			Content: "[Loaded video from tool result above]",
			Media:   []string{nativemedia.LocalRef("video/mp4", video)},
		},
	}, functionTool, "gpt-6.3-astra", nativeOpts)
	if err != nil {
		t.Fatal(err)
	}
	if len(f.bodies) != 1 || len(out.ToolCalls) != 1 || out.ToolCalls[0].Name != "noop" {
		t.Fatalf(
			"requests = %d, tool calls = %+v; want the function call back after one request",
			len(f.bodies),
			out.ToolCalls,
		)
	}
}

func TestChat_UnknownVideoIDGetsAnExplanation(t *testing.T) {
	video := mediatest.Video(t, t.TempDir(), "clip.mp4", 1, false)
	f, p := newFakeOpenAI(t,
		replyJSON(response([]map[string]any{
			{
				"type":      "video_metadata_call",
				"id":        "vmc",
				"call_id":   "call_meta",
				"execution": "client",
				"video_id":  "nope",
			},
		}, 10, 0)),
		replyJSON(response(textOutput("ok"), 10, 0)),
	)
	if _, err := p.Chat(context.Background(), []Message{
		{Role: "user", Content: "x", Media: []string{nativemedia.LocalRef("video/mp4", video)}},
	}, nil, "gpt-6.3-astra", nativeOpts); err != nil {
		t.Fatal(err)
	}
	items := inputItems(f.bodies[1])
	if out := items[len(items)-1]["output"]; !strings.Contains(fmt.Sprint(out), `no video with id "nope"`) {
		t.Fatalf("unknown video answered with %v", out)
	}
	// Without function tools the video still needs its tool.
	if got := toolsOf(f.bodies[0]); asJSON(got) != asJSON([]string{"video_read::client"}) {
		t.Fatalf("tools = %q", got)
	}
}

func TestChat_AudioIsUploadedReferencedAndDeletedAfterTheCall(t *testing.T) {
	dir := t.TempDir()
	audio := filepath.Join(dir, "call.mp3")
	if err := os.WriteFile(audio, []byte("ID3 fake mp3 bytes"), 0o644); err != nil {
		t.Fatal(err)
	}
	f, p := newFakeOpenAI(t, replyJSON(response(textOutput("heard"), 5, 0)))
	_, err := p.Chat(context.Background(), []Message{
		{
			Role:    "user",
			Content: "[Loaded audio from tool result above]",
			Media:   []string{nativemedia.LocalRef("audio/mpeg", audio)},
		},
	}, functionTool, "gpt-6.3-astra", nativeOpts)
	if err != nil {
		t.Fatal(err)
	}
	if len(f.uploads) != 1 {
		t.Fatalf("uploads = %d, want 1", len(f.uploads))
	}
	up := f.uploads[0]
	if up["purpose"] != "user_data" || up["expires_after[anchor]"] != "created_at" ||
		up["expires_after[seconds]"] != "3600" || up["content_type"] != "audio/mpeg" ||
		up["filename"] != "picoclaw-call.mp3" || up["size"] != "18" {
		t.Fatalf("upload = %v", up)
	}
	if body := asJSON(f.bodies[0]); !strings.Contains(body, `{"file_id":"file-1","type":"input_audio"}`) {
		t.Fatalf("request does not carry the audio: %s", body)
	}
	// Outside an agent turn the call deletes its own uploads.
	if len(f.deleted) != 1 || f.deleted[0] != "file-1" {
		t.Fatalf("deleted = %q, want [file-1]", f.deleted)
	}
}

func TestChat_AudioUploadedOncePerTurnAndDeletedAtClose(t *testing.T) {
	audio := filepath.Join(t.TempDir(), "call.wav")
	if err := os.WriteFile(audio, []byte("RIFF fake wav"), 0o644); err != nil {
		t.Fatal(err)
	}
	f, p := newFakeOpenAI(t,
		replyJSON(response(textOutput("one"), 5, 0)),
		replyJSON(response(textOutput("two"), 5, 0)),
	)
	uploads := nativemedia.NewUploads()
	ctx := nativemedia.WithUploads(context.Background(), uploads)
	msgs := []Message{{Role: "user", Content: "x", Media: []string{nativemedia.LocalRef("audio/x-wav", audio)}}}
	for i := 0; i < 2; i++ {
		if _, err := p.Chat(ctx, msgs, nil, "gpt-6.3-astra", nativeOpts); err != nil {
			t.Fatal(err)
		}
	}
	if len(f.uploads) != 1 || len(f.deleted) != 0 {
		t.Fatalf("uploads = %d, deleted = %d; want one upload kept for the turn", len(f.uploads), len(f.deleted))
	}
	if asJSON(f.bodies[0]["input"]) != asJSON(f.bodies[1]["input"]) {
		t.Fatal("the second call of the turn did not reuse the same file reference")
	}
	if n, err := uploads.Close(context.Background()); n != 1 || err != nil {
		t.Fatalf("Close() = %d, %v", n, err)
	}
	if len(f.deleted) != 1 {
		t.Fatalf("deleted = %q after the turn closed", f.deleted)
	}
}

func TestChat_RejectedMediaIsRetriedAsANote(t *testing.T) {
	audio := filepath.Join(t.TempDir(), "long.mp3")
	if err := os.WriteFile(audio, []byte("ID3"), 0o644); err != nil {
		t.Fatal(err)
	}
	f, p := newFakeOpenAI(t,
		replyStatus(http.StatusBadRequest,
			`{"error":{"message":"audio_too_large: decoded audio exceeds 64 MiB","type":"invalid_request_error"}}`),
		replyJSON(response(textOutput("I could not hear it."), 5, 0)),
	)
	out, err := p.Chat(context.Background(), []Message{
		{Role: "user", Content: "x", Media: []string{nativemedia.LocalRef("audio/mpeg", audio)}},
	}, functionTool, "gpt-6.3-astra", nativeOpts)
	if err != nil {
		t.Fatal(err)
	}
	if out.Content != "I could not hear it." || len(f.bodies) != 2 {
		t.Fatalf("content = %q after %d requests", out.Content, len(f.bodies))
	}
	retry := asJSON(f.bodies[1])
	if strings.Contains(retry, "input_audio") ||
		!strings.Contains(retry, "audio long.mp3 could not be given to you: audio_too_large") {
		t.Fatalf("retry = %s", retry)
	}
}

func TestChat_UndeclaredKindBecomesANote(t *testing.T) {
	audio := filepath.Join(t.TempDir(), "call.mp3")
	if err := os.WriteFile(audio, []byte("ID3"), 0o644); err != nil {
		t.Fatal(err)
	}
	f, p := newFakeOpenAI(t, replyJSON(response(textOutput("ok"), 5, 0)))
	_, err := p.Chat(context.Background(), []Message{
		{Role: "user", Content: "x", Media: []string{nativemedia.LocalRef("audio/mpeg", audio)}},
	}, nil, "gpt-6.3-astra", map[string]any{nativemedia.OptionKey: []string{"video"}})
	if err != nil {
		t.Fatal(err)
	}
	if len(f.uploads) != 0 || !strings.Contains(asJSON(f.bodies[0]), "audio call.mp3 is not shown") {
		t.Fatalf("uploads = %d, body = %s", len(f.uploads), asJSON(f.bodies[0]))
	}
}

func TestVideoIDIsStableAndDistinct(t *testing.T) {
	a := videoID("/ws/a/film (final).mp4")
	if a != videoID("/ws/a/film (final).mp4") {
		t.Fatal("videoID is not stable")
	}
	if a == videoID("/ws/b/film (final).mp4") {
		t.Fatal("two files with one name got one id")
	}
	if !strings.HasPrefix(a, "film_final_.mp4-") {
		t.Fatalf("videoID = %q", a)
	}
}

func TestProviderSupportsNativeMedia(t *testing.T) {
	if !NewProvider("k", "https://api.openai.com", "", "").SupportsNativeMedia() {
		t.Fatal("SupportsNativeMedia() = false")
	}
}

func TestChat_SystemPromptPlacement(t *testing.T) {
	msgs := []Message{
		{Role: "system", Content: "You are the agent."},
		{Role: "user", Content: "hi"},
	}
	// Default (older models): the top-level instructions.
	f, p := newFakeOpenAI(t, replyJSON(response(textOutput("ok"), 5, 0)))
	if _, err := p.Chat(context.Background(), msgs, nil, "gpt-6.1-sol", nil); err != nil {
		t.Fatal(err)
	}
	if f.bodies[0]["instructions"] != "You are the agent." ||
		asJSON(f.bodies[0]["input"]) != `[{"content":"hi","role":"user"}]` {
		t.Fatalf(
			"default request: instructions = %v, input = %s",
			f.bodies[0]["instructions"],
			asJSON(f.bodies[0]["input"]),
		)
	}

	// gpt-6.2-sol and gpt-6.3-astra never cache instructions: the system
	// prompt leads the input as a developer message, in the cached prefix.
	f, p = newFakeOpenAI(t, replyJSON(response(textOutput("ok"), 5, 0)))
	WithSystemAsDeveloperMessage(true)(p)
	if _, err := p.Chat(context.Background(), msgs, nil, "gpt-6.3-astra", nil); err != nil {
		t.Fatal(err)
	}
	if _, ok := f.bodies[0]["instructions"]; ok {
		t.Fatalf("instructions sent with the developer placement: %v", f.bodies[0]["instructions"])
	}
	if got := asJSON(
		f.bodies[0]["input"],
	); got != `[{"content":"You are the agent.","role":"developer"},{"content":"hi","role":"user"}]` {
		t.Fatalf("input = %s", got)
	}
}
