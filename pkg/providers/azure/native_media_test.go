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
	ref := testLocalRef("video/mp4", video)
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

	// Every request is its own usage record, cache writes included: the
	// response carries the last request's, and the earlier rounds' in order,
	// so each is priced on its own size.
	wantLast := protocoltypes.UsageInfo{
		PromptTokens:         700,
		CacheReadInputTokens: 200,
		CompletionTokens:     3,
		TotalTokens:          903,
	}
	if out.Usage == nil || *out.Usage != wantLast {
		t.Fatalf("usage = %+v, want the last request's %+v", out.Usage, wantLast)
	}
	wantEarlier := []protocoltypes.UsageInfo{
		{PromptTokens: 10, CacheCreationInputTokens: 90, CompletionTokens: 3, TotalTokens: 103},
		{PromptTokens: 100, CacheReadInputTokens: 100, CompletionTokens: 3, TotalTokens: 203},
	}
	if asJSON(out.EarlierRequestUsage) != asJSON(wantEarlier) {
		t.Fatalf("earlier requests = %+v, want %+v", out.EarlierRequestUsage, wantEarlier)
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
			Media:   []string{testLocalRef("video/mp4", video)},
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
		{Role: "user", Content: "x", Media: []string{testLocalRef("video/mp4", video)}},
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
			Media:   []string{testLocalRef("audio/mpeg", audio)},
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
	msgs := []Message{{Role: "user", Content: "x", Media: []string{testLocalRef("audio/x-wav", audio)}}}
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
		replyStatus(http.StatusBadRequest, `{"error":{"message":"Decoded audio exceeds 64 MiB.",`+
			`"type":"invalid_request_error","code":"audio_too_large","param":null}}`),
		replyJSON(response(textOutput("I could not hear it."), 5, 0)),
	)
	out, err := p.Chat(context.Background(), []Message{
		{Role: "user", Content: "x", Media: []string{testLocalRef("audio/mpeg", audio)}},
	}, functionTool, "gpt-6.3-astra", nativeOpts)
	if err != nil {
		t.Fatal(err)
	}
	if out.Content != "I could not hear it." || len(f.bodies) != 2 {
		t.Fatalf("content = %q after %d requests", out.Content, len(f.bodies))
	}
	retry := asJSON(f.bodies[1])
	if strings.Contains(retry, "input_audio") ||
		!strings.Contains(retry, "audio long.mp3 could not be given to you: Decoded audio exceeds 64 MiB.") {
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
		{Role: "user", Content: "x", Media: []string{testLocalRef("audio/mpeg", audio)}},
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

// testLocalRef is a LocalRef of unknown duration.
func testLocalRef(mime, path string) string {
	return nativemedia.LocalRef(nativemedia.LocalMedia{MIME: mime, Path: path})
}

// readCallReply is a response asking for one client video read.
func readCallReply(id string, inputTokens int, read map[string]any) func(w http.ResponseWriter) {
	call := map[string]any{
		"type": "video_read_call", "id": "vrc", "call_id": "call_read", "execution": "client", "video_id": id,
		"status": "completed", "compression": 0.05,
	}
	for k, v := range read {
		call[k] = v
	}
	return replyJSON(response([]map[string]any{call}, inputTokens, 0))
}

func lastOutput(body map[string]any) string {
	items := inputItems(body)
	return fmt.Sprint(items[len(items)-1]["output"])
}

func TestChat_ReadPastTheTokenBudgetIsRefusedBeforeDecoding(t *testing.T) {
	video := mediatest.Video(t, t.TempDir(), "clip.mp4", 2, true)
	id := videoID(video)
	scratch := t.TempDir()
	t.Setenv("TMPDIR", scratch) // where ExecuteRead would decode
	f, p := newFakeOpenAI(t,
		readCallReply(id, 1000, map[string]any{
			"start_seconds": 0, "end_seconds": 2, "modalities": []string{"frames", "audio"},
			"frames": map[string]any{"fps": 30, "size": map[string]any{"width": 1920, "height": 1080}},
		}),
		replyJSON(response(textOutput("I will read less."), 1200, 0)),
	)
	opts := map[string]any{
		nativemedia.OptionKey:           []string{"video"},
		nativemedia.ContextWindowOption: 40000,
	}
	out, err := p.Chat(context.Background(), []Message{
		{Role: "user", Content: "x", Media: []string{testLocalRef("video/mp4", video)}},
	}, functionTool, "gpt-6.3-astra", opts)
	if err != nil {
		t.Fatalf("Chat() error = %v; an oversized read must never fail the call", err)
	}
	if out.Content != "I will read less." {
		t.Fatalf("content = %q", out.Content)
	}
	refusal := lastOutput(f.bodies[1])
	for _, want := range []string{"would add about", "Ask for fewer frames", "at 1920x1080 a frame costs up to"} {
		if !strings.Contains(refusal, want) {
			t.Fatalf("refusal %q lacks %q", refusal, want)
		}
	}
	if entries, _ := os.ReadDir(scratch); len(entries) != 0 {
		t.Fatalf("the refused read was decoded: %d temp entries", len(entries))
	}
}

func TestChat_ReadsStayUnderTheLongContextLine(t *testing.T) {
	video := mediatest.Video(t, t.TempDir(), "clip.mp4", 1, false)
	f, p := newFakeOpenAI(t,
		// The request is already near OpenAI's 272K line, and no context
		// window is given: the line alone bounds the reads.
		readCallReply(videoID(video), 268000, map[string]any{
			"start_seconds": 0, "end_seconds": 1, "modalities": []string{"frames"},
			"frames": map[string]any{"fps": 1, "size": map[string]any{"width": 64, "height": 48}},
		}),
		replyJSON(response(textOutput("ok"), 268100, 0)),
	)
	if _, err := p.Chat(context.Background(), []Message{
		{Role: "user", Content: "x", Media: []string{testLocalRef("video/mp4", video)}},
	}, nil, "gpt-6.3-astra", map[string]any{nativemedia.OptionKey: []string{"video"}}); err != nil {
		t.Fatal(err)
	}
	if got := lastOutput(f.bodies[1]); !strings.Contains(got, "No room is left") ||
		!strings.Contains(got, "under 267904 input tokens") {
		t.Fatalf("read near the 272K line answered with %q", got)
	}
}

func TestChat_TurnAllowanceRefusesReads(t *testing.T) {
	video := mediatest.Video(t, t.TempDir(), "clip.mp4", 1, false)
	quota := nativemedia.NewReadQuota()
	quota.Take(nativemedia.MaxTurnReadTokens-10, 0)
	f, p := newFakeOpenAI(t,
		readCallReply(videoID(video), 1000, map[string]any{
			"start_seconds": 0, "end_seconds": 1, "modalities": []string{"frames"},
			"frames": map[string]any{"fps": 1, "size": map[string]any{"width": 64, "height": 48}},
		}),
		replyJSON(response(textOutput("ok"), 1100, 0)),
	)
	ctx := nativemedia.WithReadQuota(context.Background(), quota)
	if _, err := p.Chat(ctx, []Message{
		{Role: "user", Content: "x", Media: []string{testLocalRef("video/mp4", video)}},
	}, nil, "gpt-6.3-astra", nativeOpts); err != nil {
		t.Fatal(err)
	}
	if got := lastOutput(f.bodies[1]); !strings.Contains(got, "video allowance is nearly used up") {
		t.Fatalf("read past the turn allowance answered with %q", got)
	}
}

func TestChat_RefusedReadRoundIsSentAgainAsFailures(t *testing.T) {
	video := mediatest.Video(t, t.TempDir(), "clip.mp4", 1, true)
	tooLong := `{"error":{"message":"Your input exceeds the context window of this model.",` +
		`"type":"invalid_request_error","code":"context_length_exceeded","param":"input"}}`
	f, p := newFakeOpenAI(t,
		readCallReply(videoID(video), 1000, map[string]any{
			"start_seconds": 0, "end_seconds": 1, "modalities": []string{"frames", "audio"},
			"frames": map[string]any{"fps": 2, "size": map[string]any{"width": 64, "height": 48}},
		}),
		replyStatus(http.StatusBadRequest, tooLong),
		replyJSON(response(textOutput("answered without that read"), 1100, 0)),
	)
	out, err := p.Chat(context.Background(), []Message{
		{Role: "user", Content: "x", Media: []string{testLocalRef("video/mp4", video)}},
	}, functionTool, "gpt-6.3-astra", nativeOpts)
	if err != nil {
		t.Fatalf("Chat() error = %v; a refused read round must not reach the agent as an overflow", err)
	}
	if out.Content != "answered without that read" || len(f.bodies) != 3 {
		t.Fatalf("content = %q after %d requests", out.Content, len(f.bodies))
	}
	if got := lastOutput(f.bodies[2]); !strings.Contains(got, "could not be sent (Your input exceeds") {
		t.Fatalf("retried round answered with %q", got)
	}
}

func TestChat_ReadRoundRefusedTwiceAnswersWithoutTheVideo(t *testing.T) {
	video := mediatest.Video(t, t.TempDir(), "clip.mp4", 1, false)
	refused := `{"error":{"message":"Request too large.","type":"invalid_request_error","code":null,"param":null}}`
	f, p := newFakeOpenAI(t,
		readCallReply(videoID(video), 1000, map[string]any{
			"start_seconds": 0, "end_seconds": 1, "modalities": []string{"frames"},
			"frames": map[string]any{"fps": 1, "size": map[string]any{"width": 64, "height": 48}},
		}),
		replyStatus(http.StatusRequestEntityTooLarge, refused),
		replyStatus(http.StatusBadRequest, refused),
		replyJSON(response(textOutput("no video this time"), 900, 0)),
	)
	out, err := p.Chat(context.Background(), []Message{
		{Role: "user", Content: "x", Media: []string{testLocalRef("video/mp4", video)}},
	}, functionTool, "gpt-6.3-astra", nativeOpts)
	if err != nil {
		t.Fatalf("Chat() error = %v", err)
	}
	if out.Content != "no video this time" || len(f.bodies) != 4 {
		t.Fatalf("content = %q after %d requests", out.Content, len(f.bodies))
	}
	last := asJSON(f.bodies[3])
	if strings.Contains(last, "input_video_reference") || strings.Contains(last, "video_read_call") ||
		!strings.Contains(last, "video clip.mp4 could not be given to you: its reads could not be sent") {
		t.Fatalf("fallback request = %s", last)
	}
	// The read round that succeeded is still reported.
	if len(out.EarlierRequestUsage) != 1 {
		t.Fatalf("earlier requests = %+v, want the first round", out.EarlierRequestUsage)
	}
}

func TestNativeMediaRequestRejected(t *testing.T) {
	m := &nativeMediaRequest{native: 1, fileIDs: []string{"file-abc"}}
	tests := []struct {
		name   string
		status int
		body   string
		want   bool
	}{
		{
			"unreadable audio",
			400,
			`{"error":{"code":"invalid_audio_data","param":"input","message":"We couldn't read the audio input."}}`,
			true,
		},
		{"audio too large", 400, `{"error":{"code":"audio_too_large","message":"x"}}`, true},
		{"too long with media", 400, `{"error":{"code":"context_length_exceeded","message":"x"}}`, true},
		{
			"bad video id",
			400,
			`{"error":{"code":"empty_string","param":"input[0].content[0].video_id","message":"x"}}`,
			true,
		},
		{"bad file id", 400, `{"error":{"code":null,"param":"input[2].content[1].file_id","message":"x"}}`, true},
		{"expired upload", 404, `{"error":{"code":null,"message":"Files [file-abc] were not found"}}`, true},
		{"someone else's file", 404, `{"error":{"code":null,"message":"Files [file-zzz] were not found"}}`, false},
		{"bad reasoning replay mentioning a file", 400, `{"error":{"code":"invalid_encrypted_content",` +
			`"message":"The encrypted content for item rs_1 could not be verified (file mismatch)."}}`, false},
		{
			"other 400 mentioning audio",
			400,
			`{"error":{"code":"invalid_value","param":"tools[0]","message":"audio tool"}}`,
			false,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := m.rejected(tt.status, []byte(tt.body)); got != tt.want {
				t.Fatalf("rejected() = %v, want %v", got, tt.want)
			}
		})
	}
	none := &nativeMediaRequest{}
	if none.rejected(400, []byte(`{"error":{"code":"audio_too_large"}}`)) {
		t.Fatal("a request without native media blamed its media")
	}
}

func TestChat_ReplayRefusalMentioningAFileStillRetriesWithoutReplay(t *testing.T) {
	audio := filepath.Join(t.TempDir(), "call.mp3")
	if err := os.WriteFile(audio, []byte("ID3"), 0o644); err != nil {
		t.Fatal(err)
	}
	f, p := newFakeOpenAI(t,
		replyStatus(http.StatusBadRequest, `{"error":{"code":"invalid_encrypted_content","param":null,`+
			`"message":"The encrypted content for item rs_1 (file-1 context) could not be verified."}}`),
		replyJSON(response(textOutput("ok"), 5, 0)),
	)
	msgs := []Message{
		{Role: "user", Content: "x", Media: []string{testLocalRef("audio/mpeg", audio)}},
		{Role: "assistant", Content: "", ReasoningItems: []protocoltypes.ReasoningItem{
			{ID: "rs_1", EncryptedContent: "E", Model: "gpt-6.3-astra"},
		}, ToolCalls: []protocoltypes.ToolCall{{ID: "call_1", Name: "noop", Arguments: map[string]any{}}}},
		{Role: "tool", Content: "done", ToolCallID: "call_1"},
	}
	if _, err := p.Chat(context.Background(), msgs, functionTool, "gpt-6.3-astra", nativeOpts); err != nil {
		t.Fatal(err)
	}
	retry := asJSON(f.bodies[1])
	if strings.Contains(retry, "rs_1") || !strings.Contains(retry, `"file_id":"file-1"`) {
		t.Fatalf("retry dropped the media instead of the replay: %s", retry)
	}
}

func TestChat_ContextOverflowWithMediaIsRetriedWithoutIt(t *testing.T) {
	video := mediatest.Video(t, t.TempDir(), "clip.mp4", 1, false)
	f, p := newFakeOpenAI(
		t,
		replyStatus(
			http.StatusBadRequest,
			`{"error":{"message":"Your input exceeds the context window of this model.",`+
				`"type":"invalid_request_error","code":"context_length_exceeded","param":"input"}}`,
		),
		replyJSON(response(textOutput("ok"), 5, 0)),
	)
	if _, err := p.Chat(context.Background(), []Message{
		{Role: "user", Content: "x", Media: []string{testLocalRef("video/mp4", video)}},
	}, functionTool, "gpt-6.3-astra", nativeOpts); err != nil {
		t.Fatalf("Chat() error = %v; media must not send the agent into history compaction", err)
	}
	retry := asJSON(f.bodies[1])
	if strings.Contains(retry, "input_video_reference") ||
		!strings.Contains(retry, "video clip.mp4 could not be given to you: Your input exceeds the context window") {
		t.Fatalf("retry = %s", retry)
	}
}

func TestChat_VideoGenerationFailure(t *testing.T) {
	video := mediatest.Video(t, t.TempDir(), "clip.mp4", 1, false)
	messages := []Message{
		{Role: "user", Content: "Finished clip:one", Media: []string{testLocalRef("video/mp4", video)}},
	}
	const invalid = `{"error":{"message":"The model produced invalid content. Consider modifying your prompt."}}`
	t.Run("generation failed with video", func(t *testing.T) {
		f, p := newFakeOpenAI(t,
			replyStatus(http.StatusInternalServerError, invalid),
			replyJSON(response(textOutput("Could not play it."), 5, 0)),
		)
		if _, err := p.Chat(t.Context(), messages, functionTool, "gpt-6.3-astra", nativeOpts); err != nil {
			t.Fatal(err)
		}
		if len(f.bodies) != 2 {
			t.Fatalf("expected one retry, got %d requests", len(f.bodies))
		}
		input := asJSON(f.bodies[1]["input"])
		if strings.Contains(input, "input_video_reference") || !strings.Contains(input, "Finished clip:one") ||
			!strings.Contains(input, "could not be given to you") {
			t.Fatalf("retry must keep the event and flag missing video: %s", input)
		}
	})
	for _, test := range []struct {
		name  string
		input []Message
		body  string
	}{
		{"unrelated server error", messages, `{"error":{"message":"Service unavailable"}}`},
		{"no video", []Message{{Role: "user", Content: "Hi"}}, invalid},
	} {
		t.Run(test.name, func(t *testing.T) {
			f, p := newFakeOpenAI(t, replyStatus(http.StatusInternalServerError, test.body))
			_, err := p.Chat(t.Context(), test.input, functionTool, "gpt-6.3-astra", nativeOpts)
			if err == nil || len(f.bodies) != 1 {
				t.Fatalf("expected normal provider error, got %v after %d requests", err, len(f.bodies))
			}
		})
	}
}
