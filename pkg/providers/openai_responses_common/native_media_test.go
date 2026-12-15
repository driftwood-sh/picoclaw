package openai_responses_common

import (
	"encoding/json"
	"strings"
	"testing"

	"github.com/openai/openai-go/v3/responses"

	"github.com/sipeed/picoclaw/pkg/providers/nativemedia"
	"github.com/sipeed/picoclaw/pkg/providers/protocoltypes"
)

func mustJSON(t *testing.T, v any) string {
	t.Helper()
	raw, err := json.Marshal(v)
	if err != nil {
		t.Fatalf("Marshal: %v", err)
	}
	return string(raw)
}

func TestTranslateMessagesWithMedia_SendsNativeParts(t *testing.T) {
	videoRef := testLocalRef("video/mp4", "/ws/film.mp4")
	audioRef := testLocalRef("audio/mpeg", "/ws/call.mp3")
	unplacedRef := testLocalRef("audio/mpeg", "/ws/other.mp3")
	msgs := []protocoltypes.Message{
		{Role: "system", Content: "sys"},
		{Role: "user", Content: "[Loaded video and audio from tool result above]", Media: []string{
			videoRef, audioRef, unplacedRef,
		}},
	}
	parts := NativeMediaParts{
		videoRef: VideoReferencePart("film.mp4-0011aabb"),
		audioRef: AudioFilePart("file-abc"),
	}
	input, instructions, _ := Translate(msgs, TranslateOptions{ReplayModel: "gpt-6.3-astra", MediaParts: parts})
	if instructions != "sys" || len(input) != 1 {
		t.Fatalf("instructions = %q, len(input) = %d", instructions, len(input))
	}
	got := mustJSON(t, input[0])
	for _, want := range []string{
		`{"text":"[Loaded video and audio from tool result above]","type":"input_text"}`,
		`{"execution":"client","type":"input_video_reference","video_id":"film.mp4-0011aabb"}`,
		`{"file_id":"file-abc","type":"input_audio"}`,
	} {
		if !strings.Contains(got, want) {
			t.Fatalf("message JSON %s\nlacks %s", got, want)
		}
	}
	if strings.Contains(got, "other.mp3") || strings.Contains(got, "/ws/") {
		t.Fatalf("a local path leaked into the request: %s", got)
	}
}

func TestTranslateMessagesWithMedia_WithoutNativeMediaIsUnchanged(t *testing.T) {
	msgs := []protocoltypes.Message{
		{Role: "system", Content: "sys"},
		{Role: "user", Content: "look", Media: []string{"data:image/png;base64,AAAA"}},
		{Role: "assistant", Content: "ok", Phase: "final_answer"},
		{Role: "user", Content: "next"},
	}
	plain, plainInstr, plainStats := TranslateMessagesForModel(msgs, "m")
	withMedia, mediaInstr, mediaStats := Translate(
		msgs,
		TranslateOptions{ReplayModel: "m", MediaParts: NativeMediaParts{}},
	)
	if mustJSON(t, plain) != mustJSON(t, withMedia) || plainInstr != mediaInstr || plainStats != mediaStats {
		t.Fatalf("native media translation changed a request without native media:\n%s\n%s",
			mustJSON(t, plain), mustJSON(t, withMedia))
	}
	a, _ := TranslateMessages(msgs)
	b, _, _ := Translate(msgs, TranslateOptions{})
	if mustJSON(t, a) != mustJSON(t, b) {
		t.Fatal("Translate with no options differs from TranslateMessages")
	}
}

func TestTranslate_SystemAsDeveloperLeadsTheInput(t *testing.T) {
	msgs := []protocoltypes.Message{
		{
			Role:        "system",
			Content:     "You are the agent.",
			SystemParts: []protocoltypes.ContentBlock{{Type: "text", Text: "You are the agent."}},
		},
		{Role: "user", Content: "hi"},
	}
	input, instructions, _ := Translate(msgs, TranslateOptions{SystemAsDeveloper: true})
	if instructions != "" {
		t.Fatalf("instructions = %q, want none", instructions)
	}
	if got := mustJSON(
		t,
		input,
	); got != `[{"content":"You are the agent.","role":"developer"},{"content":"hi","role":"user"}]` {
		t.Fatalf("input = %s", got)
	}

	input, instructions, _ = Translate(msgs, TranslateOptions{})
	if instructions != "You are the agent." || mustJSON(t, input) != `[{"content":"hi","role":"user"}]` {
		t.Fatalf("default: instructions = %q, input = %s", instructions, mustJSON(t, input))
	}
}

func TestResponseUsage_SplitsCacheReadsAndWrites(t *testing.T) {
	tests := []struct {
		name string
		body string
		want protocoltypes.UsageInfo
	}{
		{
			// First call: gpt-6.3-astra writes the prefix to the cache. input_tokens includes the write.
			name: "write",
			body: `{"input_tokens":4451,"output_tokens":5,"total_tokens":4456,"input_tokens_details":{"cached_tokens":0,` +
				`"cache_write_tokens":4448,"cache_write_tokens_details":{"ttl_30m_tokens":4448,"ttl_12h_tokens":0}}}`,
			want: protocoltypes.UsageInfo{
				PromptTokens:             3,
				CompletionTokens:         5,
				TotalTokens:              4456,
				CacheCreationInputTokens: 4448,
			},
		},
		{
			name: "read",
			body: `{"input_tokens":4451,"output_tokens":5,"total_tokens":4456,"input_tokens_details":{"cached_tokens":4448,` +
				`"cache_write_tokens":0}}`,
			want: protocoltypes.UsageInfo{
				PromptTokens:         3,
				CompletionTokens:     5,
				TotalTokens:          4456,
				CacheReadInputTokens: 4448,
			},
		},
		{
			// Models that report no writes keep the old split.
			name: "no write field",
			body: `{"input_tokens":100,"output_tokens":5,"total_tokens":105,"input_tokens_details":{"cached_tokens":60}}`,
			want: protocoltypes.UsageInfo{
				PromptTokens:         40,
				CompletionTokens:     5,
				TotalTokens:          105,
				CacheReadInputTokens: 60,
			},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var resp responses.Response
			if err := json.Unmarshal(
				[]byte(`{"id":"r","object":"response","status":"completed","output":[],"usage":`+tt.body+`}`),
				&resp,
			); err != nil {
				t.Fatal(err)
			}
			got := ResponseUsage(&resp)
			if got == nil || *got != tt.want {
				t.Fatalf("ResponseUsage() = %+v, want %+v", got, tt.want)
			}
			if parsed := ParseResponseFromStruct(&resp); parsed.Usage == nil || *parsed.Usage != tt.want {
				t.Fatalf("parsed usage = %+v", parsed.Usage)
			}
		})
	}
	sum := AddUsage(&protocoltypes.UsageInfo{PromptTokens: 1, CacheCreationInputTokens: 2},
		&protocoltypes.UsageInfo{PromptTokens: 3, CacheReadInputTokens: 4, CacheCreationInputTokens: 5})
	if *sum != (protocoltypes.UsageInfo{PromptTokens: 4, CacheReadInputTokens: 4, CacheCreationInputTokens: 7}) {
		t.Fatalf("AddUsage() = %+v", sum)
	}
	if AddUsage(nil, nil) != nil {
		t.Fatal("AddUsage(nil, nil) != nil")
	}
}

func TestVideoReadToolIsClientExecuted(t *testing.T) {
	if got := mustJSON(t, VideoReadTool()); got != `{"type":"video_read","execution":"client"}` {
		t.Fatalf("VideoReadTool() = %s", got)
	}
}

const videoCallsResponse = `{
  "id": "resp_1", "object": "response", "status": "completed", "model": "gpt-6.3-astra",
  "output": [
    {"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "enc"},
    {"type": "video_metadata_call", "id": "vmc_1", "call_id": "call_m", "execution": "client", "video_id": "film"},
    {"type": "video_read_call", "id": "vrc_1", "call_id": "call_r", "execution": "client", "video_id": "film",
     "status": "completed", "start_seconds": 0.0, "end_seconds": 3.0, "modalities": ["audio", "frames"],
     "frames": {"crop": {"height": 434, "width": 250, "x": 1630, "y": 600}, "fps": 6.0,
                "size": {"height": 167, "width": 96}},
     "compression": 0.05},
    {"type": "video_read_call", "id": "vrc_2", "call_id": "call_s", "execution": "server", "file_id": "file-1",
     "start_seconds": 0.0, "end_seconds": 1.0, "modalities": ["frames"]}
  ],
  "usage": {"input_tokens": 10, "output_tokens": 2, "total_tokens": 12,
            "input_tokens_details": {"cached_tokens": 0}, "output_tokens_details": {"reasoning_tokens": 0}}
}`

func TestClientVideoCalls_ParsesClientCallsOnly(t *testing.T) {
	var resp responses.Response
	if err := json.Unmarshal([]byte(videoCallsResponse), &resp); err != nil {
		t.Fatal(err)
	}
	calls := ClientVideoCalls(resp.Output)
	if len(calls) != 2 {
		t.Fatalf("got %d client calls, want 2 (the server read is OpenAI's)", len(calls))
	}
	if calls[0].Type != VideoMetadataCallType || calls[0].CallID != "call_m" || calls[0].VideoID != "film" {
		t.Fatalf("metadata call = %+v", calls[0])
	}
	read := calls[1]
	if read.Type != VideoReadCallType || read.CallID != "call_r" || read.Read.EndSeconds != 3 ||
		read.Read.Frames == nil || read.Read.Frames.FPS != 6 || read.Read.Frames.Crop == nil ||
		read.Read.Frames.Crop.X != 1630 || read.Read.Frames.Size.Width != 96 ||
		len(read.Read.Modalities) != 2 {
		t.Fatalf("read call = %+v (frames %+v)", read, read.Read.Frames)
	}
	if HasFunctionCalls(resp.Output) {
		t.Fatal("HasFunctionCalls() = true for a response without function calls")
	}

	// The output goes back unchanged as input, the reasoning and the calls'
	// compression included.
	items := OutputAsInput(resp.Output)
	if len(items) != len(resp.Output) {
		t.Fatalf("OutputAsInput returned %d items, want %d", len(items), len(resp.Output))
	}
	for i, item := range items {
		var got, want map[string]any
		_ = json.Unmarshal([]byte(mustJSON(t, item)), &got)
		_ = json.Unmarshal([]byte(resp.Output[i].RawJSON()), &want)
		if mustJSON(t, got) != mustJSON(t, want) {
			t.Fatalf("item %d replayed as %v, want %v", i, got, want)
		}
	}
}

func TestVideoCallOutputs(t *testing.T) {
	meta := VideoMetadataOutput("call_m", nativemedia.Metadata{
		DurationSeconds: 12, Width: 1920, Height: 1080, SourceFPS: 30, HasAudio: true, HasVideo: true,
	})
	if got := mustJSON(t, meta); got != `{"call_id":"call_m","execution":"client","output":{"duration_seconds":12,`+
		`"width":1920,"height":1080,"source_fps":30,"has_audio":true},"type":"video_metadata_call_output"}` {
		t.Fatalf("VideoMetadataOutput = %s", got)
	}

	read := VideoReadOutput("call_r", nativemedia.ReadResult{
		Frames: []nativemedia.Frame{{TimestampSeconds: 1, ImageURL: "data:image/jpeg;base64,AA"}},
		Audio:  &nativemedia.AudioClip{StartSeconds: 1, AudioURL: "data:audio/wav;base64,BB"},
	})
	if got := mustJSON(t, read); got != `{"call_id":"call_r","execution":"client","output":{"frames":[`+
		`{"timestamp_seconds":1,"image_url":"data:image/jpeg;base64,AA"}],"audio":{"start_seconds":1,`+
		`"audio_url":"data:audio/wav;base64,BB"}},"status":"completed","type":"video_read_call_output"}` {
		t.Fatalf("VideoReadOutput = %s", got)
	}

	failure := VideoReadFailure("call_r", "too long")
	if got := mustJSON(t, failure); got != `{"call_id":"call_r","execution":"client","output":"too long",`+
		`"status":"completed","type":"video_read_call_output"}` {
		t.Fatalf("VideoReadFailure = %s", got)
	}
}

// The API takes at most 16 decimal places in a number of a replayed video
// call and its model writes 17 (compression 0.30000000000000004): the call
// goes back with at most 15, and a call that needs no change goes back byte
// for byte.
func TestOutputAsInput_ShortensTheNumbersOfVideoCalls(t *testing.T) {
	const body = `{"id":"r","object":"response","status":"completed","output":[` +
		`{"type":"video_read_call","id":"vrc_1","call_id":"call_r","execution":"client","video_id":"film",` +
		`"status":"completed","start_seconds":0.30000000000000004,"end_seconds":3,"modalities":["frames"],` +
		`"frames":{"fps":0.1,"crop":{"x":1,"y":2,"width":3,"height":4}},"compression":0.30000000000000004},` +
		`{"type":"video_read_call","id":"vrc_2","call_id":"call_s","execution":"client","video_id":"film",` +
		`"compression":0.05,"start_seconds":1.5},` +
		`{"type":"function_call","id":"fc","call_id":"call_f","name":"noop",` +
		`"arguments":"{\"x\":0.30000000000000004}"}` +
		`]}`
	var resp responses.Response
	if err := json.Unmarshal([]byte(body), &resp); err != nil {
		t.Fatal(err)
	}
	items := OutputAsInput(resp.Output)
	if len(items) != 3 {
		t.Fatalf("OutputAsInput returned %d items, want 3", len(items))
	}

	var long map[string]any
	if err := json.Unmarshal([]byte(mustJSON(t, items[0])), &long); err != nil {
		t.Fatal(err)
	}
	if long["compression"] != 0.3 || long["start_seconds"] != 0.3 || long["end_seconds"] != 3.0 ||
		long["video_id"] != "film" || long["call_id"] != "call_r" {
		t.Fatalf("long call replayed as %v", long)
	}
	if frames, _ := long["frames"].(map[string]any); frames["fps"] != 0.1 || frames["crop"] == nil {
		t.Fatalf("frames replayed as %v", long["frames"])
	}
	if got := mustJSON(t, items[0]); strings.Contains(got, "0000000000000004") {
		t.Fatalf("the call still has 17 decimals: %s", got)
	}

	// A call with short numbers, and an item that is not a video call, go
	// back exactly as the model wrote them.
	for i, want := range []string{resp.Output[1].RawJSON(), resp.Output[2].RawJSON()} {
		if got := mustJSON(t, items[i+1]); got != want {
			t.Fatalf("item %d replayed as %s, want %s", i+1, got, want)
		}
	}
}

// testLocalRef is a LocalRef of unknown duration.
func testLocalRef(mime, path string) string {
	return nativemedia.LocalRef(nativemedia.LocalMedia{MIME: mime, Path: path})
}
