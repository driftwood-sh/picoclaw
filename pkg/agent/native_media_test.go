package agent

import (
	"context"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/sipeed/picoclaw/pkg/bus"
	"github.com/sipeed/picoclaw/pkg/config"
	"github.com/sipeed/picoclaw/pkg/media"
	"github.com/sipeed/picoclaw/pkg/providers"
	"github.com/sipeed/picoclaw/pkg/providers/nativemedia"
	"github.com/sipeed/picoclaw/pkg/providers/nativemedia/mediatest"
)

func storeMediaFile(t *testing.T, store media.MediaStore, dir, name, contentType string) (string, string) {
	t.Helper()
	path := filepath.Join(dir, name)
	if err := os.WriteFile(path, []byte("not decoded by resolveMediaRefs"), 0o644); err != nil {
		t.Fatal(err)
	}
	ref, err := store.Store(path, media.MediaMeta{Filename: name, ContentType: contentType}, "test:"+name)
	if err != nil {
		t.Fatal(err)
	}
	return path, ref
}

func TestResolveMediaRefs_NativeMediaRidesInTheToolFollowUp(t *testing.T) {
	store := media.NewFileMediaStore()
	dir := t.TempDir()
	videoPath, videoRef := storeMediaFile(t, store, dir, "film.mp4", "video/mp4")
	audioPath, audioRef := storeMediaFile(t, store, dir, "call.mp3", "audio/mpeg")
	messages := []providers.Message{
		{Role: "user", Content: "watch and listen"},
		{Role: "assistant", Content: "loading"},
		toolResultPromptMessage("Video loaded: film.mp4\n[video: film.mp4]", "call_v", []string{videoRef}),
		toolResultPromptMessage("Audio loaded: call.mp3\n[audio: call.mp3]", "call_a", []string{audioRef}),
	}
	both := mediaTurn{nativeMedia: nativemedia.Kinds{Video: true, Audio: true}}

	result := resolveMediaRefs(messages, store, config.DefaultMaxMediaSize, 0, both)
	if len(result) != 5 {
		t.Fatalf("len(result) = %d, want 5 (one follow-up after the tool block)", len(result))
	}
	if !strings.Contains(result[2].Content, "[video:"+videoPath+"]") || len(result[2].Media) != 0 {
		t.Fatalf("tool message = %+v, want the path tag and no media", result[2])
	}
	followUp := result[4]
	want := []string{testLocalRef("video/mp4", videoPath), testLocalRef("audio/mpeg", audioPath)}
	if followUp.Role != "user" || followUp.Content != "[Loaded video and audio from tool result above]" ||
		!slices.Equal(followUp.Media, want) {
		t.Fatalf("follow-up = %+v", followUp)
	}

	// A model that takes only video gets only the video.
	videoOnly := mediaTurn{nativeMedia: nativemedia.Kinds{Video: true}}
	result = resolveMediaRefs(messages, store, config.DefaultMaxMediaSize, 0, videoOnly)
	if got := result[len(result)-1]; got.Content != "[Loaded video from tool result above]" ||
		!slices.Equal(got.Media, want[:1]) {
		t.Fatalf("video-only follow-up = %+v", got)
	}
}

func TestResolveMediaRefs_WithoutNativeMediaKeepsTodaysBehavior(t *testing.T) {
	store := media.NewFileMediaStore()
	dir := t.TempDir()
	videoPath, videoRef := storeMediaFile(t, store, dir, "film.mp4", "video/mp4")
	messages := []providers.Message{
		{Role: "user", Content: "watch"},
		toolResultPromptMessage("Video loaded\n[video: film.mp4]", "call_v", []string{videoRef}),
	}
	for _, turns := range [][]mediaTurn{nil, {{sessionKey: "s", turnID: "t"}}} {
		result := resolveMediaRefs(messages, store, config.DefaultMaxMediaSize, 0, turns...)
		if len(result) != 2 {
			t.Fatalf("len(result) = %d, want 2: no follow-up without native media", len(result))
		}
		if !strings.Contains(result[1].Content, "[video:"+videoPath+"]") {
			t.Fatalf("tool message = %q, want its path tag", result[1].Content)
		}
	}

	// A video from an earlier turn stays history, even for a native model.
	both := mediaTurn{nativeMedia: nativemedia.Kinds{Video: true, Audio: true}}
	result := resolveMediaRefs(messages, store, config.DefaultMaxMediaSize, 2, both)
	if len(result) != 2 {
		t.Fatalf("historical video produced a follow-up: %+v", result)
	}
}

func TestMessagesForNativeMedia(t *testing.T) {
	video := testLocalRef("video/mp4", "/ws/film.mp4")
	audio := testLocalRef("audio/mpeg", "/ws/call.mp3")
	messages := []providers.Message{
		{Role: "user", Content: "hi"},
		{Role: "user", Content: "[Loaded video and audio from tool result above]", Media: []string{video, audio}},
	}

	same := messagesForNativeMedia(messages, nativemedia.Kinds{Video: true, Audio: true}, "astra")
	if &same[0] != &messages[0] {
		t.Fatal("a model that takes everything got a copy")
	}

	got := messagesForNativeMedia(messages, nativemedia.Kinds{Video: true}, "astra")
	if !slices.Equal(got[1].Media, []string{video}) ||
		!strings.Contains(
			got[1].Content,
			"audio call.mp3 is not shown: the model answering now (astra) cannot take audio input",
		) {
		t.Fatalf("video-only = %+v", got[1])
	}
	if !slices.Equal(messages[1].Media, []string{video, audio}) {
		t.Fatal("messagesForNativeMedia mutated its input")
	}

	none := messagesForNativeMedia(messages, nativemedia.Kinds{}, "sol")
	if len(none[1].Media) != 0 || !strings.Contains(none[1].Content, "video film.mp4 is not shown") ||
		!strings.Contains(none[1].Content, "audio call.mp3 is not shown") {
		t.Fatalf("no native media = %+v", none[1])
	}

	plain := []providers.Message{{Role: "user", Content: "x", Media: []string{"data:image/png;base64,AA"}}}
	if out := messagesForNativeMedia(plain, nativemedia.Kinds{}, "sol"); &out[0] != &plain[0] {
		t.Fatal("messages without native media were copied")
	}
}

func TestToolsForNativeMedia(t *testing.T) {
	tools := []providers.ToolDefinition{
		{Type: "function", Function: providers.ToolFunctionDefinition{Name: "read_file"}},
		{Type: "function", Function: providers.ToolFunctionDefinition{Name: "load_media"}},
		{Type: "function", Function: providers.ToolFunctionDefinition{Name: "exec"}},
	}
	if got := toolsForNativeMedia(tools, nativemedia.Kinds{Audio: true}); len(got) != 3 {
		t.Fatalf("native model lost a tool: %d", len(got))
	}
	got := toolsForNativeMedia(tools, nativemedia.Kinds{})
	if len(got) != 2 || got[0].Function.Name != "read_file" || got[1].Function.Name != "exec" {
		t.Fatalf("tools for a model without native media = %+v", got)
	}
}

type nativeCapableProvider struct{ providers.LLMProvider }

func (nativeCapableProvider) SupportsNativeMedia() bool { return true }

func TestNativeMediaForCall(t *testing.T) {
	cfg := &config.ModelConfig{NativeMedia: []string{"video", "audio"}}
	if got := nativeMediaForCall(cfg, nativeCapableProvider{}); got != (nativemedia.Kinds{Video: true, Audio: true}) {
		t.Fatalf("declared + capable = %+v", got)
	}
	if got := nativeMediaForCall(cfg, &mockProvider{}); got.Any() {
		t.Fatalf("a provider that cannot send native media got %+v", got)
	}
	if got := nativeMediaForCall(&config.ModelConfig{}, nativeCapableProvider{}); got.Any() {
		t.Fatalf("an entry that declares nothing got %+v", got)
	}
	if got := nativeMediaForCall(nil, nativeCapableProvider{}); got.Any() {
		t.Fatalf("no model entry got %+v", got)
	}
}

func TestMessagesContainCurrentTurnImageMedia(t *testing.T) {
	native := []providers.Message{{Role: "user", Media: []string{testLocalRef("video/mp4", "/a.mp4")}}}
	if messagesContainCurrentTurnImageMedia(native) {
		t.Fatal("native video counted as image media")
	}
	if !messagesContainCurrentTurnMediaTurn(native) {
		t.Fatal("native video is still a media turn (it bypasses a light model)")
	}
	image := []providers.Message{{Role: "user", Media: []string{"data:image/png;base64,AA"}}}
	if !messagesContainCurrentTurnImageMedia(image) {
		t.Fatal("image not counted")
	}
}

// nativeMediaPlanner calls load_media on its first call and records what its
// next call is given.
type nativeMediaPlanner struct {
	mu        sync.Mutex
	path      string
	compare   []any
	calls     int
	toolNames [][]string
	messages  [][]providers.Message
	opts      []map[string]any
	uploads   []*nativemedia.Uploads
	quotas    []*nativemedia.ReadQuota
	answerErr error
	onSecond  func(ctx context.Context)
}

func (p *nativeMediaPlanner) Chat(
	ctx context.Context,
	messages []providers.Message,
	tools []providers.ToolDefinition,
	_ string,
	opts map[string]any,
) (*providers.LLMResponse, error) {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.calls++
	names := make([]string, 0, len(tools))
	for _, td := range tools {
		names = append(names, td.Function.Name)
	}
	p.toolNames = append(p.toolNames, names)
	p.messages = append(p.messages, append([]providers.Message(nil), messages...))
	p.opts = append(p.opts, opts)
	p.uploads = append(p.uploads, nativemedia.UploadsFromContext(ctx))
	p.quotas = append(p.quotas, nativemedia.ReadQuotaFromContext(ctx))
	if p.calls == 1 && p.compare != nil {
		return &providers.LLMResponse{ToolCalls: []providers.ToolCall{{
			ID: "call_look", Type: "function", Name: "look", Arguments: map[string]any{"sources": p.compare},
		}}}, nil
	}
	if p.calls == 1 {
		return &providers.LLMResponse{ToolCalls: []providers.ToolCall{{
			ID: "call_load_media", Type: "function", Name: "load_media",
			Arguments: map[string]any{"path": p.path},
		}}}, nil
	}
	if p.onSecond != nil {
		p.onSecond(ctx)
	}
	if p.answerErr != nil {
		return nil, p.answerErr
	}
	return &providers.LLMResponse{Content: "watched"}, nil
}

func (p *nativeMediaPlanner) GetDefaultModel() string { return "astra" }

func (p *nativeMediaPlanner) SupportsNativeMedia() bool { return true }

func nativeMediaConfig(workspace string, fallbacks ...string) *config.Config {
	return &config.Config{
		Agents: config.AgentsConfig{
			Defaults: config.AgentDefaults{
				Workspace:         workspace,
				ModelName:         "astra",
				ModelFallbacks:    fallbacks,
				MaxTokens:         4096,
				MaxToolIterations: 3,
			},
		},
		Tools: config.ToolsConfig{LoadMedia: config.LoadMediaConfig{Enabled: true}},
		ModelList: []*config.ModelConfig{
			{ModelName: "astra", Model: "openai/gpt-6.3-astra", NativeMedia: []string{"video", "audio"}},
			{ModelName: "sol", Model: "openai/gpt-6.2-sol"},
		},
	}
}

func runNativeMediaTurn(t *testing.T, al *AgentLoop) (string, error) {
	t.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), responseTimeout)
	defer cancel()
	return al.processMessage(ctx, testInboundMessage(bus.InboundMessage{
		Context: bus.InboundContext{
			Channel: "telegram", ChatID: "chat1", ChatType: "direct", SenderID: "user1", MessageID: "m1",
		},
		Content:    "watch the demo film",
		SessionKey: "agent:main:telegram:direct:user1",
	}))
}

func TestAgentLoop_LoadMediaGivesTheVideoToANativeModel(t *testing.T) {
	workspace := t.TempDir()
	video := mediatest.Video(t, workspace, "demo.mp4", 1, true)

	deleted := make(chan string, 1)
	planner := &nativeMediaPlanner{path: video, onSecond: func(ctx context.Context) {
		// Stand in for an audio upload made during the turn.
		_, _ = nativemedia.UploadsFromContext(ctx).FileID(ctx, "k",
			func(context.Context) (string, error) { return "file-turn", nil },
			func(_ context.Context, id string) error { deleted <- id; return nil })
	}}
	al := NewAgentLoop(nativeMediaConfig(workspace), bus.NewMessageBus(), planner)
	al.SetMediaStore(media.NewFileMediaStore())

	resp, err := runNativeMediaTurn(t, al)
	if err != nil {
		t.Fatalf("processMessage() error = %v", err)
	}
	if resp != "watched" || planner.calls != 2 {
		t.Fatalf("response = %q after %d calls", resp, planner.calls)
	}
	if !slices.Contains(planner.toolNames[0], "load_media") {
		t.Fatalf("tools = %q, want load_media", planner.toolNames[0])
	}
	if got := planner.opts[1][nativemedia.OptionKey]; !slices.Equal(got.([]string), []string{"video", "audio"}) {
		t.Fatalf("native_media option = %v", got)
	}
	// The agent's context window rides along, so the provider budgets the
	// video reads to stay under it.
	if got := planner.opts[1][nativemedia.ContextWindowOption]; got != 4096*4 {
		t.Fatalf("context window option = %v, want %d", got, 4096*4)
	}
	last := planner.messages[1][len(planner.messages[1])-1]
	if last.Content != "[Loaded video from tool result above]" || len(last.Media) != 1 {
		t.Fatalf("last message = %+v, want the video follow-up", last)
	}
	local, ok := nativemedia.ParseLocalRef(last.Media[0])
	if !ok || local.Kind != nativemedia.Video || local.Path != video || local.Seconds < 0.9 || local.Seconds > 1.1 {
		t.Fatalf("follow-up media = %+v (load_media's measured duration should ride along)", local)
	}
	if planner.uploads[1] == nil {
		t.Fatal("the turn carries no upload record for an audio-capable model")
	}
	// Every call of the turn draws on one video read allowance.
	if planner.quotas[0] == nil || planner.quotas[0] != planner.quotas[1] {
		t.Fatalf("read allowance per call = %p, %p; want one for the turn", planner.quotas[0], planner.quotas[1])
	}
	select {
	case id := <-deleted:
		if id != "file-turn" {
			t.Fatalf("deleted %q", id)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("the turn's upload was not deleted when the turn ended")
	}
}

func TestAgentLoop_FallbackWithoutNativeMediaGetsANote(t *testing.T) {
	workspace := t.TempDir()
	video := mediatest.Video(t, workspace, "demo.mp4", 1, false)

	planner := &nativeMediaPlanner{
		path:      video,
		answerErr: &providers.FailoverError{Reason: providers.FailoverRateLimit, Wrapped: os.ErrDeadlineExceeded},
	}
	al := NewAgentLoop(nativeMediaConfig(workspace, "sol"), bus.NewMessageBus(), planner)
	al.SetMediaStore(media.NewFileMediaStore())
	fallback := &nativeMediaFallbackProvider{content: "answered from the note"}
	agent := al.registry.GetDefaultAgent()
	agent.CandidateProviders[providers.ModelKey("openai", "gpt-6.2-sol")] = fallback

	resp, err := runNativeMediaTurn(t, al)
	if err != nil {
		t.Fatalf("processMessage() error = %v", err)
	}
	if resp != "answered from the note" {
		t.Fatalf("response = %q", resp)
	}
	if len(fallback.calls) == 0 {
		t.Fatal("fallback was never called")
	}
	call := fallback.calls[len(fallback.calls)-1]
	if _, ok := call.opts[nativemedia.OptionKey]; ok {
		t.Fatalf("fallback got the native_media option: %v", call.opts)
	}
	if slices.Contains(call.tools, "load_media") {
		t.Fatalf("fallback was offered load_media: %q", call.tools)
	}
	last := call.messages[len(call.messages)-1]
	if len(last.Media) != 0 || !strings.Contains(last.Content, "video demo.mp4 is not shown") {
		t.Fatalf("fallback's last message = %+v, want a note and no media", last)
	}
}

func TestAgentLoop_ModelWithoutNativeMediaHasNoLoadMedia(t *testing.T) {
	cfg := nativeMediaConfig(t.TempDir())
	cfg.Agents.Defaults.ModelName = "sol"
	planner := &nativeMediaPlanner{}
	al := NewAgentLoop(cfg, bus.NewMessageBus(), planner)
	agent := al.registry.GetDefaultAgent()
	if agent.NativeMedia.Any() {
		t.Fatalf("NativeMedia = %+v for a model without native_media", agent.NativeMedia)
	}
	if _, ok := agent.Tools.Get("load_media"); ok {
		t.Fatal("load_media registered for a model without native_media")
	}
}

type nativeMediaFallbackCall struct {
	messages []providers.Message
	tools    []string
	opts     map[string]any
}

type nativeMediaFallbackProvider struct {
	mu      sync.Mutex
	content string
	calls   []nativeMediaFallbackCall
}

func (p *nativeMediaFallbackProvider) Chat(
	_ context.Context,
	messages []providers.Message,
	tools []providers.ToolDefinition,
	_ string,
	opts map[string]any,
) (*providers.LLMResponse, error) {
	p.mu.Lock()
	defer p.mu.Unlock()
	names := make([]string, 0, len(tools))
	for _, td := range tools {
		names = append(names, td.Function.Name)
	}
	p.calls = append(p.calls, nativeMediaFallbackCall{messages: messages, tools: names, opts: opts})
	return &providers.LLMResponse{Content: p.content}, nil
}

func (p *nativeMediaFallbackProvider) GetDefaultModel() string { return "recording" }

// testLocalRef is a LocalRef of unknown duration.
func testLocalRef(mime, path string) string {
	return nativemedia.LocalRef(nativemedia.LocalMedia{MIME: mime, Path: path})
}

func TestResolveMediaRefs_NativeRefCarriesTheMeasuredDuration(t *testing.T) {
	store := media.NewFileMediaStore()
	dir := t.TempDir()
	path := filepath.Join(dir, "call.mp3")
	if err := os.WriteFile(path, []byte("ID3"), 0o644); err != nil {
		t.Fatal(err)
	}
	ref, err := store.Store(path, media.MediaMeta{ContentType: "audio/mpeg", DurationSeconds: 75.5}, "test:audio")
	if err != nil {
		t.Fatal(err)
	}
	messages := []providers.Message{
		{Role: "user", Content: "listen"},
		toolResultPromptMessage("Audio loaded\n[audio: call.mp3]", "call_a", []string{ref}),
	}
	result := resolveMediaRefs(messages, store, config.DefaultMaxMediaSize, 0,
		mediaTurn{nativeMedia: nativemedia.Kinds{Audio: true}})
	local, ok := nativemedia.ParseLocalRef(result[len(result)-1].Media[0])
	if !ok || local.Seconds != 75.5 {
		t.Fatalf("follow-up ref = %+v, want 75.5 s", local)
	}
	// The follow-up's token estimate is the audio's, not a flat media guess.
	if got, want := EstimateMessageTokens(result[len(result)-1]), nativemedia.AudioTokens(75.5); got < want {
		t.Fatalf("EstimateMessageTokens(audio follow-up) = %d, want at least %d", got, want)
	}
}

func TestApplyNativeMediaOption(t *testing.T) {
	opts := map[string]any{"max_tokens": 10}
	applyNativeMediaOption(opts, nativemedia.Kinds{Video: true}, 200000)
	if !slices.Equal(opts[nativemedia.OptionKey].([]string), []string{"video"}) ||
		opts[nativemedia.ContextWindowOption] != 200000 {
		t.Fatalf("opts = %v", opts)
	}
	applyNativeMediaOption(opts, nativemedia.Kinds{}, 200000)
	if _, ok := opts[nativemedia.OptionKey]; ok {
		t.Fatalf("a model without native media kept %v", opts)
	}
	if _, ok := opts[nativemedia.ContextWindowOption]; ok || len(opts) != 1 {
		t.Fatalf("a model without native media got extra options: %v", opts)
	}
}

// earlierRequestsProvider answers with the usage of three requests, as a
// native-media call with two video read rounds does.
type earlierRequestsProvider struct{}

func (earlierRequestsProvider) Chat(
	context.Context, []providers.Message, []providers.ToolDefinition, string, map[string]any,
) (*providers.LLMResponse, error) {
	return &providers.LLMResponse{
		Content:      "watched",
		FinishReason: "stop",
		Usage:        &providers.UsageInfo{PromptTokens: 300, TotalTokens: 310, CompletionTokens: 10},
		EarlierRequestUsage: []providers.UsageInfo{
			{PromptTokens: 100, TotalTokens: 105, CompletionTokens: 5},
			{PromptTokens: 200, TotalTokens: 205, CompletionTokens: 5},
		},
	}, nil
}

func (earlierRequestsProvider) GetDefaultModel() string { return "astra" }

type afterLLMRecorder struct {
	mu        sync.Mutex
	responses []providers.LLMResponse
}

func (h *afterLLMRecorder) BeforeLLM(
	_ context.Context, req *LLMHookRequest,
) (*LLMHookRequest, HookDecision, error) {
	return req, HookDecision{Action: HookActionContinue}, nil
}

func (h *afterLLMRecorder) AfterLLM(
	_ context.Context, resp *LLMHookResponse,
) (*LLMHookResponse, HookDecision, error) {
	h.mu.Lock()
	h.responses = append(h.responses, *resp.Response)
	h.mu.Unlock()
	return resp, HookDecision{Action: HookActionContinue}, nil
}

func TestAgentLoop_EachModelRequestIsReportedOnItsOwn(t *testing.T) {
	al := NewAgentLoop(nativeMediaConfig(t.TempDir()), bus.NewMessageBus(), earlierRequestsProvider{})
	recorder := &afterLLMRecorder{}
	if err := al.MountHook(NamedHook("usage-recorder", recorder)); err != nil {
		t.Fatal(err)
	}
	resp, err := runNativeMediaTurn(t, al)
	if err != nil || resp != "watched" {
		t.Fatalf("processMessage() = %q, %v", resp, err)
	}
	if len(recorder.responses) != 3 {
		t.Fatalf("after_llm ran %d times, want once per model request (3)", len(recorder.responses))
	}
	for i, want := range []int{100, 200, 300} {
		got := recorder.responses[i]
		if got.Usage == nil || got.Usage.PromptTokens != want {
			t.Fatalf("after_llm %d usage = %+v, want prompt %d", i, got.Usage, want)
		}
	}
	if recorder.responses[0].FinishReason != "video_read" || recorder.responses[2].Content != "watched" {
		t.Fatalf("after_llm responses = %+v", recorder.responses)
	}
}

func TestNativeLookComparisonAndPreview(t *testing.T) {
	dir := t.TempDir()
	first := mediatest.Video(t, dir, "first.mp4", 1, true)
	second := mediatest.Video(t, dir, "second.mp4", 2, false)
	cfg := nativeMediaConfig(dir)
	cfg.Tools.LoadImage.Enabled = true
	cfg.Tools.LoadMedia.Look = true
	cfg.Tools.LoadMedia.Resolver = []string{"sh", "-c", `test "$1" = clip:first && cat "$0"`, first}
	planner := &nativeMediaPlanner{compare: []any{first, "missing.mp4", second}}
	al := NewAgentLoop(cfg, bus.NewMessageBus(), planner)
	store := media.NewFileMediaStore()
	al.SetMediaStore(store)
	defer store.ReleaseAll("tool:load_media:pico_client:room")
	ctx, cancel := context.WithTimeout(t.Context(), responseTimeout)
	defer cancel()
	_, err := al.processMessage(ctx, testInboundMessage(bus.InboundMessage{
		Context: bus.InboundContext{
			Channel: "pico_client", ChatID: "room", ChatType: "direct", SenderID: "remote", MessageID: "m1",
			Raw: map[string]string{"media_refs": `["clip:first","/etc/invalid","clip:missing"]`},
		},
		Content: "Compare the two versions", SessionKey: "agent:main:pico_client:direct:remote",
	}))
	if err != nil || planner.calls != 2 {
		t.Fatalf("compare: %v after %d requests", err, planner.calls)
	}
	names := planner.toolNames[0]
	if !slices.Contains(names, "look") || slices.Contains(names, "load_media") || slices.Contains(names, "load_image") {
		t.Fatalf("wrong menu: %v", names)
	}
	initial := planner.messages[0][len(planner.messages[0])-1]
	if len(initial.Media) != 1 || !strings.Contains(initial.Content, "unavailable") {
		t.Fatalf("missing preview or warnings: %+v", initial)
	}
	if !strings.Contains(initial.Content, "clip:first") || strings.Contains(initial.Content, "[video:") ||
		strings.Contains(initial.Content, "look-clip-") {
		t.Fatalf("expected a source label without a second path or placeholder: %q", initial.Content)
	}
	if local, ok := nativemedia.ParseLocalRef(
		initial.Media[0],
	); !ok || local.Kind != nativemedia.Video ||
		local.Seconds < 0.9 {
		t.Fatal("preview not native")
	}
	last := planner.messages[1][len(planner.messages[1])-1]
	if len(last.Media) != 2 {
		t.Fatalf("missing comparison: %+v", last)
	}
	for i, path := range []string{first, second} {
		if local, ok := nativemedia.ParseLocalRef(last.Media[i]); !ok || local.Path != path {
			t.Fatalf("wrong order: %+v", last)
		}
	}
}

func TestNativeLookFallbackKeepsImages(t *testing.T) {
	defs := make([]providers.ToolDefinition, 0, 3)
	for _, name := range []string{"look", "load_media", "load_image"} {
		defs = append(
			defs,
			providers.ToolDefinition{Type: "function", Function: providers.ToolFunctionDefinition{Name: name}},
		)
	}
	got := toolsForNativeMedia(defs, nativemedia.Kinds{})
	if len(got) != 1 || got[0].Function.Name != "load_image" {
		t.Fatal(got)
	}
}
