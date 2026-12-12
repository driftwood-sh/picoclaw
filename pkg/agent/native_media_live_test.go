//go:build astra_live

// Live check of native media against OpenAI's gpt-6.3-astra, through the
// real config, provider and agent loop. It spends real money (about $0.10),
// so it only runs with the astra_live build tag and an API key:
//
//	OPENAI_API_KEY=... ASTRA_LIVE_VIDEO=/path/film.mp4 ASTRA_LIVE_AUDIO=/path/clip.mp3 \
//	  go test -tags goolm,stdjson,astra_live -run TestAstraLive -v ./pkg/agent/

package agent

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/sipeed/picoclaw/pkg/bus"
	"github.com/sipeed/picoclaw/pkg/config"
	"github.com/sipeed/picoclaw/pkg/media"
	"github.com/sipeed/picoclaw/pkg/providers"
)

// usageRecorder forwards to the real provider and adds up its usage.
type usageRecorder struct {
	providers.LLMProvider
	mu                              sync.Mutex
	calls                           int
	prompt, cached, written, output int
	largest                         int // the largest request's input tokens
}

func (u *usageRecorder) Chat(
	ctx context.Context,
	messages []providers.Message,
	tools []providers.ToolDefinition,
	model string,
	opts map[string]any,
) (*providers.LLMResponse, error) {
	resp, err := u.LLMProvider.Chat(ctx, messages, tools, model, opts)
	if resp != nil && resp.Usage != nil {
		u.mu.Lock()
		for _, usage := range append(append([]providers.UsageInfo(nil), resp.EarlierRequestUsage...), *resp.Usage) {
			u.calls++
			u.prompt += usage.PromptTokens
			u.cached += usage.CacheReadInputTokens
			u.written += usage.CacheCreationInputTokens
			u.output += usage.CompletionTokens
			if in := usage.PromptTokens + usage.CacheReadInputTokens + usage.CacheCreationInputTokens; in > u.largest {
				u.largest = in
			}
		}
		u.mu.Unlock()
	}
	return resp, err
}

func (u *usageRecorder) SupportsThinking() bool {
	tc, ok := u.LLMProvider.(providers.ThinkingCapable)
	return ok && tc.SupportsThinking()
}

func (u *usageRecorder) SupportsNativeMedia() bool {
	return providerSupportsNativeMedia(u.LLMProvider)
}

// costUSD prices the usage at gpt-6.3-astra's short-context Standard rates
// (per 1M tokens: input $8, cached input $0.40, 30-minute cache write $10,
// output $40).
func (u *usageRecorder) costUSD() float64 {
	return (float64(u.prompt)*8 + float64(u.cached)*0.4 + float64(u.written)*10 + float64(u.output)*40) / 1e6
}

func TestAstraLive_WatchesVideoAndHearsAudio(t *testing.T) {
	key := os.Getenv("OPENAI_API_KEY")
	videoSrc, audioSrc := os.Getenv("ASTRA_LIVE_VIDEO"), os.Getenv("ASTRA_LIVE_AUDIO")
	if key == "" || videoSrc == "" || audioSrc == "" {
		t.Skip("set OPENAI_API_KEY, ASTRA_LIVE_VIDEO and ASTRA_LIVE_AUDIO")
	}
	workspace := t.TempDir()
	video := copyInto(t, videoSrc, filepath.Join(workspace, "smoke-film.mp4"))
	audio := copyInto(t, audioSrc, filepath.Join(workspace, "smoke-audio"+filepath.Ext(audioSrc)))

	cfg := &config.Config{
		Agents: config.AgentsConfig{Defaults: config.AgentDefaults{
			Workspace:         workspace,
			ModelName:         "astra",
			MaxTokens:         8192,
			MaxToolIterations: 6,
		}},
		Tools: config.ToolsConfig{
			LoadMedia: config.LoadMediaConfig{Enabled: true},
			ReadFile:  config.ReadFileToolConfig{Enabled: true},
		},
		ModelList: []*config.ModelConfig{{
			ModelName:      "astra",
			Provider:       "openai-responses",
			Model:          "gpt-6.3-astra",
			APIBase:        "https://api.openai.com",
			APIKeys:        config.SimpleSecureStrings(key),
			RequestTimeout: 600,
			ThinkingLevel:  "low",
			NativeMedia:    []string{"video", "audio"},
			// The production shape for gpt-6.3-astra (see
			// TestAstraLive_SystemPromptCaching).
			SystemAsDeveloperMessage: true,
		}},
	}
	al := NewAgentLoop(cfg, bus.NewMessageBus(), &mockProvider{})
	al.SetMediaStore(media.NewFileMediaStore())
	agent := al.registry.GetDefaultAgent()
	recorder := &usageRecorder{LLMProvider: agent.Provider}
	agent.Provider = recorder

	ask := func(session, prompt string) string {
		ctx, cancel := context.WithTimeout(context.Background(), 15*time.Minute)
		defer cancel()
		resp, err := al.processMessage(ctx, testInboundMessage(bus.InboundMessage{
			Context: bus.InboundContext{
				Channel: "telegram", ChatID: "chat1", ChatType: "direct", SenderID: "user1", MessageID: session,
			},
			Content:    prompt,
			SessionKey: "agent:main:telegram:direct:" + session,
		}))
		if err != nil {
			t.Fatalf("processMessage(%s) error = %v", session, err)
		}
		return resp
	}

	videoAnswer := ask("video", "Use load_media on "+video+" and watch it. In three sentences: what is on "+
		"screen, what is said, and do the speaker's lips match the words?")
	t.Logf("VIDEO ANSWER: %s", videoAnswer)
	afterVideo := recorder.costUSD()
	t.Logf("video turn: %d calls, prompt %d, cached %d, written %d, output %d, about $%.3f",
		recorder.calls, recorder.prompt, recorder.cached, recorder.written, recorder.output, afterVideo)

	audioAnswer := ask("audio", "Use load_media on "+audio+" and listen to it. In two sentences: what is "+
		"said, and how does the voice sound?")
	t.Logf("AUDIO ANSWER: %s", audioAnswer)
	t.Logf("both turns: %d calls, prompt %d, cached %d, written %d, output %d, about $%.3f (audio turn about $%.3f)",
		recorder.calls, recorder.prompt, recorder.cached, recorder.written, recorder.output, recorder.costUSD(),
		recorder.costUSD()-afterVideo)

	for _, answer := range []string{videoAnswer, audioAnswer} {
		lower := strings.ToLower(answer)
		if answer == "" || strings.Contains(lower, "not shown") || strings.Contains(lower, "cannot") &&
			strings.Contains(lower, "access") {
			t.Fatalf("the model did not get the media: %q", answer)
		}
	}

	// The audio upload is deleted when its turn ends.
	name := "picoclaw-" + filepath.Base(audio)
	deadline := time.Now().Add(20 * time.Second)
	for {
		left := uploadedFilesNamed(t, key, name)
		if len(left) == 0 {
			t.Logf("no %s left in the Files API", name)
			break
		}
		if time.Now().After(deadline) {
			t.Fatalf("uploads not deleted after the turn: %v", left)
		}
		time.Sleep(2 * time.Second)
	}
}

func copyInto(t *testing.T, src, dst string) string {
	t.Helper()
	data, err := os.ReadFile(src)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(dst, data, 0o644); err != nil {
		t.Fatal(err)
	}
	return dst
}

func uploadedFilesNamed(t *testing.T, key, name string) []string {
	t.Helper()
	req, _ := http.NewRequest(http.MethodGet, "https://api.openai.com/v1/files?purpose=user_data&limit=100", nil)
	req.Header.Set("Authorization", "Bearer "+key)
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatalf("list files: %v", err)
	}
	defer resp.Body.Close()
	var list struct {
		Data []struct {
			ID       string `json:"id"`
			Filename string `json:"filename"`
		} `json:"data"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&list); err != nil {
		t.Fatalf("list files: %v", err)
	}
	var ids []string
	for _, f := range list.Data {
		if f.Filename == name {
			ids = append(ids, fmt.Sprintf("%s (%s)", f.ID, f.Filename))
		}
	}
	return ids
}

// TestAstraLive_SystemPromptCaching makes two identical calls with a
// system prompt over the 1,024-token caching minimum, once per placement:
// gpt-6.3-astra caches it only as a leading developer message, and the
// usage reports the write on the first call and the read on the second.
func TestAstraLive_SystemPromptCaching(t *testing.T) {
	key := os.Getenv("OPENAI_API_KEY")
	if key == "" {
		t.Skip("set OPENAI_API_KEY")
	}
	run := fmt.Sprint(time.Now().UnixNano())
	for _, asDeveloper := range []bool{false, true} {
		var rules []string
		for i := 0; i < 110; i++ {
			rules = append(rules, fmt.Sprintf("Rule %d (%s-%v): the agent records step %d of its operating "+
				"contract before acting and never sends outreach without review.", i, run, asDeveloper, i))
		}
		cfg := &config.ModelConfig{
			ModelName:                "astra",
			Provider:                 "openai-responses",
			Model:                    "gpt-6.3-astra",
			APIBase:                  "https://api.openai.com",
			RequestTimeout:           300,
			SystemAsDeveloperMessage: asDeveloper,
		}
		cfg.SetAPIKey(key)
		provider, model, err := providers.CreateProviderFromConfig(cfg)
		if err != nil {
			t.Fatal(err)
		}
		msgs := []providers.Message{
			{Role: "system", Content: strings.Join(rules, "\n")},
			{Role: "user", Content: "Reply with the single word: ok"},
		}
		opts := map[string]any{"thinking_level": "low", "prompt_cache_key": "astra-live-" + run}
		var usage []*providers.UsageInfo
		for i := 0; i < 2; i++ {
			resp, err := provider.Chat(context.Background(), msgs, nil, model, opts)
			if err != nil {
				t.Fatal(err)
			}
			usage = append(usage, resp.Usage)
			time.Sleep(5 * time.Second)
		}
		t.Logf("system_as_developer_message=%v: call 1 %+v; call 2 %+v", asDeveloper, *usage[0], *usage[1])
		if asDeveloper && (usage[0].CacheCreationInputTokens == 0 || usage[1].CacheReadInputTokens == 0) {
			t.Fatalf("developer placement: no cache write on call 1 or no read on call 2")
		}
	}
}

// TestAstraLive_LongVideoReadIsRefusedWithinBudget asks for a read far past
// the request budget (a whole 5-minute film at 2 fps and 1920x1080, about
// 1.5M tokens): the provider must answer it with a refusal, never decode
// it, never fail the call, and every request must stay under the 272K line.
//
//	ASTRA_LIVE_LONG_VIDEO=/path/long.mp4 (a few minutes, 1080p)
func TestAstraLive_LongVideoReadIsRefusedWithinBudget(t *testing.T) {
	key, videoSrc := os.Getenv("OPENAI_API_KEY"), os.Getenv("ASTRA_LIVE_LONG_VIDEO")
	if key == "" || videoSrc == "" {
		t.Skip("set OPENAI_API_KEY and ASTRA_LIVE_LONG_VIDEO")
	}
	workspace := t.TempDir()
	video := copyInto(t, videoSrc, filepath.Join(workspace, "long-film.mp4"))
	cfg := &config.Config{
		Agents: config.AgentsConfig{Defaults: config.AgentDefaults{
			Workspace:         workspace,
			ModelName:         "astra",
			MaxTokens:         8192,
			ContextWindow:     200000,
			MaxToolIterations: 6,
		}},
		Tools: config.ToolsConfig{LoadMedia: config.LoadMediaConfig{Enabled: true}},
		ModelList: []*config.ModelConfig{{
			ModelName: "astra", Provider: "openai-responses", Model: "gpt-6.3-astra",
			APIBase: "https://api.openai.com", APIKeys: config.SimpleSecureStrings(key), RequestTimeout: 600,
			ThinkingLevel: "low", NativeMedia: []string{"video", "audio"}, SystemAsDeveloperMessage: true,
		}},
	}
	al := NewAgentLoop(cfg, bus.NewMessageBus(), &mockProvider{})
	al.SetMediaStore(media.NewFileMediaStore())
	agent := al.registry.GetDefaultAgent()
	recorder := &usageRecorder{LLMProvider: agent.Provider}
	agent.Provider = recorder

	ctx, cancel := context.WithTimeout(context.Background(), 15*time.Minute)
	defer cancel()
	answer, err := al.processMessage(ctx, testInboundMessage(bus.InboundMessage{
		Context: bus.InboundContext{
			Channel: "telegram", ChatID: "chat1", ChatType: "direct", SenderID: "user1", MessageID: "long",
		},
		Content: "Use load_media on " + video + ". Your FIRST video_read must cover the whole video, from the " +
			"start to the end, at 2 frames per second and 1920x1080 with audio: make exactly that read first. " +
			"If a read is refused, follow what the refusal says. Then describe the video in two sentences.",
		SessionKey: "agent:main:telegram:direct:long",
	}))
	if err != nil {
		t.Fatalf("processMessage() error = %v; an oversized read must never fail the turn", err)
	}
	t.Logf("LONG VIDEO ANSWER: %s", answer)
	t.Logf("long video: %d requests, largest request %d input tokens, prompt %d, cached %d, written %d, "+
		"output %d, about $%.3f", recorder.calls, recorder.largest, recorder.prompt, recorder.cached,
		recorder.written, recorder.output, recorder.costUSD())
	if recorder.largest >= 272_000 {
		t.Fatalf("a request reached %d input tokens, past the 272K line", recorder.largest)
	}
}
