package agent

import (
	"context"
	"encoding/json"
	"reflect"
	"strings"
	"testing"
	"time"

	"github.com/sipeed/picoclaw/pkg/config"
	"github.com/sipeed/picoclaw/pkg/providers"
)

func TestGroupToolsVisibleActionsAndRouting(t *testing.T) {
	params := map[string]any{
		"type": "object",
		"properties": map[string]any{
			"ids":    map[string]any{"type": "array", "maxItems": 50},
			"filter": map[string]any{"type": "string"},
		},
		"required": []any{"ids"},
	}
	defs := []providers.ToolDefinition{
		{
			Type: "function",
			Function: providers.ToolFunctionDefinition{
				Name:        "mcp_org_read",
				Description: "Batch read.",
				Parameters:  params,
			},
		},
		{Type: "function", Function: providers.ToolFunctionDefinition{Name: "mcp_org_list"}},
		{Type: "function", Function: providers.ToolFunctionDefinition{Name: "load_media"}},
		{Type: "function", Function: providers.ToolFunctionDefinition{Name: "exec"}},
	}
	groups := []config.ToolGroup{
		{
			Name:    "records",
			Actions: map[string]string{"read": "mcp_org_read", "list": "mcp_org_list", "delete": "mcp_org_delete"},
		},
		{Name: "empty", Actions: map[string]string{"unavailable": "unknown", "video": "load_media"}},
		{Name: "exec", Actions: map[string]string{"danger": "mcp_org_read"}},
	}
	out, routes := groupTools(defs, groups)
	if len(out) != 3 || out[0].Function.Name != "records" || !reflect.DeepEqual(out[1:], defs[2:]) {
		t.Fatalf("unexpected visible tools: %+v", out)
	}
	if !strings.Contains(out[0].Function.Description, "read(filter?, ids[])") {
		t.Fatal(out[0].Function.Description)
	}
	data, _ := json.Marshal(out)
	if strings.Contains(string(data), "delete") || strings.Contains(string(data), "maxItems") {
		t.Fatalf("hidden action or full schema in group: %s", data)
	}
	for range 20 {
		again, _ := groupTools(defs, groups)
		if !reflect.DeepEqual(out, again) {
			t.Fatal("unstable tool definitions")
		}
	}
	for _, bad := range []map[string]any{
		{},
		{"action": "delete", "args": map[string]any{}},
		{"action": "exec"},
		{"action": "read", "args": nil},
		{"action": "list", "args": "{}"},
		{"action": "read", "args": map[string]any{}, "ids": []any{"a"}},
	} {
		if name, _, reply := routes.resolve("records", bad); name != "" || reply == "" {
			t.Fatalf("accepted %v", bad)
		}
	}
	if name, args, reply := routes.resolve(
		"mcp_org_read",
		map[string]any{"id": "private"},
	); name != "" || args != nil ||
		!strings.Contains(reply, `Use records with action "read"`) ||
		strings.Contains(reply, "private") {
		t.Fatalf("expected actionable help without execution or echoed input, got %q", reply)
	}
	if _, _, reply := routes.resolve(
		"records",
		map[string]any{"action": "unknown"},
	); !strings.Contains(reply, "list, read") ||
		strings.Contains(reply, "delete") {
		t.Fatalf("invalid action should name only visible alternatives: %q", reply)
	}
	if _, _, reply := routes.resolve(
		"records",
		map[string]any{"action": "read"},
	); !strings.Contains(reply, "Batch read.") ||
		!strings.Contains(reply, "maxItems") {
		t.Fatalf("missing schema in help: %s", reply)
	}
	input := map[string]any{"ids": []any{"one", "two"}}
	target, args, reply := routes.resolve("records", map[string]any{"action": "read", "args": input})
	if target != "mcp_org_read" || !reflect.DeepEqual(args, input) || reply != "" {
		t.Fatalf("wrong dispatch: %s %v %s", target, args, reply)
	}
	target, args, reply = routes.resolve("records", map[string]any{"action": "list", "args": map[string]any{}})
	if target != "mcp_org_list" || args == nil || reply != "" {
		t.Fatal("explicit empty args should execute")
	}
	direct, unconfigured := groupTools(defs, nil)
	if !reflect.DeepEqual(direct, defs) {
		t.Fatal("unconfigured agent changed")
	}
	if target, _, _ := unconfigured.resolve("mcp_org_read", input); target != "mcp_org_read" {
		t.Fatal("unconfigured direct call changed")
	}
}

type groupedCallProvider struct {
	turnProfileCaptureProvider
	calls int
}

func (p *groupedCallProvider) Chat(
	_ context.Context,
	messages []providers.Message,
	defs []providers.ToolDefinition,
	_ string,
	_ map[string]any,
) (*providers.LLMResponse, error) {
	p.calls++
	p.tools = defs
	p.messages = messages
	if p.calls > 2 {
		return &providers.LLMResponse{Content: messages[len(messages)-1].Content}, nil
	}
	args := map[string]any{"action": "echo"}
	if p.calls == 2 {
		args["args"] = map[string]any{"text": "original"}
	}
	return &providers.LLMResponse{
		ToolCalls: []providers.ToolCall{{ID: []string{"help-id", "run-id"}[p.calls-1], Name: "text", Arguments: args}},
	}, nil
}

type groupedCallApproval struct {
	seen  []*ToolApprovalRequest
	allow bool
}

func (h *groupedCallApproval) ApproveTool(_ context.Context, req *ToolApprovalRequest) (ApprovalDecision, error) {
	h.seen = append(h.seen, req)
	return ApprovalDecision{Approved: h.allow, Reason: "blocked by owner"}, nil
}

func TestGroupedCallHooksAndHistory(t *testing.T) {
	for _, allow := range []bool{true, false} {
		provider := &groupedCallProvider{}
		al, agent, cleanup := newHookTestLoop(t, provider)
		defer cleanup()
		agent.toolGroups = []config.ToolGroup{{Name: "text", Actions: map[string]string{"echo": "echo_text"}}}
		al.RegisterTool(&echoTextTool{})
		approval := &groupedCallApproval{allow: allow}
		if err := al.MountHook(NamedHook("rewrite", &toolRewriteHook{})); err != nil {
			t.Fatal(err)
		}
		if err := al.MountHook(NamedHook("approval", approval)); err != nil {
			t.Fatal(err)
		}
		resp, err := al.runAgentLoop(context.Background(), agent, processOptions{
			SessionKey: "grouped", Channel: "cli", ChatID: "direct", UserMessage: "run echo",
		})
		if err != nil {
			t.Fatal(err)
		}
		if len(approval.seen) != 1 || !approval.seen[0].Registered || approval.seen[0].Tool != "echo_text" ||
			approval.seen[0].Arguments["text"] != "modified" {
			t.Fatalf("approval should see only the resolved, rewritten call: %+v", approval.seen)
		}
		if (allow && resp != "after:modified") || (!allow && !strings.Contains(resp, "blocked by owner")) {
			t.Fatalf("allow=%v response %q", allow, resp)
		}
		msgs := provider.messages[len(provider.messages)-4:]
		if msgs[0].ToolCalls[0].Name != "text" || msgs[1].ToolCallID != "help-id" ||
			!strings.Contains(msgs[1].Content, "echo a text argument") ||
			msgs[2].ToolCalls[0].Name != "text" ||
			msgs[3].ToolCallID != "run-id" {
			t.Fatalf("grouped history out of sync: %+v", msgs)
		}
	}
}

func TestGroupedWorkerSeesOnlyAllowedActions(t *testing.T) {
	provider := &groupedCallProvider{}
	al, agent, cleanup := newHookTestLoop(t, provider)
	defer cleanup()
	agent.toolGroups = []config.ToolGroup{{
		Name:    "text",
		Actions: map[string]string{"echo": "echo_text", "private": "echo_text_rewritten"},
	}}
	al.RegisterTool(&echoTextTool{})
	al.RegisterTool(&echoTextRewrittenTool{})
	parent := newTurnState(agent, processOptions{}, turnEventScope{turnID: "parent"})
	parent.profile = config.EffectiveTurnProfile{
		Enabled:      true,
		ToolsMode:    config.TurnProfileModeCustom,
		AllowedTools: []string{"echo_text"},
	}
	result, err := spawnSubTurn(
		context.Background(),
		al,
		parent,
		SubTurnConfig{Model: "test-model", SystemPrompt: "child", Timeout: 5 * time.Second},
	)
	if err != nil {
		t.Fatal(err)
	}
	data, _ := json.Marshal(provider.tools)
	if len(provider.tools) != 1 || provider.tools[0].Function.Name != "text" ||
		strings.Contains(string(data), "private") ||
		!strings.Contains(result.ForLLM, "original") {
		t.Fatalf("wrong worker tools or dispatch: %s %+v", data, result)
	}
}

func TestToolGroupSignatures(t *testing.T) {
	const settings = `{"tools":{"groups":[{"name":"docs","actions":{"read":"read_file"}}]}}`
	var cfg config.Config
	if err := json.Unmarshal([]byte(settings), &cfg); err != nil {
		t.Fatal(err)
	}
	agent := NewAgentInstance(&config.AgentConfig{ID: "main"}, &config.AgentDefaults{
		Workspace: t.TempDir(), ModelName: "test-model",
	}, &cfg, &turnProfileCaptureProvider{})
	if len(agent.toolGroups) != 1 || agent.toolGroups[0].Actions["read"] != "read_file" {
		t.Fatalf("group configuration lost: %+v", agent.toolGroups)
	}
	params := map[string]any{
		"properties": map[string]any{
			"path": map[string]any{"type": "string"},
			"tags": map[string]any{"anyOf": []any{map[string]any{"type": "array"}, map[string]any{"type": "null"}}},
		},
		"required": []string{"path"},
	}
	if fields := actionFields(params); fields != "path, tags[]?" {
		t.Fatalf("fields = %s", fields)
	}
}
