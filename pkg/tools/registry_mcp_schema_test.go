package tools

import (
	"context"
	"strings"
	"sync"
	"testing"

	"github.com/modelcontextprotocol/go-sdk/mcp"
)

// driftingServer plays an MCP server whose tool changed after the gateway
// listed it: it lists and enforces the live tool, and refuses any call that
// does not carry the live tool's required property.
type driftingServer struct {
	mu       sync.Mutex
	live     *mcp.Tool
	required string
	calls    []map[string]any
}

func (s *driftingServer) CallTool(
	_ context.Context,
	_, _ string,
	args map[string]any,
) (*mcp.CallToolResult, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.calls = append(s.calls, args)
	if _, ok := args[s.required]; !ok {
		return &mcp.CallToolResult{
			IsError: true,
			Content: []mcp.Content{&mcp.TextContent{
				Text: "1 validation error for " + s.live.Name + "Arguments\n" + s.required + "\n  Field required",
			}},
		}, nil
	}
	return &mcp.CallToolResult{Content: []mcp.Content{&mcp.TextContent{Text: "done"}}}, nil
}

// RefreshTools is how a manager that can list a server's tools again answers.
func (s *driftingServer) RefreshTools(context.Context, string) ([]*mcp.Tool, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	return []*mcp.Tool{s.live}, nil
}

func (s *driftingServer) callCount() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	return len(s.calls)
}

func closedObjectSchema(required string, props map[string]any) map[string]any {
	return map[string]any{
		"type":                 "object",
		"properties":           props,
		"required":             []any{required},
		"additionalProperties": false,
	}
}

// The Driftwood backend changed attach_demo and get_company from one id per
// call to a list per call (#767) while gateways that had listed the tools at
// start were mid-turn. The server then refused the old shape and the cached
// schema refused the new one, so no call could succeed.
func TestToolRegistry_MCPToolChangedOnServer_NewShapeIsNotRefused(t *testing.T) {
	str := map[string]any{"type": "string"}
	listOf := func(item map[string]any) map[string]any {
		return map[string]any{"type": "array", "items": item}
	}

	tests := []struct {
		name      string
		oldSchema map[string]any
		oldArgs   map[string]any
		newSchema map[string]any
		required  string
		newArgs   map[string]any
	}{
		{
			name:      "attach_demo",
			oldSchema: closedObjectSchema("lead_id", map[string]any{"lead_id": str, "slug": str}),
			oldArgs:   map[string]any{"lead_id": "lead-1", "slug": "film-1"},
			newSchema: closedObjectSchema("items", map[string]any{"items": listOf(map[string]any{"type": "object"})}),
			required:  "items",
			newArgs: map[string]any{"items": []any{
				map[string]any{"lead_id": "lead-1", "slug": "film-1"},
			}},
		},
		{
			name:      "get_company",
			oldSchema: closedObjectSchema("company", map[string]any{"company": str}),
			oldArgs:   map[string]any{"company": "acme.com"},
			newSchema: closedObjectSchema("companies", map[string]any{"companies": listOf(str)}),
			required:  "companies",
			newArgs:   map[string]any{"companies": []any{"acme.com"}},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			server := &driftingServer{
				live:     &mcp.Tool{Name: tt.name, InputSchema: tt.newSchema},
				required: tt.required,
			}
			listedAtStart := &mcp.Tool{Name: tt.name, InputSchema: tt.oldSchema}
			mcpTool := NewMCPTool(server, "driftwood", listedAtStart)

			r := NewToolRegistry()
			r.Register(mcpTool)
			ctx := context.Background()

			// The model still knows the old shape: the server refuses it and says what it wants.
			res := r.Execute(ctx, mcpTool.Name(), tt.oldArgs)
			if !res.IsError || !strings.Contains(res.ForLLM, "Field required") {
				t.Fatalf("old shape: want the server's refusal, got IsError=%v %q", res.IsError, res.ForLLM)
			}
			if got := server.callCount(); got != 1 {
				t.Fatalf("old shape should reach the server once, calls = %d", got)
			}

			// It follows the server's message and sends the new shape.
			res = r.Execute(ctx, mcpTool.Name(), tt.newArgs)
			if res.IsError {
				t.Fatalf("new shape was refused: %s", res.ForLLM)
			}
			if got := server.callCount(); got != 2 {
				t.Fatalf("new shape should reach the server, calls = %d", got)
			}

			// The next model call in the same turn is shown the new schema.
			defs := r.ToProviderDefs()
			if len(defs) != 1 {
				t.Fatalf("len(defs) = %d, want 1", len(defs))
			}
			props, _ := defs[0].Function.Parameters["properties"].(map[string]any)
			if _, ok := props[tt.required]; !ok {
				t.Fatalf("provider defs still carry the old schema: %v", defs[0].Function.Parameters)
			}
		})
	}
}
