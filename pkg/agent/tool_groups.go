package agent

import (
	"encoding/json"
	"fmt"
	"maps"
	"slices"
	"strings"

	"github.com/sipeed/picoclaw/pkg/config"
	"github.com/sipeed/picoclaw/pkg/providers"
)

// Built afresh from each provider request. Workers, profiles, and MCP servers
// can all have different tools, even when sharing the same configuration.
type toolRoutes struct {
	groups  map[string]map[string]providers.ToolFunctionDefinition
	members map[string]string
}

func groupTools(defs []providers.ToolDefinition, groups []config.ToolGroup) ([]providers.ToolDefinition, toolRoutes) {
	if len(groups) == 0 || len(defs) == 0 {
		return defs, toolRoutes{}
	}
	visible := make(map[string]providers.ToolFunctionDefinition, len(defs))
	for _, def := range defs {
		visible[def.Function.Name] = def.Function
	}
	routes := toolRoutes{
		groups:  make(map[string]map[string]providers.ToolFunctionDefinition),
		members: make(map[string]string),
	}
	out := make([]providers.ToolDefinition, 0, len(defs))
	for _, group := range groups {
		// Never shadow a registered function or a previous group.
		if _, exists := visible[group.Name]; exists || group.Name == "" || routes.groups[group.Name] != nil {
			continue
		}
		actions := make(map[string]providers.ToolFunctionDefinition)
		for _, action := range slices.Sorted(maps.Keys(group.Actions)) {
			name := group.Actions[action]
			fn, ok := visible[name]
			// The provider selects native media and search separately per
			// fallback candidate. Their original names must stay visible.
			if !ok || action == "" || name == "load_media" || name == "look" || name == "web_search" ||
				routes.members[name] != "" {
				continue
			}
			actions[action] = fn
			routes.members[name] = group.Name
		}
		if len(actions) > 0 {
			routes.groups[group.Name] = actions
			out = append(out, groupDefinition(group, actions))
		}
	}
	for _, def := range defs {
		if routes.members[def.Function.Name] == "" {
			out = append(out, def)
		}
	}
	return out, routes
}

func groupDefinition(
	group config.ToolGroup,
	actions map[string]providers.ToolFunctionDefinition,
) providers.ToolDefinition {
	names := slices.Sorted(maps.Keys(actions))
	var desc strings.Builder
	desc.WriteString(group.Description)
	desc.WriteString(" ? marks optional fields, [] marks arrays.")
	for _, name := range names {
		fmt.Fprintf(&desc, "\n%s(%s)", name, actionFields(actions[name].Parameters))
	}
	return providers.ToolDefinition{
		Type: "function",
		Function: providers.ToolFunctionDefinition{
			Name:        group.Name,
			Description: desc.String(),
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"action": map[string]any{
						"type":        "string",
						"enum":        names,
						"description": "Operation to inspect or run.",
					},
					"args": map[string]any{
						"type": "object",
						"description": "Omit for help and the full schema without execution. " +
							"To run, pass the action's fields here, or {} for no fields.",
					},
				},
				"required":             []string{"action"},
				"additionalProperties": false,
			},
		},
	}
}

// Signatures come from the original schemas. Required lists in built-ins
// use []string, while MCP's JSON decoder produces []any.
func actionFields(schema map[string]any) string {
	props, _ := schema["properties"].(map[string]any)
	fields := slices.Sorted(maps.Keys(props))
	for i, field := range fields {
		var required bool
		switch names := schema["required"].(type) {
		case []string:
			required = slices.Contains(names, field)
		case []any:
			required = slices.Contains(names, any(field))
		}
		spec, _ := props[field].(map[string]any)
		if fieldIsArray(spec) {
			fields[i] += "[]"
		}
		if !required {
			fields[i] += "?"
		}
	}
	return strings.Join(fields, ", ")
}

// Nullable array inputs commonly have an anyOf with an array and null.
func fieldIsArray(spec map[string]any) bool {
	if spec["type"] == "array" {
		return true
	}
	branches, _ := spec["anyOf"].([]any)
	for _, branch := range branches {
		sub, _ := branch.(map[string]any)
		if sub["type"] == "array" {
			return true
		}
	}
	return false
}

// A non-empty reply is local help or a malformed call. Never run a guessed
// name, drop misplaced arguments or let a direct call bypass the group.
func (r toolRoutes) resolve(name string, args map[string]any) (string, map[string]any, string) {
	if group := r.members[name]; group != "" {
		// Route advice uses only the current visible mapping. Never forward
		// a rejected call or replay the caller's arguments.
		for action, fn := range r.groups[group] {
			if fn.Name == name {
				return "", nil, fmt.Sprintf(
					"Nothing ran. Use %s with action %q and put the operation fields inside args. Pass {} for no inputs.",
					group,
					action,
				)
			}
		}
		return "", nil, "Nothing ran. Check the current tool menu."
	}
	actions := r.groups[name]
	if actions == nil {
		return name, args, ""
	}
	action, _ := args["action"].(string)
	fn, ok := actions[action]
	if !ok {
		return "", nil, "Nothing ran. Choose an action for " + name + " from " +
			strings.Join(slices.Sorted(maps.Keys(actions)), ", ") + "."
	}
	for key := range args {
		if key != "action" && key != "args" {
			return "", nil, "Put all action fields inside args. Nothing ran."
		}
	}
	raw, execute := args["args"]
	if !execute {
		schema, err := json.Marshal(fn.Parameters)
		if err != nil {
			return "", nil, "Cannot show the input schema. Nothing ran."
		}
		return "", nil, fmt.Sprintf("Help only. Nothing ran. %s\n%s\nargs schema: %s", action, fn.Description, schema)
	}
	input, ok := raw.(map[string]any)
	if !ok || input == nil {
		return "", nil, "Pass args as an object, or omit it for help. Nothing ran."
	}
	return fn.Name, input, ""
}
