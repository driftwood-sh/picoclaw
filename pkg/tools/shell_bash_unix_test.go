//go:build !windows

package tools

import (
	"context"
	"encoding/json"
	"strings"
	"testing"
	"time"

	"github.com/stretchr/testify/require"
)

// bashOnlyCommand uses syntax that bash runs and a POSIX sh (dash, Debian's
// /bin/sh) does not: brace expansion, [[ ]], an array and process
// substitution. It avoids ${...} and $(...), which the default deny patterns
// block.
const bashOnlyCommand = `echo {a,b}; [[ 1 -lt 2 ]] && echo brackets; arr=(x y); echo "$arr"; cat <(echo procsub)`

const bashOnlyOutput = "a b\nbrackets\nx\nprocsub"

func TestShellTool_RunsBash(t *testing.T) {
	tool, err := NewExecTool("", false)
	require.NoError(t, err)

	result := tool.Execute(context.Background(), map[string]any{
		"action":  "run",
		"command": bashOnlyCommand,
	})
	require.False(t, result.IsError, "bash syntax should run: %s", result.ForLLM)
	require.Contains(t, result.ForLLM, bashOnlyOutput)
}

func TestShellTool_BackgroundRunsBash(t *testing.T) {
	tool, err := NewExecTool("", false)
	require.NoError(t, err)

	sm := NewSessionManager()
	t.Cleanup(sm.Stop)
	tool.sessionManager = sm

	ctx := WithToolContext(context.Background(), "cli", "test")
	result := tool.Execute(ctx, map[string]any{
		"action":     "run",
		"command":    bashOnlyCommand,
		"background": true,
	})
	require.False(t, result.IsError, "run should succeed: %s", result.ForLLM)

	var started ExecResponse
	require.NoError(t, json.Unmarshal([]byte(result.ForLLM), &started))

	deadline := time.Now().Add(5 * time.Second)
	var output string
	for time.Now().Before(deadline) {
		read := tool.Execute(ctx, map[string]any{
			"action":    "read",
			"sessionId": started.SessionID,
		})
		require.False(t, read.IsError, "read should succeed: %s", read.ForLLM)
		var resp ExecResponse
		require.NoError(t, json.Unmarshal([]byte(read.ForLLM), &resp))
		output += resp.Output
		if strings.Contains(output, bashOnlyOutput) {
			return
		}
		time.Sleep(50 * time.Millisecond)
	}
	t.Fatalf("background output = %q, want it to contain %q", output, bashOnlyOutput)
}
