package agent

import (
	"testing"

	"github.com/sipeed/picoclaw/pkg/config"
	anthropicmessages "github.com/sipeed/picoclaw/pkg/providers/anthropic_messages"
)

func TestParseThinkingLevel(t *testing.T) {
	tests := []struct {
		name  string
		input string
		want  ThinkingLevel
	}{
		{"off", "off", ThinkingOff},
		{"empty", "", ThinkingOff},
		{"low", "low", ThinkingLow},
		{"medium", "medium", ThinkingMedium},
		{"high", "high", ThinkingHigh},
		{"xhigh", "xhigh", ThinkingXHigh},
		{"max", "max", ThinkingMax},
		{"adaptive", "adaptive", ThinkingAdaptive},
		{"unknown", "unknown", ThinkingOff},
		// Case-insensitive and whitespace-tolerant
		{"upper_Medium", "Medium", ThinkingMedium},
		{"upper_HIGH", "HIGH", ThinkingHigh},
		{"mixed_Adaptive", "Adaptive", ThinkingAdaptive},
		{"leading_space", " high", ThinkingHigh},
		{"trailing_space", "low ", ThinkingLow},
		{"both_spaces", " medium ", ThinkingMedium},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := parseThinkingLevel(tt.input); got != tt.want {
				t.Errorf("parseThinkingLevel(%q) = %q, want %q", tt.input, got, tt.want)
			}
		})
	}
}

func TestIsConfiguredThinkingLevel_Max(t *testing.T) {
	if !isConfiguredThinkingLevel("max") || !isConfiguredThinkingLevel(" MAX ") {
		t.Fatal(`isConfiguredThinkingLevel("max") = false, want true`)
	}
}

// A model entry's thinking_level reaches the anthropic-messages provider (it
// becomes output_config.effort) instead of being dropped as unsupported.
func TestApplyThinkingOption_AnthropicMessagesGetsLevel(t *testing.T) {
	provider := anthropicmessages.NewProvider("k", "https://api.example.com", "")
	for _, level := range []string{"low", "medium", "high", "xhigh", "max"} {
		t.Run(level, func(t *testing.T) {
			opts := map[string]any{}
			settings := thinkingSettingsFromModelConfig(&config.ModelConfig{ThinkingLevel: level})
			applyThinkingOption(opts, provider, settings, true, "main")
			if got := opts["thinking_level"]; got != level {
				t.Fatalf("opts[thinking_level] = %v, want %q", got, level)
			}
		})
	}

	// No thinking_level on the entry: nothing is set, so no effort is sent.
	opts := map[string]any{}
	applyThinkingOption(opts, provider, thinkingSettingsFromModelConfig(&config.ModelConfig{}), true, "main")
	if _, ok := opts["thinking_level"]; ok {
		t.Fatalf("opts[thinking_level] = %v, want unset", opts["thinking_level"])
	}
}
