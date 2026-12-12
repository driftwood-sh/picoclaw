// Package openai_responses_common provides shared utilities for providers
// that use the OpenAI Responses API (e.g., Azure, Codex).
package openai_responses_common

import (
	"encoding/json"
	"io"
	"strings"

	"github.com/openai/openai-go/v3"
	"github.com/openai/openai-go/v3/responses"

	"github.com/sipeed/picoclaw/pkg/providers/common"
	"github.com/sipeed/picoclaw/pkg/providers/nativemedia"
	"github.com/sipeed/picoclaw/pkg/providers/protocoltypes"
)

// TranslateMessages converts internal Message entries to the OpenAI Responses API
// input format. System messages are extracted as instructions (returned separately),
// user/assistant/tool messages become ResponseInputItemUnionParam entries.
// Supports multipart media (images, audio). It replays no reasoning items and
// no message phase; see TranslateMessagesForModel.
func TranslateMessages(messages []protocoltypes.Message) (input responses.ResponseInputParam, instructions string) {
	input, instructions, _ = Translate(messages, TranslateOptions{})
	return input, instructions
}

// ReplayStats reports what TranslateMessagesForModel replayed beyond plain
// messages, so a caller can retry without it if the API rejects it.
type ReplayStats struct {
	ReasoningItems int
	Phases         int
}

// Replayed reports whether anything beyond plain messages was sent.
func (s ReplayStats) Replayed() bool {
	return s.ReasoningItems > 0 || s.Phases > 0
}

// TranslateMessagesForModel is TranslateMessages for a stateless
// (store=false) request to model. It also sends back what the model produced
// earlier in the turn:
//   - each assistant message's encrypted reasoning items, placed before that
//     message's output, when they came from the same model (encrypted
//     reasoning is only valid for the model that wrote it);
//   - each assistant message's phase ("commentary" / "final_answer").
//
// OpenAI recommends passing reasoning items back with function call outputs;
// without them the model starts every step of a tool loop from scratch.
func TranslateMessagesForModel(
	messages []protocoltypes.Message,
	model string,
) (input responses.ResponseInputParam, instructions string, stats ReplayStats) {
	return Translate(messages, TranslateOptions{ReplayModel: model})
}

// TranslateOptions are the choices Translate makes beyond the messages.
type TranslateOptions struct {
	// ReplayModel replays the reasoning items and phases this model produced
	// (TranslateMessagesForModel); empty replays nothing.
	ReplayModel string
	// MediaParts sends each native media LocalRef as its part; a LocalRef
	// without one is left out.
	MediaParts NativeMediaParts
	// SystemAsDeveloper sends the system prompt as a developer message at
	// its place in the input (first) instead of in the top-level
	// instructions. GPT-6.2 Sol and GPT-6.3 Astra never cache instructions
	// (two identical calls: no cache write, no cache read), while a leading
	// developer message is part of the cached prefix.
	SystemAsDeveloper bool
}

// Translate converts messages to Responses API input with opts; it is
// TranslateMessages and TranslateMessagesForModel with every choice named.
func Translate(
	messages []protocoltypes.Message,
	opts TranslateOptions,
) (input responses.ResponseInputParam, instructions string, stats ReplayStats) {
	var replay *replayOptions
	if opts.ReplayModel != "" {
		replay = &replayOptions{model: opts.ReplayModel}
	}
	return translateMessages(messages, replay, opts.MediaParts, opts.SystemAsDeveloper)
}

type replayOptions struct {
	model string
}

func translateMessages(
	messages []protocoltypes.Message,
	replay *replayOptions,
	parts NativeMediaParts,
	systemAsDeveloper bool,
) (input responses.ResponseInputParam, instructions string, stats ReplayStats) {
	input = make(responses.ResponseInputParam, 0, len(messages))

	for _, msg := range messages {
		switch msg.Role {
		case "system":
			if systemAsDeveloper {
				if msg.Content != "" {
					input = append(input, responses.ResponseInputItemUnionParam{
						OfMessage: &responses.EasyInputMessageParam{
							Role:    responses.EasyInputMessageRoleDeveloper,
							Content: responses.EasyInputMessageContentUnionParam{OfString: openai.Opt(msg.Content)},
						},
					})
				}
				continue
			}
			instructions = msg.Content
		case "user":
			if msg.ToolCallID != "" {
				input = append(input, responses.ResponseInputItemUnionParam{
					OfFunctionCallOutput: &responses.ResponseInputItemFunctionCallOutputParam{
						CallID: msg.ToolCallID,
						Output: responses.ResponseInputItemFunctionCallOutputOutputUnionParam{
							OfString: openai.Opt(msg.Content),
						},
					},
				})
			} else if len(msg.Media) > 0 {
				content := buildMultipartContent(msg.Content, msg.Media, parts)
				input = append(input, responses.ResponseInputItemUnionParam{
					OfInputMessage: &responses.ResponseInputItemMessageParam{
						Role:    "user",
						Content: content,
					},
				})
			} else {
				input = append(input, responses.ResponseInputItemUnionParam{
					OfMessage: &responses.EasyInputMessageParam{
						Role:    responses.EasyInputMessageRoleUser,
						Content: responses.EasyInputMessageContentUnionParam{OfString: openai.Opt(msg.Content)},
					},
				})
			}
		case "assistant":
			if replay != nil {
				for _, item := range msg.ReasoningItems {
					if item.EncryptedContent == "" || item.ID == "" || item.Model != replay.model {
						continue
					}
					input = append(input, reasoningInputItem(item))
					stats.ReasoningItems++
				}
			}
			if len(msg.ToolCalls) > 0 {
				if msg.Content != "" {
					input = append(input, assistantInputMessage(msg, replay, &stats))
				}
				for _, tc := range msg.ToolCalls {
					name, args, ok := ResolveToolCall(tc)
					if !ok {
						continue
					}
					input = append(input, responses.ResponseInputItemUnionParam{
						OfFunctionCall: &responses.ResponseFunctionToolCallParam{
							CallID:    tc.ID,
							Name:      name,
							Arguments: args,
						},
					})
				}
			} else {
				input = append(input, assistantInputMessage(msg, replay, &stats))
			}
		case "tool":
			input = append(input, responses.ResponseInputItemUnionParam{
				OfFunctionCallOutput: &responses.ResponseInputItemFunctionCallOutputParam{
					CallID: msg.ToolCallID,
					Output: responses.ResponseInputItemFunctionCallOutputOutputUnionParam{
						OfString: openai.Opt(msg.Content),
					},
				},
			})
		}
	}

	return input, instructions, stats
}

// assistantInputMessage replays an assistant message's text, with its phase
// when replaying for a stateless request and the API had set one.
func assistantInputMessage(
	msg protocoltypes.Message,
	replay *replayOptions,
	stats *ReplayStats,
) responses.ResponseInputItemUnionParam {
	param := &responses.EasyInputMessageParam{
		Role:    responses.EasyInputMessageRoleAssistant,
		Content: responses.EasyInputMessageContentUnionParam{OfString: openai.Opt(msg.Content)},
	}
	if replay != nil && msg.Phase != "" {
		param.SetExtraFields(map[string]any{"phase": msg.Phase})
		stats.Phases++
	}
	return responses.ResponseInputItemUnionParam{OfMessage: param}
}

// reasoningInputItem converts a stored reasoning item back to an input item.
func reasoningInputItem(item protocoltypes.ReasoningItem) responses.ResponseInputItemUnionParam {
	summary := make([]responses.ResponseReasoningItemSummaryParam, 0, len(item.Summary))
	for _, text := range item.Summary {
		summary = append(summary, responses.ResponseReasoningItemSummaryParam{Text: text})
	}
	return responses.ResponseInputItemUnionParam{
		OfReasoning: &responses.ResponseReasoningItemParam{
			ID:               item.ID,
			Summary:          summary,
			EncryptedContent: openai.Opt(item.EncryptedContent),
		},
	}
}

// BuildMultipartContent constructs a ResponseInputMessageContentListParam from
// text content and media URLs (data:image/... and data:audio/... URIs).
func BuildMultipartContent(text string, media []string) responses.ResponseInputMessageContentListParam {
	return buildMultipartContent(text, media, nil)
}

// buildMultipartContent is BuildMultipartContent that also sends each native
// media LocalRef as its entry in native (left out when it has none).
func buildMultipartContent(
	text string,
	media []string,
	native NativeMediaParts,
) responses.ResponseInputMessageContentListParam {
	parts := make(responses.ResponseInputMessageContentListParam, 0, 1+len(media))

	if text != "" {
		parts = append(parts, responses.ResponseInputContentUnionParam{
			OfInputText: &responses.ResponseInputTextParam{
				Text: text,
			},
		})
	}

	for _, mediaURL := range media {
		if nativemedia.IsLocalRef(mediaURL) {
			if part, ok := native[mediaURL]; ok {
				parts = append(parts, part)
			}
			continue
		}
		if strings.HasPrefix(mediaURL, "data:image/") {
			parts = append(parts, responses.ResponseInputContentUnionParam{
				OfInputImage: &responses.ResponseInputImageParam{
					ImageURL: openai.Opt(mediaURL),
					Detail:   responses.ResponseInputImageDetailAuto,
				},
			})
		} else if strings.HasPrefix(mediaURL, "data:audio/") {
			if format, data, ok := common.ParseDataAudioURL(mediaURL); ok {
				parts = append(parts, responses.ResponseInputContentUnionParam{
					OfInputFile: &responses.ResponseInputFileParam{
						FileData: openai.Opt(data),
						Filename: openai.Opt("audio." + format),
					},
				})
			}
		}
	}

	return parts
}

// ResolveToolCall extracts the function name and JSON arguments string from a ToolCall.
// Returns ok=false if the tool call has no name or if arguments fail to marshal.
func ResolveToolCall(tc protocoltypes.ToolCall) (name string, arguments string, ok bool) {
	name = tc.Name
	if name == "" && tc.Function != nil {
		name = tc.Function.Name
	}
	if name == "" {
		return "", "", false
	}

	if len(tc.Arguments) > 0 {
		argsJSON, err := json.Marshal(tc.Arguments)
		if err != nil {
			return "", "", false
		}
		return name, string(argsJSON), true
	}

	if tc.Function != nil && tc.Function.Arguments != "" {
		return name, tc.Function.Arguments, true
	}

	return name, "{}", true
}

// TranslateTools converts internal ToolDefinition entries to the OpenAI Responses API
// tool format. If enableWebSearch is true, a web_search tool is appended and any
// user-defined tool named "web_search" is skipped to avoid duplicates.
func TranslateTools(tools []protocoltypes.ToolDefinition, enableWebSearch bool) []responses.ToolUnionParam {
	capHint := len(tools)
	if enableWebSearch {
		capHint++
	}
	result := make([]responses.ToolUnionParam, 0, capHint)

	for _, t := range tools {
		if t.Type != "function" {
			continue
		}
		if enableWebSearch && strings.EqualFold(t.Function.Name, "web_search") {
			continue
		}
		ft := responses.FunctionToolParam{
			Name:       t.Function.Name,
			Parameters: t.Function.Parameters,
			Strict:     openai.Opt(false),
		}
		if t.Function.Description != "" {
			ft.Description = openai.Opt(t.Function.Description)
		}
		result = append(result, responses.ToolUnionParam{OfFunction: &ft})
	}

	if enableWebSearch {
		result = append(result, responses.ToolParamOfWebSearch(responses.WebSearchToolTypeWebSearch))
	}

	return result
}

// ParseResponseBody parses an OpenAI Responses API JSON body into an LLMResponse.
// Handles output item types: "message" (output_text + refusal), "function_call", and "reasoning".
func ParseResponseBody(body io.Reader) (*protocoltypes.LLMResponse, error) {
	var apiResp responses.Response
	if err := json.NewDecoder(body).Decode(&apiResp); err != nil {
		return nil, err
	}

	return parseResponse(&apiResp), nil
}

// ParseResponseFromStruct converts a decoded responses.Response into an LLMResponse.
// Used by providers that receive the Response struct directly (e.g., via streaming SDK).
func ParseResponseFromStruct(resp *responses.Response) *protocoltypes.LLMResponse {
	return parseResponse(resp)
}

// parseResponse is the shared implementation for extracting LLMResponse fields
// from a decoded responses.Response.
func parseResponse(apiResp *responses.Response) *protocoltypes.LLMResponse {
	var content strings.Builder
	var reasoningContent strings.Builder
	var toolCalls []protocoltypes.ToolCall
	var reasoningItems []protocoltypes.ReasoningItem
	phase := ""
	refused := false

	for _, item := range apiResp.Output {
		switch item.Type {
		case "message":
			if p := outputItemPhase(item); p != "" {
				phase = p
			}
			for _, c := range item.Content {
				switch c.Type {
				case "output_text":
					content.WriteString(c.Text)
				case "refusal":
					// The Responses API reports a safety refusal as a
					// {"type":"refusal","refusal":"<text>"} content part on an
					// otherwise completed response. Keep the text visible and
					// remember the refusal for FinishReason below.
					content.WriteString(c.Refusal)
					refused = true
				}
			}
		case "function_call":
			var args map[string]any
			if err := json.Unmarshal([]byte(item.Arguments), &args); err != nil {
				args = map[string]any{"raw": item.Arguments}
			}
			toolCalls = append(toolCalls, protocoltypes.ToolCall{
				ID:        item.CallID,
				Name:      item.Name,
				Arguments: args,
			})
		case "reasoning":
			summary := make([]string, 0, len(item.Summary))
			for _, s := range item.Summary {
				reasoningContent.WriteString(s.Text)
				summary = append(summary, s.Text)
			}
			// Only an item with encrypted content can be replayed when the
			// API stores nothing (store=false); an id alone is "not found".
			if item.ID != "" && item.EncryptedContent != "" {
				reasoningItems = append(reasoningItems, protocoltypes.ReasoningItem{
					ID:               item.ID,
					EncryptedContent: item.EncryptedContent,
					Summary:          summary,
				})
			}
		}
	}

	// Tool calls win over a refusal part: the turn still has work to run.
	// A refusal with no tool calls maps to "refusal", the same value the
	// Anthropic Messages provider sets, so the agent's refusal_failover
	// applies to Responses API models too. A failed, incomplete or canceled
	// status still overrides both below.
	finishReason := "stop"
	switch {
	case len(toolCalls) > 0:
		finishReason = "tool_calls"
	case refused:
		finishReason = "refusal"
	}
	switch apiResp.Status {
	case responses.ResponseStatusIncomplete:
		finishReason = "length"
	case responses.ResponseStatusFailed:
		finishReason = "error"
	case responses.ResponseStatusCancelled:
		finishReason = "canceled"
	}

	usage := ResponseUsage(apiResp)

	return &protocoltypes.LLMResponse{
		Content:          content.String(),
		ReasoningContent: reasoningContent.String(),
		ToolCalls:        toolCalls,
		FinishReason:     finishReason,
		Usage:            usage,
		ReasoningItems:   reasoningItems,
		Phase:            phase,
	}
}

// ResponseUsage converts a response's usage to UsageInfo, or nil when the
// response reports none. OpenAI's input_tokens INCLUDES the tokens read from
// the cache (cached_tokens) and the tokens written to it (cache_write_tokens);
// UsageInfo.PromptTokens excludes both (Anthropic convention: the prompt is
// PromptTokens + CacheReadInputTokens + CacheCreationInputTokens), so both
// are split out. Cache writes bill at their own rate (gpt-6.3-astra: $10 per
// 1M against $8 uncached), so they must not hide in PromptTokens.
func ResponseUsage(apiResp *responses.Response) *protocoltypes.UsageInfo {
	if apiResp == nil || apiResp.Usage.TotalTokens <= 0 {
		return nil
	}
	cached := int(apiResp.Usage.InputTokensDetails.CachedTokens)
	written := cacheWriteTokens(apiResp.Usage.InputTokensDetails)
	return &protocoltypes.UsageInfo{
		PromptTokens:             int(apiResp.Usage.InputTokens) - cached - written,
		CompletionTokens:         int(apiResp.Usage.OutputTokens),
		TotalTokens:              int(apiResp.Usage.TotalTokens),
		CacheReadInputTokens:     cached,
		CacheCreationInputTokens: written,
	}
}

// AddUsage adds b's counts to a; either may be nil.
func AddUsage(a, b *protocoltypes.UsageInfo) *protocoltypes.UsageInfo {
	if b == nil {
		return a
	}
	if a == nil {
		sum := *b
		return &sum
	}
	sum := *a
	sum.PromptTokens += b.PromptTokens
	sum.CompletionTokens += b.CompletionTokens
	sum.TotalTokens += b.TotalTokens
	sum.CacheReadInputTokens += b.CacheReadInputTokens
	sum.CacheCreationInputTokens += b.CacheCreationInputTokens
	return &sum
}

// cacheWriteTokens reads input_tokens_details.cache_write_tokens, which the
// SDK in use has no typed field for.
func cacheWriteTokens(details responses.ResponseUsageInputTokensDetails) int {
	raw := details.RawJSON()
	if raw == "" || !strings.Contains(raw, `"cache_write_tokens"`) {
		return 0
	}
	var withWrites struct {
		CacheWriteTokens int `json:"cache_write_tokens"`
	}
	if err := json.Unmarshal([]byte(raw), &withWrites); err != nil || withWrites.CacheWriteTokens < 0 {
		return 0
	}
	return withWrites.CacheWriteTokens
}

// outputItemPhase reads the "phase" of an output message item. The SDK
// version in use has no typed field for it, so it is read from the item's
// raw JSON.
func outputItemPhase(item responses.ResponseOutputItemUnion) string {
	raw := item.RawJSON()
	if raw == "" || !strings.Contains(raw, `"phase"`) {
		return ""
	}
	var withPhase struct {
		Phase string `json:"phase"`
	}
	if err := json.Unmarshal([]byte(raw), &withPhase); err != nil {
		return ""
	}
	return withPhase.Phase
}
