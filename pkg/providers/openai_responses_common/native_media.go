package openai_responses_common

import (
	"encoding/json"

	"github.com/openai/openai-go/v3/packages/param"
	"github.com/openai/openai-go/v3/responses"

	"github.com/sipeed/picoclaw/pkg/providers/nativemedia"
)

// NativeMediaParts maps a native media LocalRef in Message.Media to the
// content part that carries it in a Responses request: a video reference, an
// uploaded audio file, or a text note when it cannot be given to the model.
// A LocalRef without an entry is left out of the request.
type NativeMediaParts map[string]responses.ResponseInputContentUnionParam

// The SDK in use predates video understanding and file-based input_audio, so
// these parts and the video_read tool are sent as raw JSON.

// VideoReferencePart is a video the app reads for the model: the model calls
// video_read (execution "client") with this id and the app answers with
// frames and audio from the local file.
func VideoReferencePart(videoID string) responses.ResponseInputContentUnionParam {
	return rawContentPart(map[string]any{
		"type":      "input_video_reference",
		"execution": "client",
		"video_id":  videoID,
	})
}

// AudioFilePart is an audio recording uploaded to the Files API.
func AudioFilePart(fileID string) responses.ResponseInputContentUnionParam {
	return rawContentPart(map[string]any{"type": "input_audio", "file_id": fileID})
}

// TextPart is a plain input_text part.
func TextPart(text string) responses.ResponseInputContentUnionParam {
	return responses.ResponseInputContentUnionParam{OfInputText: &responses.ResponseInputTextParam{Text: text}}
}

func rawContentPart(v map[string]any) responses.ResponseInputContentUnionParam {
	raw, _ := json.Marshal(v)
	return param.Override[responses.ResponseInputContentUnionParam](json.RawMessage(raw))
}

// VideoReadTool declares the video_read tool with client execution. Hosted
// (server) reads cannot share a request with function tools: the API
// answers 400 "Hosted video preview cannot be combined with tools that
// require a client handoff", and every agent request carries function tools.
func VideoReadTool() responses.ToolUnionParam {
	return param.Override[responses.ToolUnionParam](
		json.RawMessage(`{"type":"video_read","execution":"client"}`),
	)
}

// Client video call types the app answers.
const (
	VideoMetadataCallType = "video_metadata_call"
	VideoReadCallType     = "video_read_call"
)

// ClientVideoCall is a video_metadata_call or video_read_call the model made
// on a client-executed video.
type ClientVideoCall struct {
	Type    string
	CallID  string
	VideoID string
	Read    nativemedia.ReadRequest
}

// ClientVideoCalls returns the client-executed video calls in a response's
// output, in order.
func ClientVideoCalls(output []responses.ResponseOutputItemUnion) []ClientVideoCall {
	var calls []ClientVideoCall
	for _, item := range output {
		if item.Type != VideoMetadataCallType && item.Type != VideoReadCallType {
			continue
		}
		var raw struct {
			Type      string `json:"type"`
			Execution string `json:"execution"`
			CallID    string `json:"call_id"`
			VideoID   string `json:"video_id"`
			nativemedia.ReadRequest
		}
		if err := json.Unmarshal([]byte(item.RawJSON()), &raw); err != nil {
			continue
		}
		if raw.Execution != "client" || raw.CallID == "" {
			continue
		}
		calls = append(calls, ClientVideoCall{
			Type:    raw.Type,
			CallID:  raw.CallID,
			VideoID: raw.VideoID,
			Read:    raw.ReadRequest,
		})
	}
	return calls
}

// HasFunctionCalls reports whether a response's output asks the app to run
// a function tool.
func HasFunctionCalls(output []responses.ResponseOutputItemUnion) bool {
	for _, item := range output {
		if item.Type == "function_call" {
			return true
		}
	}
	return false
}

// OutputAsInput returns a response's output items as input items, unchanged,
// for a stateless (store=false) continuation: the model's reasoning and its
// calls go back before the app's answers to them.
func OutputAsInput(output []responses.ResponseOutputItemUnion) []responses.ResponseInputItemUnionParam {
	items := make([]responses.ResponseInputItemUnionParam, 0, len(output))
	for _, item := range output {
		raw := item.RawJSON()
		if raw == "" {
			continue
		}
		items = append(items, param.Override[responses.ResponseInputItemUnionParam](json.RawMessage(raw)))
	}
	return items
}

// VideoMetadataOutput answers a video_metadata_call.
func VideoMetadataOutput(callID string, meta nativemedia.Metadata) responses.ResponseInputItemUnionParam {
	return rawInputItem(map[string]any{
		"type":      "video_metadata_call_output",
		"execution": "client",
		"call_id":   callID,
		"output":    meta,
	})
}

// VideoReadOutput answers a video_read_call with the frames and audio read.
func VideoReadOutput(callID string, result nativemedia.ReadResult) responses.ResponseInputItemUnionParam {
	return rawInputItem(map[string]any{
		"type":      "video_read_call_output",
		"execution": "client",
		"call_id":   callID,
		"status":    "completed",
		"output":    result,
	})
}

// VideoCallFailure answers a video call that cannot be served with a short
// explanation, as the API asks ("return a brief explanation as an output
// string with the same call_id and status completed").
func VideoCallFailure(call ClientVideoCall, message string) responses.ResponseInputItemUnionParam {
	outputType := "video_read_call_output"
	if call.Type == VideoMetadataCallType {
		outputType = "video_metadata_call_output"
	}
	item := map[string]any{
		"type":      outputType,
		"execution": "client",
		"call_id":   call.CallID,
		"output":    message,
	}
	if outputType == "video_read_call_output" {
		item["status"] = "completed"
	}
	return rawInputItem(item)
}

func rawInputItem(v map[string]any) responses.ResponseInputItemUnionParam {
	raw, _ := json.Marshal(v)
	return param.Override[responses.ResponseInputItemUnionParam](json.RawMessage(raw))
}
