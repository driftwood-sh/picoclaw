// Package nativemedia carries video and audio that a model takes as native
// input (OpenAI's GPT-6.3 Astra over the Responses API).
//
// A model entry declares what it takes with `native_media` (["video",
// "audio"]). The agent then hands a video or audio file to the model as a
// local reference in Message.Media (LocalRef), and a provider that supports
// native media turns that reference into the provider's own input: Astra
// reads a video through the client-executed video_read tool (frames and
// soundtrack served from the local file with ffmpeg, see Probe and Read) and
// hears audio as an input_audio part (the file uploaded to OpenAI's Files
// API, recorded in Uploads and deleted when the turn ends).
//
// Models without native_media never see a local reference: the agent leaves
// their messages exactly as before.
package nativemedia

import (
	"fmt"
	"math"
	"strconv"
	"strings"
)

// Kind is one kind of media a model can take natively.
type Kind string

const (
	Video Kind = "video"
	Audio Kind = "audio"
)

// OptionKey is the provider option that names the native media kinds the
// model of one call takes ([]string, e.g. ["video", "audio"]). The agent sets
// it per fallback candidate; a provider without native media never gets it.
const OptionKey = "native_media"

// ContextWindowOption is the provider option that carries the agent's
// context window (int) with a native-media call: video reads are budgeted to
// keep the whole request under it, and under LongContextInputTokens.
const ContextWindowOption = "native_media_context_window"

// ContextWindowFromOptions reads ContextWindowOption, 0 when absent.
func ContextWindowFromOptions(options map[string]any) int {
	switch v := options[ContextWindowOption].(type) {
	case int:
		return v
	case int64:
		return int(v)
	case float64:
		return int(v)
	default:
		return 0
	}
}

// Kinds is the set of media kinds a model takes natively.
type Kinds struct {
	Video bool
	Audio bool
}

// ParseKinds reads a model entry's native_media list. Values are
// case-insensitive; anything other than "video" or "audio" is an error.
func ParseKinds(values []string) (Kinds, error) {
	var k Kinds
	for _, v := range values {
		switch Kind(strings.ToLower(strings.TrimSpace(v))) {
		case Video:
			k.Video = true
		case Audio:
			k.Audio = true
		default:
			return Kinds{}, fmt.Errorf("native_media: unknown kind %q (want \"video\" or \"audio\")", v)
		}
	}
	return k, nil
}

// Any reports whether the model takes any media natively.
func (k Kinds) Any() bool { return k.Video || k.Audio }

// Has reports whether the model takes kind natively.
func (k Kinds) Has(kind Kind) bool {
	switch kind {
	case Video:
		return k.Video
	case Audio:
		return k.Audio
	default:
		return false
	}
}

// List returns the kinds in a fixed order, for the provider option.
func (k Kinds) List() []string {
	var out []string
	if k.Video {
		out = append(out, string(Video))
	}
	if k.Audio {
		out = append(out, string(Audio))
	}
	return out
}

// KindsFromOptions reads OptionKey from a provider's call options.
func KindsFromOptions(options map[string]any) Kinds {
	var values []string
	switch v := options[OptionKey].(type) {
	case []string:
		values = v
	case []any:
		for _, item := range v {
			if s, ok := item.(string); ok {
				values = append(values, s)
			}
		}
	default:
		return Kinds{}
	}
	k, err := ParseKinds(values)
	if err != nil {
		return Kinds{}
	}
	return k
}

// Limits. Video is read from the local file (frames and soundtrack served on
// request), so its limit is ours; audio is uploaded, so its limits are
// OpenAI's (audio understanding guide: "Each recording can be up to 20
// minutes long. The size limit is 100 MiB for an uploaded file").
const (
	DefaultMaxVideoBytes = 1 << 30
	MaxAudioBytes        = 100 << 20
	MaxAudioSeconds      = 20 * 60
)

var normalizedMIME = map[string]string{
	"video/mp4":   "video/mp4",
	"audio/wav":   "audio/wav",
	"audio/x-wav": "audio/wav",
	"audio/wave":  "audio/wav",
	"audio/mpeg":  "audio/mpeg",
	"audio/mp3":   "audio/mpeg",
	"audio/mp4":   "audio/mp4",
	"audio/m4a":   "audio/mp4",
	"audio/x-m4a": "audio/mp4",
	"audio/webm":  "audio/webm",
	"audio/ogg":   "audio/ogg",
}

// NormalizeMIME maps a detected content type onto the media type the model
// takes, and reports false for a type it does not take natively. Video is
// MP4 only: OpenAI documents no other container for video understanding.
// Audio is the audio guide's list (WAV, MP3, M4A, WebM, Ogg); raw PCM needs a
// sample rate no file carries, so it is not taken from a file.
func NormalizeMIME(mime string) (string, bool) {
	mime = strings.ToLower(strings.TrimSpace(mime))
	if i := strings.IndexByte(mime, ';'); i >= 0 {
		mime = strings.TrimSpace(mime[:i])
	}
	normalized, ok := normalizedMIME[mime]
	return normalized, ok
}

// KindForMIME reports the kind of a media type the model takes natively.
func KindForMIME(mime string) (Kind, bool) {
	normalized, ok := NormalizeMIME(mime)
	if !ok {
		return "", false
	}
	if strings.HasPrefix(normalized, "video/") {
		return Video, true
	}
	return Audio, true
}

const localRefPrefix = "local-media:"

// LocalMedia is a local video or audio file given to a model natively.
type LocalMedia struct {
	MIME string
	Kind Kind
	Path string
	// Seconds is the file's duration, 0 when unknown. It sizes the file's
	// token estimate (an audio file is sent whole on every call of the turn).
	Seconds float64
}

// LocalRef names a local video or audio file in Message.Media. It never
// leaves the process: a native-media provider replaces it with its own input
// part, and the agent rewrites it into a text note for any other model.
func LocalRef(m LocalMedia) string {
	mime, ok := NormalizeMIME(m.MIME)
	if !ok {
		mime = strings.ToLower(strings.TrimSpace(m.MIME))
	}
	seconds := "0"
	if m.Seconds > 0 {
		seconds = strconv.FormatFloat(m.Seconds, 'f', 3, 64)
	}
	return localRefPrefix + mime + ";" + seconds + ";" + m.Path
}

// ParseLocalRef reads a LocalRef.
func ParseLocalRef(ref string) (LocalMedia, bool) {
	rest, found := strings.CutPrefix(ref, localRefPrefix)
	if !found {
		return LocalMedia{}, false
	}
	mime, rest, found := strings.Cut(rest, ";")
	if !found {
		return LocalMedia{}, false
	}
	secondsText, path, found := strings.Cut(rest, ";")
	if !found || path == "" {
		return LocalMedia{}, false
	}
	seconds, err := strconv.ParseFloat(secondsText, 64)
	if err != nil || seconds < 0 {
		return LocalMedia{}, false
	}
	kind, ok := KindForMIME(mime)
	if !ok {
		return LocalMedia{}, false
	}
	return LocalMedia{MIME: mime, Kind: kind, Path: path, Seconds: seconds}, true
}

// IsLocalRef reports whether a Message.Media entry is a LocalRef.
func IsLocalRef(ref string) bool {
	return strings.HasPrefix(ref, localRefPrefix)
}

// Token costs, measured on gpt-6.3-astra on 2026-12-11 from usage.input_tokens
// (what OpenAI bills and what its 272K long-context line counts):
//   - audio: about 22 tokens a second (OpenAI documents 1,200 a minute);
//   - a 768x432 video frame read on its own: 410 tokens (OpenAI documents
//     404), about 1.22 per 32-pixel patch. Later frames like it compress to
//     about 0.65 per patch, but a read is budgeted at the uncompressed cost.
const (
	AudioTokensPerSecond = 22
	// VideoReferenceTokens is the cost of a video reference before any read.
	VideoReferenceTokens = 32
	frameTokensPerPatch  = 1.25
	frameTokensOverhead  = 10
	audioClipOverhead    = 32
)

// LongContextInputTokens is OpenAI's long-context line: a request with more
// input tokens bills every token of it at twice the rate (gpt-6.3-astra:
// $16 / $0.80 / $60 per 1M instead of $8 / $0.40 / $40).
const LongContextInputTokens = 272_000

// FrameTokens estimates the tokens of one video frame of the given size,
// uncompressed (the most it can cost).
func FrameTokens(width, height int) int {
	patches := ((width + 31) / 32) * ((height + 31) / 32)
	return int(math.Ceil(float64(patches)*frameTokensPerPatch)) + frameTokensOverhead
}

// AudioTokens estimates the tokens of seconds of audio.
func AudioTokens(seconds float64) int {
	return int(math.Ceil(seconds*AudioTokensPerSecond)) + audioClipOverhead
}

// EstimatedTokens is what the file adds to every request of the turn that
// carries it: an audio file is sent whole (an unknown duration counts as the
// 20-minute maximum); a video is only a reference, its reads are budgeted
// inside the provider call that makes them.
func (m LocalMedia) EstimatedTokens() int {
	if m.Kind == Video {
		return VideoReferenceTokens
	}
	seconds := m.Seconds
	if seconds <= 0 {
		seconds = MaxAudioSeconds
	}
	return AudioTokens(seconds)
}

// EstimateRefTokens estimates a Message.Media entry's tokens when it is a
// LocalRef.
func EstimateRefTokens(ref string) (int, bool) {
	m, ok := ParseLocalRef(ref)
	if !ok {
		return 0, false
	}
	return m.EstimatedTokens(), true
}
