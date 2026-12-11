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

// LocalRef names a local video or audio file in Message.Media. It never
// leaves the process: a native-media provider replaces it with its own input
// part, and the agent rewrites it into a text note for any other model.
func LocalRef(mime, path string) string {
	normalized, ok := NormalizeMIME(mime)
	if !ok {
		normalized = strings.ToLower(strings.TrimSpace(mime))
	}
	return localRefPrefix + normalized + ";" + path
}

// ParseLocalRef splits a LocalRef into its media type, kind and path.
func ParseLocalRef(ref string) (mime string, kind Kind, path string, ok bool) {
	rest, found := strings.CutPrefix(ref, localRefPrefix)
	if !found {
		return "", "", "", false
	}
	mime, path, found = strings.Cut(rest, ";")
	if !found || path == "" {
		return "", "", "", false
	}
	kind, ok = KindForMIME(mime)
	if !ok {
		return "", "", "", false
	}
	return mime, kind, path, true
}

// IsLocalRef reports whether a Message.Media entry is a LocalRef.
func IsLocalRef(ref string) bool {
	return strings.HasPrefix(ref, localRefPrefix)
}
