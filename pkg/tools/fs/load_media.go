package fstools

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"strings"

	"github.com/sipeed/picoclaw/pkg/media"
	"github.com/sipeed/picoclaw/pkg/providers/nativemedia"
)

// LoadMediaTool gives a model that takes video or audio natively (its model
// entry declares native_media) a local video or audio file. Like
// LoadImageTool, it registers the file in the MediaStore and returns its
// media:// ref; the agent loop then gives it to the model natively in the
// next request: a video the model reads itself (frames and soundtrack, served
// from the file on request), or audio it hears.
//
// It is the one way the agent asks to watch or hear a file: a video or audio
// file attached to a message reaches the agent as a path tag ([video:/path],
// [audio:/path]), and the agent calls load_media on it.
type LoadMediaTool struct {
	workspace     string
	restrict      bool
	kinds         nativemedia.Kinds
	maxVideoBytes int64
	maxAudioBytes int64
	mediaStore    media.MediaStore
	allowPaths    []*regexp.Regexp

	defaultChannel string
	defaultChatID  string

	probe func(ctx context.Context, path string) (nativemedia.Metadata, error)
}

// NewLoadMediaTool returns a load_media tool for a model that takes kinds
// natively. A max of 0 means the default (video 1 GiB; audio 100 MiB, which
// is also the ceiling: OpenAI takes no larger audio upload).
func NewLoadMediaTool(
	workspace string,
	restrict bool,
	kinds nativemedia.Kinds,
	maxVideoBytes, maxAudioBytes int64,
	store media.MediaStore,
	allowPaths ...[]*regexp.Regexp,
) *LoadMediaTool {
	if maxVideoBytes <= 0 {
		maxVideoBytes = nativemedia.DefaultMaxVideoBytes
	}
	if maxAudioBytes <= 0 || maxAudioBytes > nativemedia.MaxAudioBytes {
		maxAudioBytes = nativemedia.MaxAudioBytes
	}
	var patterns []*regexp.Regexp
	if len(allowPaths) > 0 {
		patterns = allowPaths[0]
	}
	return &LoadMediaTool{
		workspace:     workspace,
		restrict:      restrict,
		kinds:         kinds,
		maxVideoBytes: maxVideoBytes,
		maxAudioBytes: maxAudioBytes,
		mediaStore:    store,
		allowPaths:    patterns,
		probe:         nativemedia.Probe,
	}
}

func (t *LoadMediaTool) Name() string { return "load_media" }

func (t *LoadMediaTool) Description() string {
	var what, how []string
	if t.kinds.Video {
		what = append(what, "watch a local video")
		how = append(how, fmt.Sprintf(
			"A video (MP4, up to %s) comes with the video_read tool: read it yourself, first a sweep of the "+
				"whole video with its sound, then closer looks (higher frame rate, a crop) at the moments "+
				"that matter.", humanBytes(t.maxVideoBytes)))
	}
	if t.kinds.Audio {
		what = append(what, "listen to a local audio file")
		how = append(how, fmt.Sprintf(
			"Audio (WAV, MP3, M4A, WebM or Ogg; up to %s and %d minutes) you hear directly.",
			humanBytes(t.maxAudioBytes), nativemedia.MaxAudioSeconds/60))
	}
	return "Load a file so you can " + strings.Join(what, " or ") + ". It is given to you natively in the " +
		"next message. " + strings.Join(how, " ") + " For images use load_image."
}

func (t *LoadMediaTool) Parameters() map[string]any {
	return map[string]any{
		"type": "object",
		"properties": map[string]any{
			"path": map[string]any{
				"type":        "string",
				"description": "Path to the local video or audio file. Relative paths are resolved from workspace.",
			},
		},
		"required": []string{"path"},
	}
}

func (t *LoadMediaTool) SetContext(channel, chatID string) {
	t.defaultChannel = channel
	t.defaultChatID = chatID
}

func (t *LoadMediaTool) SetMediaStore(store media.MediaStore) {
	t.mediaStore = store
}

func (t *LoadMediaTool) Execute(ctx context.Context, args map[string]any) *ToolResult {
	path, _ := args["path"].(string)
	if strings.TrimSpace(path) == "" {
		return ErrorResult("path is required")
	}
	channel := ToolChannel(ctx)
	if channel == "" {
		channel = t.defaultChannel
	}
	chatID := ToolChatID(ctx)
	if chatID == "" {
		chatID = t.defaultChatID
	}
	if channel == "" || chatID == "" {
		return ErrorResult("no target channel/chat available")
	}
	if t.mediaStore == nil {
		return ErrorResult("media store not configured")
	}

	resolved, err := validatePathWithAllowPaths(path, t.workspace, t.restrict, t.allowPaths)
	if err != nil {
		return ErrorResult(fmt.Sprintf("invalid path: %v", err))
	}
	return t.load(ctx, resolved, channel, chatID, false)
}

func (t *LoadMediaTool) load(ctx context.Context, resolved, channel, chatID string, temporary bool) *ToolResult {
	info, err := os.Stat(resolved)
	if err != nil {
		return ErrorResult(fmt.Sprintf("file not found: %v", err))
	}
	if info.IsDir() {
		return ErrorResult("path is a directory, expected a video or audio file")
	}
	filename := filepath.Base(resolved)

	detected := detectMediaType(resolved)
	if strings.HasPrefix(detected, "image/") {
		return ErrorResult(fmt.Sprintf("%s is an image: use load_image for images", filename))
	}
	var meta nativemedia.Metadata
	probed := false
	if detected == "video/webm" {
		// WebM audio and WebM video share one signature: an audio-only
		// WebM is audio.
		if meta, err = t.probe(ctx, resolved); err == nil && !meta.HasVideo && meta.HasAudio {
			detected = "audio/webm"
		}
		probed = err == nil
	}
	mime, mimeOK := nativemedia.NormalizeMIME(detected)
	kind, kindOK := nativemedia.KindForMIME(mime)
	if !mimeOK || !kindOK {
		return ErrorResult(unsupportedMediaMessage(filename, detected))
	}
	if !t.kinds.Has(kind) {
		return ErrorResult(fmt.Sprintf("%s is %s, and this agent's model cannot take %s input", filename, kind, kind))
	}
	limit := t.maxVideoBytes
	if kind == nativemedia.Audio {
		limit = t.maxAudioBytes
	}
	if info.Size() > limit {
		return ErrorResult(fmt.Sprintf(
			"%s is %s; the limit for %s is %s. Make it smaller first (for example with ffmpeg: a shorter "+
				"cut with -ss/-t, or a lower bitrate) and load that.",
			filename, humanBytes(info.Size()), kind, humanBytes(limit)))
	}

	if !probed {
		if meta, err = t.probe(ctx, resolved); err != nil {
			if errors.Is(err, nativemedia.ErrNoFFmpeg) {
				return ErrorResult(err.Error())
			}
			return ErrorResult(fmt.Sprintf("%s cannot be read: %v", filename, err))
		}
	}
	var summary string
	switch kind {
	case nativemedia.Video:
		if !meta.HasVideo {
			return ErrorResult(fmt.Sprintf("%s has no video stream", filename))
		}
		sound := "with sound"
		if !meta.HasAudio {
			sound = "no sound"
		}
		summary = fmt.Sprintf("Video loaded: %s (%s, %s, %dx%d, %s). Read it with video_read.",
			filename, humanBytes(info.Size()), humanSeconds(meta.DurationSeconds), meta.Width, meta.Height, sound)
	case nativemedia.Audio:
		if !meta.HasAudio {
			return ErrorResult(fmt.Sprintf("%s has no audio stream", filename))
		}
		if meta.DurationSeconds > nativemedia.MaxAudioSeconds {
			return ErrorResult(fmt.Sprintf(
				"%s is %s long; the model hears at most %d minutes per file. Cut it into parts (ffmpeg -ss "+
					"<start> -t <length> -i in out.mp3) and load each part.",
				filename, humanSeconds(meta.DurationSeconds), nativemedia.MaxAudioSeconds/60))
		}
		summary = fmt.Sprintf("Audio loaded: %s (%s, %s). You hear it in the next message.",
			filename, humanBytes(info.Size()), humanSeconds(meta.DurationSeconds))
	}

	policy := media.CleanupPolicyForgetOnly
	if temporary {
		policy = media.CleanupPolicyDeleteOnCleanup
	}
	ref, err := t.mediaStore.Store(resolved, media.MediaMeta{
		Filename:        filename,
		ContentType:     mime,
		Source:          "tool:load_media",
		CleanupPolicy:   policy,
		DurationSeconds: meta.DurationSeconds,
	}, fmt.Sprintf("tool:load_media:%s:%s", channel, chatID))
	if err != nil {
		return ErrorResult(fmt.Sprintf("failed to register %s in media store: %v", kind, err))
	}

	// The placeholder is replaced with the file's path tag ([video:/path])
	// by resolveMediaRefs, which also gives the file to the model.
	return &ToolResult{
		ForLLM:  fmt.Sprintf("%s\n[%s: %s]", summary, kind, filename),
		ForUser: fmt.Sprintf("Loaded %s: %s", kind, filename),
		Media:   []string{ref},
	}
}

func unsupportedMediaMessage(filename, detected string) string {
	switch {
	case strings.HasPrefix(detected, "video/"):
		return fmt.Sprintf("%s is %s; only MP4 video can be watched. Convert it first: "+
			"ffmpeg -i %s -c:v libx264 -c:a aac out.mp4", filename, detected, filename)
	case strings.HasPrefix(detected, "audio/"):
		return fmt.Sprintf("%s is %s; audio must be WAV, MP3, M4A, WebM or Ogg. Convert it first: "+
			"ffmpeg -i %s out.mp3", filename, detected, filename)
	default:
		return fmt.Sprintf("%s is not a video or audio file (detected type: %s)", filename, detected)
	}
}

func humanBytes(n int64) string {
	switch {
	case n >= 1<<30:
		return fmt.Sprintf("%.1f GiB", float64(n)/(1<<30))
	case n >= 1<<20:
		return fmt.Sprintf("%.1f MiB", float64(n)/(1<<20))
	case n >= 1<<10:
		return fmt.Sprintf("%.1f KiB", float64(n)/(1<<10))
	default:
		return fmt.Sprintf("%d bytes", n)
	}
}

func humanSeconds(s float64) string {
	total := int(s + 0.5)
	if total < 60 {
		return fmt.Sprintf("%d s", total)
	}
	return fmt.Sprintf("%dm%02ds", total/60, total%60)
}
