package fstools

import (
	"context"
	"fmt"
	"io"
	"os"
	"os/exec"
	"regexp"
	"strings"
	"time"
)

const (
	maxLookSources  = 4
	maxFetchedBytes = 128 << 20
)

// Only handles, never local paths, URLs or command options, go to the resolver.
var referencePattern = regexp.MustCompile(`^[a-z][a-z0-9_-]{0,30}:[A-Za-z0-9_][A-Za-z0-9_.-]{0,254}$`)

// LookTool presents comparison inputs in source order in one model request.
type LookTool struct {
	images     *LoadImageTool
	recordings *LoadMediaTool
	command    []string
	help       string
}

func NewLookTool(images *LoadImageTool, recordings *LoadMediaTool, command []string, help string) *LookTool {
	return &LookTool{images: images, recordings: recordings, command: command, help: help}
}

func (*LookTool) Name() string { return "look" }

func (t *LookTool) Description() string {
	return "See an image, watch a video with sound, listen to audio or compare up to four together in order. " +
		"Give sources as a list of local paths. " + t.help +
		" Use video_read to watch each MP4 with sound, then zoom into matching moments. " +
		"A missing input cannot be judged. Never claim review from metadata alone."
}

func (*LookTool) Parameters() map[string]any {
	return map[string]any{
		"type": "object", "properties": map[string]any{
			"sources": map[string]any{
				"type":     "array",
				"minItems": 1,
				"maxItems": maxLookSources,
				"items": map[string]any{
					"type": "string",
				},
				"description": "One source or an ordered comparison, e.g. [\"before.mp4\",\"after.mp4\"]",
			},
		},
		"required": []string{"sources"},
	}
}

func (t *LookTool) Execute(ctx context.Context, args map[string]any) *ToolResult {
	raw, _ := args["sources"].([]any)
	if len(raw) < 1 || len(raw) > maxLookSources {
		return ErrorResult("sources must contain 1 to 4 paths or references")
	}
	sources := make([]string, len(raw))
	for i, v := range raw {
		s, ok := v.(string)
		if !ok || strings.TrimSpace(s) == "" {
			return ErrorResult("each source must be a non-empty string")
		}
		sources[i] = s
	}
	return t.read(ctx, sources, false)
}

// AttachVideos handles only structured references supplied by a trusted
// channel. Never interpret message text as a request to read files.
func (t *LookTool) AttachVideos(ctx context.Context, refs []string) *ToolResult {
	if len(refs) < 1 || len(refs) > maxLookSources {
		return ErrorResult("expected 1 to 4 videos")
	}
	return t.read(ctx, refs, true)
}

func (t *LookTool) read(ctx context.Context, sources []string, automatic bool) *ToolResult {
	if t.images.mediaStore == nil || t.recordings.mediaStore == nil || ToolChannel(ctx) == "" || ToolChatID(ctx) == "" {
		return ErrorResult("media store or conversation unavailable")
	}
	ctx, cancel := context.WithTimeout(ctx, 45*time.Second)
	defer cancel()
	var lines []string
	result := &ToolResult{Silent: true}
	for i, s := range sources {
		r := t.one(ctx, s, automatic)
		if r.IsError {
			lines = append(lines, fmt.Sprintf("%d. %q unavailable: %s", i+1, s, r.ForLLM))
			continue
		}
		if automatic {
			// Native attachments have their own video IDs. Leave temporary
			// filenames and path placeholders out of the user's message.
			lines = append(lines, fmt.Sprintf("%d. %q: attached video.", i+1, s))
		} else {
			lines = append(lines, fmt.Sprintf("%d. %q: %s", i+1, s, r.ForLLM))
		}
		result.Media = append(result.Media, r.Media...)
	}
	if automatic && len(result.Media) > 0 {
		lines = append(lines, "Check video metadata first, then use video_read for frames and sound.")
	}
	result.ForLLM = strings.Join(lines, "\n")
	result.IsError = len(result.Media) == 0
	return result
}

func (t *LookTool) one(ctx context.Context, s string, automatic bool) *ToolResult {
	remote := referencePattern.MatchString(s)
	var path string
	var err error
	if remote {
		path, err = t.fetch(ctx, s)
		if err != nil {
			return ErrorResult(err.Error())
		}
	} else {
		if automatic {
			return ErrorResult("only configured references can be attached")
		}
		path, err = validatePathWithAllowPaths(s, t.images.workspace, t.images.restrict, t.images.allowPaths)
		if err != nil {
			return ErrorResult(fmt.Sprintf("invalid path: %v", err))
		}
	}
	channel, chat := ToolChannel(ctx), ToolChatID(ctx)
	var r *ToolResult
	info, statErr := os.Stat(path)
	switch {
	case statErr != nil || !info.Mode().IsRegular():
		r = ErrorResult("expected a readable file")
	case automatic && detectMediaType(path) != "video/mp4":
		r = ErrorResult("expected an MP4 preview")
	case strings.HasPrefix(detectMediaType(path), "image/"):
		r = t.images.load(path, channel, chat, remote)
	default:
		r = t.recordings.load(ctx, path, channel, chat, remote)
	}
	if remote && r.IsError {
		_ = os.Remove(path)
	}
	return r
}

// fetch runs an operator-configured executable without a shell. Its stdout
// contains only bytes. Errors and signed URLs must never enter the prompt.
func (t *LookTool) fetch(ctx context.Context, ref string) (string, error) {
	if len(t.command) == 0 {
		return "", fmt.Errorf("reference resolver not configured")
	}
	f, err := os.CreateTemp("", "look-"+strings.ReplaceAll(ref[:min(len(ref), 32)], ":", "-")+"-*")
	if err != nil {
		return "", fmt.Errorf("temporary storage unavailable")
	}
	path := f.Name()
	args := append([]string(nil), t.command[1:]...)
	cmd := exec.CommandContext(ctx, t.command[0], append(args, ref)...)
	out, err := cmd.StdoutPipe()
	if err == nil {
		err = cmd.Start()
	}
	if err == nil {
		var n int64
		n, err = io.Copy(f, io.LimitReader(out, maxFetchedBytes+1))
		if n > maxFetchedBytes || err != nil {
			_ = cmd.Process.Kill()
		}
		waitErr := cmd.Wait()
		if err == nil {
			err = waitErr
		}
		if n > maxFetchedBytes {
			err = fmt.Errorf("over limit")
		}
	}
	closeErr := f.Close()
	if err != nil || closeErr != nil {
		_ = os.Remove(path)
		return "", fmt.Errorf("check reference, access and size (128 MiB maximum)")
	}
	return path, nil
}
