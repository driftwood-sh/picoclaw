// PicoClaw - Ultra-lightweight personal AI agent
// Inspired by and based on nanobot: https://github.com/HKUDS/nanobot
// License: MIT
//
// Copyright (c) 2026 PicoClaw contributors

package agent

import (
	"bytes"
	"context"
	"encoding/base64"
	"io"
	"os"
	"regexp"
	"strings"
	"time"

	"github.com/h2non/filetype"

	"github.com/sipeed/picoclaw/pkg/logger"
	"github.com/sipeed/picoclaw/pkg/media"
	"github.com/sipeed/picoclaw/pkg/providers"
	"github.com/sipeed/picoclaw/pkg/providers/nativemedia"
)

// genericPlaceholderRegex matches generic media placeholders emitted by various
// channels: [image], [image: photo], [image: filename.jpg] — but NOT path tags
// like [image:/path/to/file] (path tags have no space after the colon).
var (
	imagePlaceholderRegex = regexp.MustCompile(`\[image(:\s+[^\]]*)?\]`)
	audioPlaceholderRegex = regexp.MustCompile(`\[audio(:\s+[^\]]*)?\]`)
	videoPlaceholderRegex = regexp.MustCompile(`\[video(:\s+[^\]]*)?\]`)
	filePlaceholderRegex  = regexp.MustCompile(`\[file(:\s+[^\]]*)?\]`)
)

// mediaTurn is the turn a media resolution belongs to: its ids label the
// record written when a turn-start index is out of range, and nativeMedia is
// what the agent's model takes natively (video and audio from this turn's
// tool results are given to it, not just their paths).
type mediaTurn struct {
	sessionKey  string
	turnID      string
	nativeMedia nativemedia.Kinds
}

func (ts *turnState) mediaTurn() mediaTurn {
	if ts == nil {
		return mediaTurn{}
	}
	turn := mediaTurn{sessionKey: ts.sessionKey, turnID: ts.turnID}
	if ts.agent != nil {
		turn.nativeMedia = ts.agent.NativeMedia
	}
	return turn
}

func normalizeCurrentTurnStart(messages []providers.Message, currentTurnStart int) int {
	if currentTurnStart < 0 {
		return 0
	}
	if currentTurnStart > len(messages) {
		return len(messages)
	}
	return currentTurnStart
}

// warnCurrentTurnStartClamped records a turn-start index that pointed before
// the first or past the end of messages and was clamped. len(messages) is a
// valid index (a turn with no messages of its own yet), so only an index
// beyond it, or a negative one, gets here. Such an index means a caller kept a
// stale value, and every tool image after it is then treated as history: the
// model gets the path tag but not the picture. It logs counts and ids only,
// never message content, media paths or image data.
func warnCurrentTurnStartClamped(
	messages []providers.Message,
	currentTurnStart, clamped int,
	ids mediaTurn,
) {
	toolMediaMessages := 0
	for _, m := range messages {
		if m.Role == "tool" && len(m.Media) > 0 {
			toolMediaMessages++
		}
	}
	logger.WarnCF("agent", "current turn start out of range, clamped", map[string]any{
		"current_turn_start":  currentTurnStart,
		"clamped_turn_start":  clamped,
		"message_count":       len(messages),
		"tool_media_messages": toolMediaMessages,
		"session_key":         ids.sessionKey,
		"turn_id":             ids.turnID,
	})
}

func currentTurnMessages(messages []providers.Message, currentTurnStart int) []providers.Message {
	currentTurnStart = normalizeCurrentTurnStart(messages, currentTurnStart)
	return messages[currentTurnStart:]
}

// resolveMediaRefs resolves media:// refs in messages.
// For user messages: images get path tags only ([image:/path]) so the LLM
// can decide whether to view them via load_image or operate on the file.
// For tool messages: images are base64-encoded and appended as a synthetic
// user message only after the contiguous tool-message block ends, so we don't
// break the tool-results-must-immediately-follow-assistant constraint that
// LLM APIs enforce. When the turn's model takes video or audio natively
// (turn.nativeMedia), a video or audio file it takes rides in the same
// follow-up as a native media LocalRef (the provider gives the model the
// file itself).
// Only tool messages from the current turn may emit the synthetic user
// follow-up; historical tool results stay as plain path-tagged history.
// Other files always get path tags regardless of role.
// Returns a new slice; original messages are not mutated.
// turn is optional: its ids label the warning logged if currentTurnStart is
// out of range, and without it no video or audio is given natively.
func resolveMediaRefs(
	messages []providers.Message,
	store media.MediaStore,
	maxSize int,
	currentTurnStart int,
	turns ...mediaTurn,
) []providers.Message {
	if store == nil {
		return messages
	}
	var turn mediaTurn
	if len(turns) > 0 {
		turn = turns[0]
	}
	if clamped := normalizeCurrentTurnStart(messages, currentTurnStart); clamped != currentTurnStart {
		warnCurrentTurnStartClamped(messages, currentTurnStart, clamped, turn)
		currentTurnStart = clamped
	}

	result := make([]providers.Message, 0, len(messages))
	var pendingToolMedia []string

	for idx, m := range messages {
		// When leaving a tool-message block, flush any accumulated media
		// as a synthetic user message.
		if m.Role != "tool" && len(pendingToolMedia) > 0 {
			result = append(result, toolMediaFollowUpPromptMessage(pendingToolMedia))
			pendingToolMedia = nil
		}

		if len(m.Media) == 0 {
			result = append(result, m)
			if idx == len(messages)-1 && len(pendingToolMedia) > 0 {
				result = append(result, toolMediaFollowUpPromptMessage(pendingToolMedia))
				pendingToolMedia = nil
			}
			continue
		}

		msg := m
		resolved := make([]string, 0, len(m.Media))
		var pathTags []string

		for _, ref := range m.Media {
			if !strings.HasPrefix(ref, "media://") {
				resolved = append(resolved, ref)
				continue
			}

			localPath, meta, err := store.ResolveWithMeta(ref)
			if err != nil {
				fields := map[string]any{
					"ref":   ref,
					"error": err.Error(),
				}
				if idx < currentTurnStart {
					logger.DebugCF("agent", "Skipped stale historical media ref", fields)
				} else {
					logger.WarnCF("agent", "Failed to resolve media ref", fields)
				}
				continue
			}

			info, err := os.Stat(localPath)
			if err != nil {
				logger.WarnCF("agent", "Failed to stat media file", map[string]any{
					"path":  localPath,
					"error": err.Error(),
				})
				continue
			}

			mime := detectMIME(localPath, meta)

			// The only user-turn preview is an MP4 staged by the loader
			// from a structured channel reference. Ordinary uploads stay path tags.
			if m.Role == "user" && idx >= currentTurnStart && meta.Source == "tool:load_media" &&
				mime == "video/mp4" && turn.nativeMedia.Video {
				resolved = append(resolved, nativemedia.LocalRef(nativemedia.LocalMedia{
					MIME: mime, Kind: nativemedia.Video, Path: localPath, Seconds: meta.DurationSeconds,
				}))
				// A native preview already has its source label and video ID.
				// A second, temporary path in the same input confuses video reads.
				continue
			}
			pathTags = append(pathTags, buildPathTag(mime, localPath))
			if m.Role == "tool" && idx >= currentTurnStart {
				if strings.HasPrefix(mime, "image/") {
					dataURL := encodeImageToDataURL(localPath, mime, info, maxSize)
					if dataURL != "" {
						pendingToolMedia = append(pendingToolMedia, dataURL)
					}
				} else if kind, ok := nativemedia.KindForMIME(mime); ok && turn.nativeMedia.Has(kind) {
					pendingToolMedia = append(pendingToolMedia, nativemedia.LocalRef(nativemedia.LocalMedia{
						MIME:    mime,
						Kind:    kind,
						Path:    localPath,
						Seconds: mediaDuration(localPath, kind, meta),
					}))
				}
			}
		}

		msg.Media = resolved
		if len(pathTags) > 0 {
			msg.Content = injectPathTags(msg.Content, pathTags)
		}
		result = append(result, msg)

		// If this is the last message and we have pending media, flush them.
		if idx == len(messages)-1 && len(pendingToolMedia) > 0 {
			result = append(result, toolMediaFollowUpPromptMessage(pendingToolMedia))
			pendingToolMedia = nil
		}
	}

	return result
}

// mediaDuration is a native audio or video file's length, for its token
// estimate: what its producer recorded, or ffprobe's answer for audio (sent
// whole on every call of the turn) when nothing was recorded. 0 when
// unknown; an audio file of unknown length is then counted at the maximum.
func mediaDuration(localPath string, kind nativemedia.Kind, meta media.MediaMeta) float64 {
	if meta.DurationSeconds > 0 || kind != nativemedia.Audio {
		return meta.DurationSeconds
	}
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	probed, err := nativemedia.Probe(ctx, localPath)
	if err != nil {
		return 0
	}
	return probed.DurationSeconds
}

// encodeImageToDataURL base64-encodes an image file into a data URL.
// Returns empty string if the file exceeds maxSize or encoding fails.
func encodeImageToDataURL(localPath, mime string, info os.FileInfo, maxSize int) string {
	if info.Size() > int64(maxSize) {
		logger.WarnCF("agent", "Media file too large, skipping", map[string]any{
			"path":     localPath,
			"size":     info.Size(),
			"max_size": maxSize,
		})
		return ""
	}

	f, err := os.Open(localPath)
	if err != nil {
		logger.WarnCF("agent", "Failed to open media file", map[string]any{
			"path":  localPath,
			"error": err.Error(),
		})
		return ""
	}
	defer f.Close()

	prefix := "data:" + mime + ";base64,"
	encodedLen := base64.StdEncoding.EncodedLen(int(info.Size()))
	var buf bytes.Buffer
	buf.Grow(len(prefix) + encodedLen)
	buf.WriteString(prefix)

	encoder := base64.NewEncoder(base64.StdEncoding, &buf)
	_, copyErr := io.Copy(encoder, f)
	closeErr := encoder.Close()
	if copyErr != nil {
		logger.WarnCF("agent", "Failed to encode media file", map[string]any{
			"path":  localPath,
			"error": copyErr.Error(),
		})
		return ""
	}
	if closeErr != nil {
		logger.WarnCF("agent", "Failed to close base64 encoder", map[string]any{
			"path":  localPath,
			"error": closeErr.Error(),
		})
		return ""
	}

	return buf.String()
}

func buildArtifactTags(store media.MediaStore, refs []string) []string {
	if store == nil || len(refs) == 0 {
		return nil
	}

	tags := make([]string, 0, len(refs))
	for _, ref := range refs {
		localPath, meta, err := store.ResolveWithMeta(ref)
		if err != nil {
			continue
		}
		mime := detectMIME(localPath, meta)
		tags = append(tags, buildPathTag(mime, localPath))
	}

	return tags
}

func buildProviderAttachments(store media.MediaStore, refs []string) []providers.Attachment {
	if store == nil || len(refs) == 0 {
		return nil
	}

	attachments := make([]providers.Attachment, 0, len(refs))
	for _, ref := range refs {
		attachment := providers.Attachment{Ref: ref}
		if _, meta, err := store.ResolveWithMeta(ref); err == nil {
			attachment.Filename = meta.Filename
			attachment.ContentType = meta.ContentType
			attachment.Type = inferMediaType(meta.Filename, meta.ContentType)
		}
		attachments = append(attachments, attachment)
	}

	return attachments
}

// detectMIME determines the MIME type from metadata or magic-bytes detection.
// Returns empty string if detection fails.
func detectMIME(localPath string, meta media.MediaMeta) string {
	if meta.ContentType != "" {
		return meta.ContentType
	}
	kind, err := filetype.MatchFile(localPath)
	if err != nil || kind == filetype.Unknown {
		return ""
	}
	return kind.MIME.Value
}

// buildPathTag creates a structured tag exposing the local file path.
// Tag type is derived from MIME: [image:/path], [audio:/path], [video:/path], or [file:/path].
func buildPathTag(mime, localPath string) string {
	switch {
	case strings.HasPrefix(mime, "image/"):
		return "[image:" + localPath + "]"
	case strings.HasPrefix(mime, "audio/"):
		return "[audio:" + localPath + "]"
	case strings.HasPrefix(mime, "video/"):
		return "[video:" + localPath + "]"
	default:
		return "[file:" + localPath + "]"
	}
}

// injectPathTags replaces generic media tags in content with path-bearing versions,
// or appends if no matching generic tag is found. Channels emit a few different
// placeholder formats — [image], [image: photo], [image: filename.jpg] — so we
// match all of them via regex while leaving path tags ([image:/path]) untouched.
//
// When content is structured data (e.g., JSON from Feishu interactive cards or
// post messages), tags are only injected via placeholder replacement — never
// appended — to avoid corrupting the payload.
func injectPathTags(content string, tags []string) string {
	isStructured := looksLikeJSON(content)
	for _, tag := range tags {
		var pattern *regexp.Regexp
		switch {
		case strings.HasPrefix(tag, "[image:"):
			pattern = imagePlaceholderRegex
		case strings.HasPrefix(tag, "[audio:"):
			pattern = audioPlaceholderRegex
		case strings.HasPrefix(tag, "[video:"):
			pattern = videoPlaceholderRegex
		case strings.HasPrefix(tag, "[file:"):
			pattern = filePlaceholderRegex
		}

		if pattern != nil {
			if loc := pattern.FindStringIndex(content); loc != nil {
				content = content[:loc[0]] + tag + content[loc[1]:]
				continue
			}
		}

		if isStructured {
			content = tag + "\n" + content
			continue
		}

		if content == "" {
			content = tag
		} else {
			content += " " + tag
		}
	}
	return content
}

func looksLikeJSON(s string) bool {
	s = strings.TrimSpace(s)
	return len(s) > 1 && s[0] == '{'
}
