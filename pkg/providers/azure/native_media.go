package azure

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"mime/multipart"
	"net/http"
	"net/textproto"
	"net/url"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"time"

	"github.com/openai/openai-go/v3/responses"

	"github.com/sipeed/picoclaw/pkg/logger"
	"github.com/sipeed/picoclaw/pkg/providers/common"
	"github.com/sipeed/picoclaw/pkg/providers/nativemedia"
	orc "github.com/sipeed/picoclaw/pkg/providers/openai_responses_common"
	"github.com/sipeed/picoclaw/pkg/providers/protocoltypes"
)

// SupportsNativeMedia reports that this provider gives a model video and
// audio natively when its model entry declares native_media: video through
// the client-executed video_read tool, audio as an uploaded input_audio.
func (p *Provider) SupportsNativeMedia() bool {
	return true
}

// Video read budgets for one Chat call. The API takes less than 512 MiB of
// inline images and audio in a request, replayed reads included, and 64 MiB
// of decoded audio; these leave headroom under both.
const (
	maxVideoReadRounds    = 16
	videoReadInlineBudget = 400 << 20
	videoReadAudioBudget  = 48 << 20
)

// nativeMediaRequest is the native media of one Chat call: how each LocalRef
// in the messages is sent, and the local videos the model may read.
type nativeMediaRequest struct {
	kinds  nativemedia.Kinds
	parts  orc.NativeMediaParts
	videos map[string]*localVideo
	// native counts the refs sent as video references or audio files (not
	// as notes); a 400 about them is retried with notes instead.
	native int

	uploads    *nativemedia.Uploads
	ownUploads bool
}

type localVideo struct {
	path   string
	name   string
	meta   *nativemedia.Metadata
	metaOK bool
	err    error
}

func (m *nativeMediaRequest) hasVideo() bool { return len(m.videos) > 0 }

// close deletes the uploads of a call made outside an agent turn.
func (m *nativeMediaRequest) close() {
	if m == nil || !m.ownUploads || m.uploads == nil || m.uploads.Len() == 0 {
		return
	}
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	if _, err := m.uploads.Close(ctx); err != nil {
		logger.WarnCF("provider.responses", "Could not delete uploaded media files; they expire on their own",
			map[string]any{"error": err.Error(), "expires_after": nativemedia.UploadTTL.String()})
	}
}

// prepareNativeMedia decides how each LocalRef in messages is sent. Audio is
// uploaded once per turn (the turn's Uploads in ctx, or a call-scoped one
// deleted when Chat returns). A ref the model cannot take, or whose file
// cannot be sent, becomes a short note so the model knows it was not shown.
func (p *Provider) prepareNativeMedia(
	ctx context.Context,
	messages []protocoltypes.Message,
	options map[string]any,
) *nativeMediaRequest {
	m := &nativeMediaRequest{
		kinds:  nativemedia.KindsFromOptions(options),
		parts:  orc.NativeMediaParts{},
		videos: map[string]*localVideo{},
	}
	for _, msg := range messages {
		for _, ref := range msg.Media {
			if _, done := m.parts[ref]; done {
				continue
			}
			mime, kind, path, ok := nativemedia.ParseLocalRef(ref)
			if !ok {
				continue
			}
			name := filepath.Base(path)
			if !m.kinds.Has(kind) {
				m.parts[ref] = orc.TextPart(fmt.Sprintf("[%s %s is not shown: this model does not take %s input]",
					kind, name, kind))
				continue
			}
			switch kind {
			case nativemedia.Video:
				id := videoID(path)
				m.videos[id] = &localVideo{path: path, name: name}
				m.parts[ref] = orc.VideoReferencePart(id)
				m.native++
			case nativemedia.Audio:
				fileID, err := p.uploadAudio(ctx, m, path, mime)
				if err != nil {
					logger.WarnCF("provider.responses", "Audio not given to the model", map[string]any{
						"file":  name,
						"error": err.Error(),
					})
					m.parts[ref] = orc.TextPart(fmt.Sprintf("[audio %s could not be given to you: %s]",
						name, err.Error()))
					continue
				}
				m.parts[ref] = orc.AudioFilePart(fileID)
				m.native++
			}
		}
	}
	return m
}

// dropNative replaces every video reference and audio file with a note that
// carries reason, after the API refused them.
func (m *nativeMediaRequest) dropNative(messages []protocoltypes.Message, reason string) {
	for _, msg := range messages {
		for _, ref := range msg.Media {
			_, kind, path, ok := nativemedia.ParseLocalRef(ref)
			if !ok || !m.kinds.Has(kind) {
				continue
			}
			m.parts[ref] = orc.TextPart(fmt.Sprintf("[%s %s could not be given to you: %s]",
				kind, filepath.Base(path), reason))
		}
	}
	m.videos = map[string]*localVideo{}
	m.native = 0
}

var videoIDUnsafe = regexp.MustCompile(`[^A-Za-z0-9._-]+`)

// videoID names a local video for the model: its file name (so the model can
// tell several apart) and a short hash of the path (so two files with one
// name differ). The same path always gets the same id, which keeps the
// request prefix stable for prompt caching.
func videoID(path string) string {
	sum := sha256.Sum256([]byte(path))
	name := videoIDUnsafe.ReplaceAllString(filepath.Base(path), "_")
	if len(name) > 48 {
		name = name[:48]
	}
	return name + "-" + hex.EncodeToString(sum[:4])
}

func (p *Provider) uploadAudio(ctx context.Context, m *nativeMediaRequest, path, mime string) (string, error) {
	info, err := os.Stat(path)
	if err != nil {
		return "", errors.New("the file is gone")
	}
	if info.Size() > nativemedia.MaxAudioBytes {
		return "", fmt.Errorf("it is %d bytes; the model takes at most %d", info.Size(), nativemedia.MaxAudioBytes)
	}
	if m.uploads == nil {
		m.uploads = nativemedia.UploadsFromContext(ctx)
		if m.uploads == nil {
			m.uploads = nativemedia.NewUploads()
			m.ownUploads = true
		}
	}
	key := strings.Join([]string{
		p.uploadOwner(), path, strconv.FormatInt(info.Size(), 10),
		strconv.FormatInt(info.ModTime().UnixNano(), 10),
	}, "|")
	return m.uploads.FileID(ctx, key,
		func(ctx context.Context) (string, error) { return p.uploadFile(ctx, path, mime) },
		p.deleteFile,
	)
}

// uploadOwner names the account an upload belongs to, so a file uploaded with
// one key is never referenced with another.
func (p *Provider) uploadOwner() string {
	if p.tokenSource != nil {
		return p.apiBase + "|token-source"
	}
	sum := sha256.Sum256([]byte(p.apiKey))
	return p.apiBase + "|" + hex.EncodeToString(sum[:6])
}

func (p *Provider) filesURL(parts ...string) (string, error) {
	filesPath := strings.TrimSuffix(p.responsesPath, "responses") + "files"
	return url.JoinPath(p.apiBase, append([]string{filesPath}, parts...)...)
}

// uploadFile uploads path to the Files API (purpose user_data) with an
// expiry, streaming the file so a large recording is never held in memory.
func (p *Provider) uploadFile(ctx context.Context, path, mime string) (string, error) {
	requestURL, err := p.filesURL()
	if err != nil {
		return "", err
	}
	f, err := os.Open(path)
	if err != nil {
		return "", errors.New("the file cannot be opened")
	}
	defer f.Close()

	pr, pw := io.Pipe()
	mw := multipart.NewWriter(pw)
	go func() {
		writeErr := writeUploadForm(mw, f, filepath.Base(path), mime)
		if writeErr == nil {
			writeErr = mw.Close()
		}
		pw.CloseWithError(writeErr)
	}()

	req, err := http.NewRequestWithContext(ctx, http.MethodPost, requestURL, pr)
	if err != nil {
		return "", err
	}
	req.Header.Set("Content-Type", mw.FormDataContentType())
	if err = p.authorize(ctx, req); err != nil {
		return "", err
	}
	resp, err := p.httpClient.Do(req)
	if err != nil {
		return "", fmt.Errorf("upload failed: %w", err)
	}
	defer resp.Body.Close()
	body, _ := io.ReadAll(io.LimitReader(resp.Body, maxErrorBodyBytes))
	if resp.StatusCode != http.StatusOK {
		return "", fmt.Errorf("upload failed (HTTP %d): %s", resp.StatusCode, apiErrorMessage(body))
	}
	var created struct {
		ID string `json:"id"`
	}
	if err := json.Unmarshal(body, &created); err != nil || created.ID == "" {
		return "", errors.New("upload failed: no file id in the response")
	}
	logger.InfoCF("provider.responses", "Uploaded audio for the model", map[string]any{
		"file":          filepath.Base(path),
		"file_id":       created.ID,
		"expires_after": nativemedia.UploadTTL.String(),
	})
	return created.ID, nil
}

func writeUploadForm(mw *multipart.Writer, f io.Reader, name, mime string) error {
	fields := [][2]string{
		{"purpose", "user_data"},
		{"expires_after[anchor]", "created_at"},
		{"expires_after[seconds]", strconv.Itoa(int(nativemedia.UploadTTL / time.Second))},
	}
	for _, field := range fields {
		if err := mw.WriteField(field[0], field[1]); err != nil {
			return err
		}
	}
	header := textproto.MIMEHeader{}
	header.Set("Content-Disposition", fmt.Sprintf(`form-data; name="file"; filename=%q`, "picoclaw-"+name))
	header.Set("Content-Type", mime)
	part, err := mw.CreatePart(header)
	if err != nil {
		return err
	}
	_, err = io.Copy(part, f)
	return err
}

// deleteFile deletes one uploaded file. A file already gone counts as
// deleted.
func (p *Provider) deleteFile(ctx context.Context, fileID string) error {
	requestURL, err := p.filesURL(fileID)
	if err != nil {
		return err
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodDelete, requestURL, nil)
	if err != nil {
		return err
	}
	if err = p.authorize(ctx, req); err != nil {
		return err
	}
	resp, err := p.httpClient.Do(req)
	if err != nil {
		return fmt.Errorf("delete %s: %w", fileID, err)
	}
	defer resp.Body.Close()
	body, _ := io.ReadAll(io.LimitReader(resp.Body, maxErrorBodyBytes))
	if resp.StatusCode != http.StatusOK && resp.StatusCode != http.StatusNotFound {
		return fmt.Errorf("delete %s: HTTP %d: %s", fileID, resp.StatusCode, apiErrorMessage(body))
	}
	return nil
}

// buildTools translates the function tools and, for a model that watches
// video, declares video_read. It is declared whenever the request has
// function tools (so the tool list, the head of the cached prompt prefix,
// does not change when a video appears) or a video to read.
func buildTools(
	tools []ToolDefinition,
	options map[string]any,
	media *nativeMediaRequest,
) []responses.ToolUnionParam {
	var out []responses.ToolUnionParam
	if len(tools) > 0 {
		enableWebSearch, _ := options["native_search"].(bool)
		out = orc.TranslateTools(tools, enableWebSearch)
	}
	if media.kinds.Video && (len(out) > 0 || media.hasVideo()) {
		out = append(out, orc.VideoReadTool())
	}
	return out
}

// mediaRejected reports whether a 400 body blames the request's audio,
// video or uploaded file rather than the request as a whole.
func mediaRejected(body []byte) bool {
	lower := strings.ToLower(string(body))
	for _, marker := range []string{"audio", "video", "file"} {
		if strings.Contains(lower, marker) {
			return true
		}
	}
	return false
}

// apiErrorMessage returns an API error body's message, or a short preview.
func apiErrorMessage(body []byte) string {
	var parsed struct {
		Error struct {
			Message string `json:"message"`
		} `json:"error"`
	}
	if err := json.Unmarshal(body, &parsed); err == nil && parsed.Error.Message != "" {
		msg := parsed.Error.Message
		if len(msg) > 300 {
			msg = msg[:300] + "..."
		}
		return msg
	}
	return common.ResponsePreview(body, 200)
}

// readBudget is what one Chat call may still return in video reads.
type readBudget struct {
	inline int64
	audio  int64
}

// serveVideoReads answers the model's client video calls until it answers
// with text or function calls. Each round sends the request so far, the
// previous response's output and the app's answers to its calls, as the API
// asks for stateless requests. The reads stay in this call: the next call of
// the turn sends the video reference again, not the frames, so the model
// reads again if it needs to. It returns the last response and the usage of
// every request it made, so spend counts every read.
func (p *Provider) serveVideoReads(
	ctx context.Context,
	requestURL string,
	requestBody *responses.ResponseNewParams,
	apiResp *responses.Response,
	media *nativeMediaRequest,
	model string,
) (*responses.Response, *protocoltypes.UsageInfo, error) {
	usage := orc.ResponseUsage(apiResp)
	budget := readBudget{inline: videoReadInlineBudget, audio: videoReadAudioBudget}

	for round := 1; ; round++ {
		calls := orc.ClientVideoCalls(apiResp.Output)
		if len(calls) == 0 {
			break
		}
		if orc.HasFunctionCalls(apiResp.Output) {
			// The agent loop runs the function calls; reads asked for in the
			// same step are dropped, and the model can ask again next step.
			logger.InfoCF("provider.responses", "Video reads dropped beside function calls",
				map[string]any{"model": model, "reads": len(calls)})
			break
		}
		if round > maxVideoReadRounds+1 {
			logger.WarnCF("provider.responses", "Model kept reading video past the read limit",
				map[string]any{"model": model, "rounds": round - 1})
			break
		}

		items := append(responses.ResponseInputParam(nil), requestBody.Input.OfInputItemList...)
		items = append(items, orc.OutputAsInput(apiResp.Output)...)
		stats := map[string]any{"model": model, "round": round, "reads": len(calls)}
		for _, call := range calls {
			if round > maxVideoReadRounds {
				items = append(items, orc.VideoCallFailure(call,
					"No more video reads in this step: answer from what you have already read."))
				continue
			}
			items = append(items, media.answer(ctx, call, &budget, stats))
		}
		requestBody.Input = responses.ResponseNewParamsInputUnion{OfInputItemList: items}
		logger.InfoCF("provider.responses", "Served video reads", stats)

		resp, err := p.send(ctx, requestURL, *requestBody)
		if err != nil {
			return nil, nil, err
		}
		if resp.StatusCode != http.StatusOK {
			apiErr := common.HandleErrorResponse(resp, p.apiBase)
			resp.Body.Close()
			return nil, nil, apiErr
		}
		var next responses.Response
		err = json.NewDecoder(resp.Body).Decode(&next)
		resp.Body.Close()
		if err != nil {
			return nil, nil, err
		}
		apiResp = &next
		usage = orc.AddUsage(usage, orc.ResponseUsage(apiResp))
	}
	return apiResp, usage, nil
}

// answer serves one client video call from the local file.
func (m *nativeMediaRequest) answer(
	ctx context.Context,
	call orc.ClientVideoCall,
	budget *readBudget,
	stats map[string]any,
) responses.ResponseInputItemUnionParam {
	video, ok := m.videos[call.VideoID]
	if !ok {
		return orc.VideoCallFailure(call, fmt.Sprintf("There is no video with id %q.", call.VideoID))
	}
	if !video.metaOK && video.err == nil {
		meta, err := nativemedia.Probe(ctx, video.path)
		if err != nil {
			video.err = err
		} else {
			video.meta, video.metaOK = &meta, true
		}
	}
	if video.err != nil {
		logger.WarnCF("provider.responses", "Video cannot be read", map[string]any{
			"video_id": call.VideoID,
			"error":    video.err.Error(),
		})
		return orc.VideoCallFailure(call, "This video cannot be read on this machine.")
	}
	if call.Type == orc.VideoMetadataCallType {
		return orc.VideoMetadataOutput(call.CallID, *video.meta)
	}

	result, err := nativemedia.Read(ctx, video.path, *video.meta, call.Read)
	if err != nil {
		var readErr *nativemedia.ReadError
		if errors.As(err, &readErr) {
			return orc.VideoCallFailure(call, readErr.Error())
		}
		logger.WarnCF("provider.responses", "Video read failed", map[string]any{
			"video_id": call.VideoID,
			"error":    err.Error(),
		})
		return orc.VideoCallFailure(call, "This read failed. Try a shorter range.")
	}
	audioBytes := int64(result.AudioSeconds() * nativemedia.AudioBytesPerSecond)
	if result.InlineBytes() > budget.inline {
		return orc.VideoCallFailure(call, fmt.Sprintf(
			"This read is %d MB, more than the %d MB left for reads in this step: "+
				"ask for fewer frames, a smaller size or a shorter range.",
			result.InlineBytes()>>20, budget.inline>>20))
	}
	if audioBytes > budget.audio {
		return orc.VideoCallFailure(call, fmt.Sprintf(
			"This read has %.0f s of audio, more than the %.0f s left in this step: "+
				"ask for frames only or a shorter range.",
			result.AudioSeconds(), float64(budget.audio)/nativemedia.AudioBytesPerSecond))
	}
	budget.inline -= result.InlineBytes()
	budget.audio -= audioBytes
	stats["frames"] = addInt(stats["frames"], len(result.Frames))
	stats["audio_seconds"] = addFloat(stats["audio_seconds"], result.AudioSeconds())
	stats["inline_bytes"] = addInt(stats["inline_bytes"], int(result.InlineBytes()))
	return orc.VideoReadOutput(call.CallID, result)
}

func addInt(v any, n int) int {
	prev, _ := v.(int)
	return prev + n
}

func addFloat(v any, n float64) float64 {
	prev, _ := v.(float64)
	return prev + n
}
