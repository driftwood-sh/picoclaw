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

// Video read budgets for one Chat call. Every read round re-sends the reads
// before it, so a call's reads add up in one request. The API takes less
// than 512 MiB of inline images and audio in a request and 64 MiB of decoded
// audio; the byte budgets leave headroom under both. The token budget is
// worked out per round from the request's real size (readTokenBudget).
const (
	maxVideoReadRounds    = 16
	videoReadInlineBudget = 400 << 20
	videoReadAudioBudget  = 48 << 20
	// readTokenMargin is kept free under the input limit for the round's
	// own text and the API's accounting differences.
	readTokenMargin = 4096
	// readCallTokens is the cost of answering one call besides its media.
	readCallTokens = 64
	// minUsefulReadTokens: below this the model is told to stop reading.
	minUsefulReadTokens = 2048
)

// nativeMediaRequest is the native media of one Chat call: how each LocalRef
// in the messages is sent, and the local videos the model may read.
type nativeMediaRequest struct {
	kinds  nativemedia.Kinds
	parts  orc.NativeMediaParts
	videos map[string]*localVideo
	// native counts the refs sent as video references or audio files (not
	// as notes); an API refusal of them is retried with notes instead.
	native int
	// fileIDs are the uploaded files the request references.
	fileIDs []string
	// contextWindow is the agent's context window (0 unknown).
	contextWindow int

	uploads    *nativemedia.Uploads
	ownUploads bool
	quota      *nativemedia.ReadQuota
}

type localVideo struct {
	path string
	name string
	// meta is the video's metadata. A video is only offered to the model
	// once it has been probed, so every metadata call the model makes on
	// it can be answered with this.
	meta nativemedia.Metadata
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
// deleted when Chat returns). A video is probed first: the model asks for a
// video's metadata before it reads, and the API takes nothing but metadata
// as the answer, so a video that cannot be probed is never offered. A ref
// the model cannot take, or whose file cannot be sent, becomes a short note
// so the model knows it was not shown.
func (p *Provider) prepareNativeMedia(
	ctx context.Context,
	messages []protocoltypes.Message,
	options map[string]any,
) *nativeMediaRequest {
	m := &nativeMediaRequest{
		kinds:         nativemedia.KindsFromOptions(options),
		parts:         orc.NativeMediaParts{},
		videos:        map[string]*localVideo{},
		contextWindow: nativemedia.ContextWindowFromOptions(options),
		quota:         nativemedia.ReadQuotaFromContext(ctx),
	}
	if m.quota == nil {
		m.quota = nativemedia.NewReadQuota()
	}
	for _, msg := range messages {
		for _, ref := range msg.Media {
			if _, done := m.parts[ref]; done {
				continue
			}
			local, ok := nativemedia.ParseLocalRef(ref)
			if !ok {
				continue
			}
			kind, path := local.Kind, local.Path
			name := filepath.Base(path)
			if !m.kinds.Has(kind) {
				m.parts[ref] = orc.TextPart(fmt.Sprintf("[%s %s is not shown: this model does not take %s input]",
					kind, name, kind))
				continue
			}
			switch kind {
			case nativemedia.Video:
				id := videoID(path)
				if _, probed := m.videos[id]; !probed {
					meta, err := nativemedia.Probe(ctx, path)
					if err != nil {
						logger.WarnCF("provider.responses", "Video not given to the model", map[string]any{
							"file":  name,
							"error": err.Error(),
						})
						m.parts[ref] = orc.TextPart(unshownNote(kind, name, probeFailure(err)))
						continue
					}
					m.videos[id] = &localVideo{path: path, name: name, meta: meta}
				}
				m.parts[ref] = orc.VideoReferencePart(id)
				m.native++
			case nativemedia.Audio:
				fileID, err := p.uploadAudio(ctx, m, path, local.MIME)
				if err != nil {
					logger.WarnCF("provider.responses", "Audio not given to the model", map[string]any{
						"file":  name,
						"error": err.Error(),
					})
					m.parts[ref] = orc.TextPart(unshownNote(kind, name, err.Error()))
					continue
				}
				m.parts[ref] = orc.AudioFilePart(fileID)
				m.fileIDs = append(m.fileIDs, fileID)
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
			local, ok := nativemedia.ParseLocalRef(ref)
			if !ok || !m.kinds.Has(local.Kind) {
				continue
			}
			m.parts[ref] = orc.TextPart(unshownNote(local.Kind, filepath.Base(local.Path), reason))
		}
	}
	m.videos = map[string]*localVideo{}
	m.fileIDs = nil
	m.native = 0
}

// unshownNote tells the model a media file was not given to it, and that it
// has not been reviewed, so it cannot report the file as watched or heard.
func unshownNote(kind nativemedia.Kind, name, reason string) string {
	return fmt.Sprintf("[%s %s could not be given to you: %s (it was not shown and has not been reviewed)]",
		kind, name, reason)
}

// probeFailure says, for the model, why a video could not be probed. It
// never carries ffprobe's own output, which names local paths.
func probeFailure(err error) string {
	if errors.Is(err, nativemedia.ErrNoFFmpeg) {
		return err.Error()
	}
	return "the file could not be read as a video on this machine"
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

// apiError is an OpenAI error body's fields.
type apiError struct {
	Message string `json:"message"`
	Code    string `json:"code"`
	Param   string `json:"param"`
}

func parseAPIError(body []byte) apiError {
	var parsed struct {
		Error apiError `json:"error"`
	}
	_ = json.Unmarshal(body, &parsed)
	return parsed.Error
}

// mediaErrorCodes are the API error codes that blame the request's native
// media. context_length_exceeded is one while the request carries media:
// the retry without it tells the model the media did not fit, and a history
// that is too long on its own fails again and reaches the agent's
// compaction as before.
var mediaErrorCodes = map[string]bool{
	"invalid_audio_data":      true,
	"audio_too_large":         true,
	"context_length_exceeded": true,
}

// rejected reports whether an API refusal blames the request's native
// media, by the API's own fields: one of mediaErrorCodes, a param naming a
// part's file_id or video_id ("input[3].content[1].file_id"), or a 404 for
// one of the files the request references ("Files [file-...] were not
// found": an upload that expired or was deleted).
func (m *nativeMediaRequest) rejected(status int, body []byte) bool {
	if m.native == 0 {
		return false
	}
	e := parseAPIError(body)
	// A video reference can fail before the first metadata call. Repeating
	// that input can reproduce the same generation error on every attempt.
	if status == http.StatusInternalServerError {
		return m.hasVideo() && strings.HasPrefix(e.Message, "The model produced invalid content.")
	}
	if mediaErrorCodes[e.Code] {
		return true
	}
	if strings.HasSuffix(e.Param, ".file_id") || strings.HasSuffix(e.Param, ".video_id") {
		return true
	}
	if status == http.StatusNotFound {
		for _, id := range m.fileIDs {
			if strings.Contains(e.Message, id) {
				return true
			}
		}
	}
	return false
}

// apiErrorMessage returns an API error body's message, or a short preview.
func apiErrorMessage(body []byte) string {
	if msg := parseAPIError(body).Message; msg != "" {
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
	// tokens is what this round's reads may add, from readTokenBudget.
	tokens int
	limit  int
}

// inputLimit is the most input tokens a request of this call may have: the
// agent's context window less the output reserve, and never past OpenAI's
// long-context line (a request over it bills every token at twice the rate).
func (m *nativeMediaRequest) inputLimit(maxOutput int64) int {
	limit := nativemedia.LongContextInputTokens
	if m.contextWindow > 0 {
		if window := m.contextWindow - int(maxOutput); window < limit {
			limit = window
		}
	}
	return limit - readTokenMargin
}

// readTokenBudget is what a round's reads may add: the input limit less the
// request so far, which is the request that asked for them (its
// input_tokens) plus its output, re-sent with the answers.
func readTokenBudget(limit int, asked *responses.Response) int {
	return limit - int(asked.Usage.InputTokens) - int(asked.Usage.OutputTokens)
}

// serveVideoReads answers the model's client video calls until it answers
// with text or function calls. Each round sends the request so far, the
// previous response's output and the app's answers to its calls, as the API
// asks for stateless requests. The reads stay in this call: the next call of
// the turn sends the video reference again, not the frames, so the model
// reads again if it needs to.
//
// A read never fails the call: one past the budget is answered with a
// message asking for less, and a round the API refuses (400, 413) is sent
// again with its reads answered that way; if that is refused too, the call
// is made without the video (withoutVideo). So a read never reaches the
// agent as a context overflow, and never triggers history compaction.
// Only reads are ever refused this way: a metadata call is answered with
// the video's metadata in every round (answerCalls).
//
// It returns the last response and the usage of each earlier request, in
// order: every request is its own usage record (a request's size decides
// whether it bills at the long-context rate).
func (p *Provider) serveVideoReads(
	ctx context.Context,
	requestURL string,
	requestBody *responses.ResponseNewParams,
	apiResp *responses.Response,
	media *nativeMediaRequest,
	model string,
	withoutVideo func(reason string) (*responses.Response, error),
) (*responses.Response, []protocoltypes.UsageInfo, error) {
	var earlier []protocoltypes.UsageInfo
	budget := readBudget{inline: videoReadInlineBudget, audio: videoReadAudioBudget}
	budget.limit = media.inputLimit(requestBody.MaxOutputTokens.Value)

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
		if u := orc.ResponseUsage(apiResp); u != nil {
			earlier = append(earlier, *u)
		}

		base := append(responses.ResponseInputParam(nil), requestBody.Input.OfInputItemList...)
		base = append(base, orc.OutputAsInput(apiResp.Output)...)
		budget.tokens = readTokenBudget(budget.limit, apiResp) - readCallTokens*len(calls)
		stats := map[string]any{"model": model, "round": round, "reads": len(calls), "token_budget": budget.tokens}
		refuseReads := ""
		if round > maxVideoReadRounds {
			refuseReads = "No more video reads in this step: answer from what you have already read."
		}
		items, unanswerable := media.answerCalls(ctx, base, calls, &budget, stats, refuseReads)
		if unanswerable != "" {
			logger.WarnCF("provider.responses", "Video call cannot be answered; answering without the video",
				map[string]any{"model": model, "round": round, "error": unanswerable})
			final, err := withoutVideo(unanswerable)
			return final, earlier, err
		}
		logger.InfoCF("provider.responses", "Served video reads", stats)

		next, refusal, err := p.sendReadRound(ctx, requestURL, requestBody, items)
		if err != nil {
			return nil, nil, err
		}
		if refusal != "" {
			logger.WarnCF("provider.responses", "API refused a video read round; asking the model for less",
				map[string]any{"model": model, "round": round, "error": refusal})
			items, unanswerable = media.answerCalls(ctx, base, calls, &budget, stats, fmt.Sprintf(
				"This read could not be sent (%s): ask for fewer frames, a smaller frame size or a "+
					"shorter range.", refusal))
			if unanswerable != "" {
				final, withoutErr := withoutVideo(unanswerable)
				return final, earlier, withoutErr
			}
			next, refusal, err = p.sendReadRound(ctx, requestURL, requestBody, items)
			if err != nil {
				return nil, nil, err
			}
			if refusal != "" {
				logger.WarnCF(
					"provider.responses",
					"API refused the video read round again; answering without the video",
					map[string]any{"model": model, "round": round, "error": refusal},
				)
				final, err := withoutVideo("its reads could not be sent: " + refusal)
				return final, earlier, err
			}
		}
		apiResp = next
	}
	return apiResp, earlier, nil
}

// answerCalls answers a round's client video calls on top of base. A
// metadata call always gets the video's metadata: it is all the API takes
// for one (a string answer is refused, "Client metadata calls require video
// metadata"), and it costs no frames, so it is answered even in a round
// whose reads are refused. A read is served, or answered with refuseReads
// when that is set. unanswerable is not empty when the round cannot be sent
// at all, because a metadata call names a video this request does not have:
// the caller answers without the video.
func (m *nativeMediaRequest) answerCalls(
	ctx context.Context,
	base responses.ResponseInputParam,
	calls []orc.ClientVideoCall,
	budget *readBudget,
	stats map[string]any,
	refuseReads string,
) (items responses.ResponseInputParam, unanswerable string) {
	items = append(responses.ResponseInputParam(nil), base...)
	for _, call := range calls {
		switch {
		case call.Type == orc.VideoMetadataCallType:
			video, ok := m.videos[call.VideoID]
			if !ok {
				return nil, fmt.Sprintf("its reads could not be served: the model asked for the metadata of "+
					"a video (%q) that is not in this request", call.VideoID)
			}
			items = append(items, orc.VideoMetadataOutput(call.CallID, video.meta))
		case refuseReads != "":
			items = append(items, orc.VideoReadFailure(call.CallID, refuseReads))
		default:
			items = append(items, m.answerRead(ctx, call, budget, stats))
		}
	}
	return items, ""
}

// sendReadRound sends one read round with input items. A 400 or 413 is the
// API refusing the round (too large, or a read it will not take): it is
// returned as refusal, never as an error, so the caller can ask for less.
func (p *Provider) sendReadRound(
	ctx context.Context,
	requestURL string,
	requestBody *responses.ResponseNewParams,
	items responses.ResponseInputParam,
) (*responses.Response, string, error) {
	requestBody.Input = responses.ResponseNewParamsInputUnion{OfInputItemList: items}
	resp, err := p.send(ctx, requestURL, *requestBody)
	if err != nil {
		return nil, "", err
	}
	defer resp.Body.Close()
	switch resp.StatusCode {
	case http.StatusOK:
	case http.StatusBadRequest, http.StatusRequestEntityTooLarge:
		body, _ := io.ReadAll(io.LimitReader(resp.Body, maxErrorBodyBytes))
		return nil, apiErrorMessage(body), nil
	default:
		return nil, "", common.HandleErrorResponse(resp, p.apiBase)
	}
	var next responses.Response
	if err := json.NewDecoder(resp.Body).Decode(&next); err != nil {
		return nil, "", err
	}
	return &next, "", nil
}

// answerRead serves one client video_read_call from the local file. A read
// is planned and checked against the round's token and byte budgets and the
// turn's allowance before anything is decoded; one that does not fit is
// answered with what to ask for instead.
func (m *nativeMediaRequest) answerRead(
	ctx context.Context,
	call orc.ClientVideoCall,
	budget *readBudget,
	stats map[string]any,
) responses.ResponseInputItemUnionParam {
	video, ok := m.videos[call.VideoID]
	if !ok {
		return orc.VideoReadFailure(call.CallID, fmt.Sprintf("There is no video with id %q.", call.VideoID))
	}

	plan, err := nativemedia.PlanRead(video.meta, call.Read)
	if err != nil {
		return orc.VideoReadFailure(call.CallID, err.Error())
	}
	if refusal := budget.refuse(plan); refusal != "" {
		stats["refused"] = addInt(stats["refused"], 1)
		return orc.VideoReadFailure(call.CallID, refusal)
	}
	if ok, leftTokens, leftFrames := m.quota.Take(plan.EstimatedTokens, plan.Frames); !ok {
		stats["refused"] = addInt(stats["refused"], 1)
		return orc.VideoReadFailure(call.CallID, fmt.Sprintf(
			"This turn's video allowance is nearly used up (%d tokens and %d frames left, this read needs "+
				"about %d tokens and %d frames): answer from what you have already read, or read much less.",
			leftTokens, leftFrames, plan.EstimatedTokens, plan.Frames))
	}

	result, err := nativemedia.ExecuteRead(ctx, video.path, plan)
	if err != nil {
		var readErr *nativemedia.ReadError
		if errors.As(err, &readErr) {
			return orc.VideoReadFailure(call.CallID, readErr.Error())
		}
		logger.WarnCF("provider.responses", "Video read failed", map[string]any{
			"video_id": call.VideoID,
			"error":    err.Error(),
		})
		return orc.VideoReadFailure(call.CallID, "This read failed. Try a shorter range.")
	}
	// The estimate bounds the frames; a decoded read past the byte budget
	// (pathological frames) is still refused rather than sent.
	if result.InlineBytes() > budget.inline {
		stats["refused"] = addInt(stats["refused"], 1)
		return orc.VideoReadFailure(call.CallID, fmt.Sprintf(
			"This read is %d MB, more than the %d MB left for reads in this step: "+
				"ask for fewer frames, a smaller size or a shorter range.",
			result.InlineBytes()>>20, budget.inline>>20))
	}
	budget.tokens -= plan.EstimatedTokens
	budget.inline -= result.InlineBytes()
	budget.audio -= int64(plan.AudioSeconds() * nativemedia.AudioBytesPerSecond)
	stats["frames"] = addInt(stats["frames"], len(result.Frames))
	stats["audio_seconds"] = addFloat(stats["audio_seconds"], result.AudioSeconds())
	stats["est_tokens"] = addInt(stats["est_tokens"], plan.EstimatedTokens)
	stats["inline_bytes"] = addInt(stats["inline_bytes"], int(result.InlineBytes()))
	return orc.VideoReadOutput(call.CallID, result)
}

// refuse returns why a planned read does not fit what is left of the round,
// or "" when it fits.
func (b *readBudget) refuse(plan nativemedia.ReadPlan) string {
	if b.tokens < minUsefulReadTokens {
		return fmt.Sprintf("No room is left in this request for more video (it must stay under %d input "+
			"tokens): answer from what you have already read.", b.limit)
	}
	if plan.EstimatedTokens > b.tokens {
		msg := fmt.Sprintf("This read would add about %d tokens, more than the %d left in this request (it "+
			"must stay under %d input tokens). Ask for fewer frames (a lower fps or a shorter range) or a "+
			"smaller frame size", plan.EstimatedTokens, b.tokens, b.limit)
		if plan.Frames > 0 {
			msg += fmt.Sprintf("; at %dx%d a frame costs up to %d tokens", plan.Width, plan.Height,
				nativemedia.FrameTokens(plan.Width, plan.Height))
		}
		return msg + "."
	}
	if plan.EstimatedBytes > b.inline {
		return fmt.Sprintf("This read would send about %d MB, more than the %d MB left for reads in this step: "+
			"ask for fewer frames, a smaller size or a shorter range.", plan.EstimatedBytes>>20, b.inline>>20)
	}
	if audio := int64(plan.AudioSeconds() * nativemedia.AudioBytesPerSecond); audio > b.audio {
		return fmt.Sprintf("This read has %.0f s of audio, more than the %.0f s left in this step: "+
			"ask for frames only or a shorter range.",
			plan.AudioSeconds(), float64(b.audio)/nativemedia.AudioBytesPerSecond)
	}
	return ""
}

func addInt(v any, n int) int {
	prev, _ := v.(int)
	return prev + n
}

func addFloat(v any, n float64) float64 {
	prev, _ := v.(float64)
	return prev + n
}
