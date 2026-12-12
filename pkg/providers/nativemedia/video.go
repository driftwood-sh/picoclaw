package nativemedia

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"time"
)

// ErrNoFFmpeg reports that ffmpeg or ffprobe is not on PATH. Native video
// and audio need both: the video is read from the local file, and every file
// is checked before it is given to the model.
var ErrNoFFmpeg = errors.New("ffmpeg and ffprobe must be installed on this machine to watch video or hear audio")

// Metadata is a media file's description, and the answer to the model's
// video_metadata_call.
type Metadata struct {
	DurationSeconds float64 `json:"duration_seconds"`
	Width           int     `json:"width"`
	Height          int     `json:"height"`
	SourceFPS       float64 `json:"source_fps"`
	HasAudio        bool    `json:"has_audio"`
	HasVideo        bool    `json:"-"`
}

// Probe describes a local media file with ffprobe.
func Probe(ctx context.Context, path string) (Metadata, error) {
	ffprobe, err := exec.LookPath("ffprobe")
	if err != nil {
		return Metadata{}, ErrNoFFmpeg
	}
	ctx, cancel := context.WithTimeout(ctx, 30*time.Second)
	defer cancel()
	var stderr bytes.Buffer
	cmd := exec.CommandContext(ctx, ffprobe, "-v", "error", "-print_format", "json",
		"-show_format", "-show_streams", path)
	cmd.Stderr = &stderr
	out, err := cmd.Output()
	if err != nil {
		return Metadata{}, fmt.Errorf("ffprobe could not read the file: %s", firstLine(stderr.String(), err))
	}
	return parseProbe(out)
}

type probeOutput struct {
	Format struct {
		Duration string `json:"duration"`
	} `json:"format"`
	Streams []struct {
		CodecType    string `json:"codec_type"`
		Width        int    `json:"width"`
		Height       int    `json:"height"`
		AvgFrameRate string `json:"avg_frame_rate"`
		RFrameRate   string `json:"r_frame_rate"`
		Duration     string `json:"duration"`
		Disposition  struct {
			AttachedPic int `json:"attached_pic"`
		} `json:"disposition"`
	} `json:"streams"`
}

func parseProbe(raw []byte) (Metadata, error) {
	var p probeOutput
	if err := json.Unmarshal(raw, &p); err != nil {
		return Metadata{}, fmt.Errorf("ffprobe output: %w", err)
	}
	var m Metadata
	m.DurationSeconds, _ = strconv.ParseFloat(p.Format.Duration, 64)
	for _, s := range p.Streams {
		switch s.CodecType {
		case "audio":
			m.HasAudio = true
		case "video":
			// Cover art in an audio file is a one-frame "video" stream.
			if s.Disposition.AttachedPic != 0 || m.HasVideo {
				continue
			}
			m.HasVideo = true
			m.Width, m.Height = s.Width, s.Height
			m.SourceFPS = parseRate(s.AvgFrameRate)
			if m.SourceFPS == 0 {
				m.SourceFPS = parseRate(s.RFrameRate)
			}
		}
		if m.DurationSeconds == 0 {
			m.DurationSeconds, _ = strconv.ParseFloat(s.Duration, 64)
		}
	}
	m.SourceFPS = math.Round(m.SourceFPS*1000) / 1000
	return m, nil
}

func parseRate(rate string) float64 {
	num, den, found := strings.Cut(rate, "/")
	n, err := strconv.ParseFloat(num, 64)
	if err != nil {
		return 0
	}
	if !found {
		return n
	}
	d, err := strconv.ParseFloat(den, 64)
	if err != nil || d == 0 {
		return 0
	}
	return n / d
}

// ReadRequest is one video_read_call: a time range and what to return from
// it. Times are seconds from the start of the source; the end is exclusive.
type ReadRequest struct {
	StartSeconds float64    `json:"start_seconds"`
	EndSeconds   float64    `json:"end_seconds"`
	Modalities   []string   `json:"modalities"`
	Frames       *FrameSpec `json:"frames,omitempty"`
}

// FrameSpec is the frame sampling of a read: frames per second, an optional
// crop in source pixels from the top left, and the output size.
type FrameSpec struct {
	FPS  float64    `json:"fps"`
	Size *FrameSize `json:"size,omitempty"`
	Crop *FrameCrop `json:"crop,omitempty"`
}

type FrameSize struct {
	Width  int `json:"width"`
	Height int `json:"height"`
}

type FrameCrop struct {
	X      int `json:"x"`
	Y      int `json:"y"`
	Width  int `json:"width"`
	Height int `json:"height"`
}

// ReadResult is the output of one completed video_read_call.
type ReadResult struct {
	Frames []Frame    `json:"frames,omitempty"`
	Audio  *AudioClip `json:"audio,omitempty"`

	bytes  int64
	audioS float64
}

// Frame is one sampled frame as an inline JPEG.
type Frame struct {
	TimestampSeconds float64 `json:"timestamp_seconds"`
	ImageURL         string  `json:"image_url"`
}

// AudioClip is the soundtrack of a read as an inline WAV.
type AudioClip struct {
	StartSeconds float64 `json:"start_seconds"`
	AudioURL     string  `json:"audio_url"`
}

// InlineBytes is the size of the result's data URLs.
func (r ReadResult) InlineBytes() int64 { return r.bytes }

// AudioSeconds is the length of the result's audio clip.
func (r ReadResult) AudioSeconds() float64 { return r.audioS }

// Read limits. The API takes at most 512 MiB of inline images and audio in
// one request, replayed reads included, and 64 MiB of decoded audio; the
// provider budgets each read against what is left, in tokens and bytes,
// from its ReadPlan, before anything is decoded.
const (
	MaxFramesPerRead = 900
	maxFrameSide     = 4096
	defaultFrameSide = 768
	minAudioSeconds  = 0.0125
	audioSampleRate  = 16000
	readTimeout      = 3 * time.Minute
	// jpegBytesPerPixel bounds a frame's JPEG size at -q:v 3: real frames
	// measured at most 0.22 bytes a pixel, pure noise 0.65.
	jpegBytesPerPixel = 0.5
)

// ReadError is a read the model asked for that cannot be served. Its message
// goes back to the model as the read's output, so it never names local paths
// or decoder internals.
type ReadError struct{ msg string }

func (e *ReadError) Error() string { return e.msg }

func readErrorf(format string, args ...any) error {
	return &ReadError{msg: fmt.Sprintf(format, args...)}
}

// ReadPlan is one read checked against the video and sized, before anything
// is decoded: what it returns, and what that will cost.
type ReadPlan struct {
	Start, End    float64
	FPS           float64
	Frames        int
	Width, Height int
	Crop          *FrameCrop
	Audio         bool
	// EstimatedTokens is the read's cost at the uncompressed frame rate
	// (see FrameTokens) plus its audio.
	EstimatedTokens int
	// EstimatedBytes bounds the size of the read's data URLs.
	EstimatedBytes int64
}

// AudioSeconds is the length of the plan's audio clip, 0 without audio.
func (p ReadPlan) AudioSeconds() float64 {
	if !p.Audio {
		return 0
	}
	return p.End - p.Start
}

// PlanRead checks a video_read_call against the video (meta is its Probe
// result) and sizes it. The API requires the soundtrack whenever the model
// asks for audio and the video has sound, so a plan never drops it.
func PlanRead(meta Metadata, req ReadRequest) (ReadPlan, error) {
	start, end := req.StartSeconds, req.EndSeconds
	if start < 0 {
		start = 0
	}
	if meta.DurationSeconds > 0 && end > meta.DurationSeconds {
		end = meta.DurationSeconds
	}
	if end <= start {
		return ReadPlan{}, readErrorf(
			"the range %.3f-%.3f s is empty; the video is %.3f s long", req.StartSeconds, req.EndSeconds,
			meta.DurationSeconds)
	}
	wantFrames, wantAudio := false, false
	for _, m := range req.Modalities {
		switch m {
		case "frames":
			wantFrames = true
		case "audio":
			wantAudio = true
		}
	}
	if wantAudio && !meta.HasAudio {
		wantAudio = false
		if !wantFrames {
			return ReadPlan{}, readErrorf("the video has no audio track")
		}
	}
	if !wantFrames && !wantAudio {
		return ReadPlan{}, readErrorf("the read asks for neither frames nor audio")
	}

	plan := ReadPlan{Start: start, End: end, Audio: wantAudio && end-start >= minAudioSeconds}
	if wantFrames {
		if !meta.HasVideo {
			return ReadPlan{}, readErrorf("the file has no video frames")
		}
		spec := req.Frames
		if spec == nil || spec.FPS <= 0 {
			return ReadPlan{}, readErrorf("frames need a positive fps")
		}
		plan.FPS = spec.FPS
		plan.Frames = int(math.Ceil((end-start)*spec.FPS - 1e-9))
		if plan.Frames < 1 {
			plan.Frames = 1
		}
		if plan.Frames > MaxFramesPerRead {
			return ReadPlan{}, readErrorf(
				"%d frames is too many for one read (at most %d): ask for a shorter range or a lower fps",
				plan.Frames, MaxFramesPerRead)
		}
		srcW, srcH := meta.Width, meta.Height
		if c := spec.Crop; c != nil {
			x, y := clampInt(c.X, 0, max(srcW-1, 0)), clampInt(c.Y, 0, max(srcH-1, 0))
			w, h := clampInt(c.Width, 1, max(srcW-x, 1)), clampInt(c.Height, 1, max(srcH-y, 1))
			plan.Crop = &FrameCrop{X: x, Y: y, Width: w, Height: h}
			srcW, srcH = w, h
		}
		plan.Width, plan.Height = frameSize(spec.Size, srcW, srcH)
		plan.EstimatedTokens += plan.Frames * FrameTokens(plan.Width, plan.Height)
		frameBytes := int64(float64(plan.Width*plan.Height)*jpegBytesPerPixel) + 1024
		plan.EstimatedBytes += int64(plan.Frames) * base64Len(frameBytes)
	}
	if plan.Audio {
		plan.EstimatedTokens += AudioTokens(plan.AudioSeconds())
		plan.EstimatedBytes += base64Len(int64(plan.AudioSeconds()*AudioBytesPerSecond) + 1024)
	}
	return plan, nil
}

func base64Len(n int64) int64 { return (n + 2) / 3 * 4 }

// Read serves one video_read_call from a local video: PlanRead, then
// ExecuteRead.
func Read(ctx context.Context, path string, meta Metadata, req ReadRequest) (ReadResult, error) {
	plan, err := PlanRead(meta, req)
	if err != nil {
		return ReadResult{}, err
	}
	return ExecuteRead(ctx, path, plan)
}

// ExecuteRead decodes a planned read with ffmpeg: frames sampled at the
// plan's rate (cropped, then resized) as JPEG data URLs in increasing
// timestamp order, and the soundtrack of the range as one WAV data URL.
// ffmpeg runs on one thread at a lowered priority, so reading a video never
// takes the machine from the agent's other work.
func ExecuteRead(ctx context.Context, path string, plan ReadPlan) (ReadResult, error) {
	ffmpeg, err := exec.LookPath("ffmpeg")
	if err != nil {
		return ReadResult{}, readErrorf("this machine cannot decode video (ffmpeg is not installed)")
	}
	ctx, cancel := context.WithTimeout(ctx, readTimeout)
	defer cancel()
	dir, err := os.MkdirTemp("", "picoclaw-video-read-*")
	if err != nil {
		return ReadResult{}, err
	}
	defer os.RemoveAll(dir)

	var result ReadResult
	if plan.Frames > 0 {
		frames, n, err := readFrames(ctx, ffmpeg, dir, path, plan)
		if err != nil {
			return ReadResult{}, err
		}
		result.Frames = frames
		result.bytes += n
	}
	if plan.Audio {
		clip, n, err := readAudio(ctx, ffmpeg, dir, path, plan.Start, plan.End)
		if err != nil {
			return ReadResult{}, err
		}
		result.Audio = clip
		result.bytes += n
		result.audioS = plan.AudioSeconds()
	}
	return result, nil
}

func readFrames(ctx context.Context, ffmpeg, dir, path string, plan ReadPlan) ([]Frame, int64, error) {
	filters := []string{"fps=" + strconv.FormatFloat(plan.FPS, 'f', -1, 64)}
	if c := plan.Crop; c != nil {
		filters = append(filters, fmt.Sprintf("crop=%d:%d:%d:%d", c.Width, c.Height, c.X, c.Y))
	}
	filters = append(filters, fmt.Sprintf("scale=%d:%d", plan.Width, plan.Height))

	pattern := filepath.Join(dir, "frame-%06d.jpg")
	if err := runFFmpeg(ctx, ffmpeg,
		"-ss", seconds(plan.Start), "-t", seconds(plan.End-plan.Start), "-i", path,
		"-an", "-vf", strings.Join(filters, ","), "-frames:v", strconv.Itoa(plan.Frames),
		"-q:v", "3", "-threads", "1", pattern,
	); err != nil {
		return nil, 0, err
	}
	files, err := filepath.Glob(filepath.Join(dir, "frame-*.jpg"))
	if err != nil {
		return nil, 0, err
	}
	sort.Strings(files)
	frames := make([]Frame, 0, len(files))
	var total int64
	for i, f := range files {
		data, err := os.ReadFile(f)
		if err != nil {
			return nil, 0, err
		}
		url := "data:image/jpeg;base64," + base64.StdEncoding.EncodeToString(data)
		total += int64(len(url))
		ts := math.Round((plan.Start+float64(i)/plan.FPS)*1000) / 1000
		frames = append(frames, Frame{TimestampSeconds: ts, ImageURL: url})
	}
	if len(frames) == 0 {
		return nil, 0, readErrorf("no frames could be decoded in %.3f-%.3f s", plan.Start, plan.End)
	}
	return frames, total, nil
}

func readAudio(ctx context.Context, ffmpeg, dir, path string, start, end float64) (*AudioClip, int64, error) {
	out := filepath.Join(dir, "audio.wav")
	if err := runFFmpeg(ctx, ffmpeg,
		"-ss", seconds(start), "-t", seconds(end-start), "-i", path,
		"-vn", "-ac", "1", "-ar", strconv.Itoa(audioSampleRate), "-c:a", "pcm_s16le", "-threads", "1", out,
	); err != nil {
		return nil, 0, err
	}
	data, err := os.ReadFile(out)
	if err != nil {
		return nil, 0, err
	}
	url := "data:audio/wav;base64," + base64.StdEncoding.EncodeToString(data)
	return &AudioClip{StartSeconds: math.Round(start*1000) / 1000, AudioURL: url}, int64(len(url)), nil
}

// AudioBytesPerSecond is the decoded size of the soundtrack Read returns
// (16 kHz mono, 16-bit), for budgeting the API's decoded-audio limit.
const AudioBytesPerSecond = audioSampleRate * 2

// ffmpegCommand runs ffmpeg on one decoding and one filtering thread, under
// nice when the machine has it.
func ffmpegCommand(ctx context.Context, ffmpeg string, args ...string) *exec.Cmd {
	args = append([]string{"-nostdin", "-v", "error", "-y", "-threads", "1", "-filter_threads", "1"}, args...)
	if nice, err := exec.LookPath("nice"); err == nil {
		return exec.CommandContext(ctx, nice, append([]string{"-n", "10", ffmpeg}, args...)...)
	}
	return exec.CommandContext(ctx, ffmpeg, args...)
}

func runFFmpeg(ctx context.Context, ffmpeg string, args ...string) error {
	var stderr bytes.Buffer
	cmd := ffmpegCommand(ctx, ffmpeg, args...)
	cmd.Stderr = &stderr
	if err := cmd.Run(); err != nil {
		if ctx.Err() != nil {
			return readErrorf("decoding the read took too long: ask for a shorter range or fewer frames")
		}
		return readErrorf("the video could not be decoded in this range")
	}
	return nil
}

// frameSize returns the output size: the requested one, bounded to
// maxFrameSide, or the source scaled to fit defaultFrameSide when the read
// names none.
func frameSize(size *FrameSize, srcW, srcH int) (int, int) {
	if size != nil && size.Width > 0 && size.Height > 0 {
		return clampInt(size.Width, 1, maxFrameSide), clampInt(size.Height, 1, maxFrameSide)
	}
	if srcW <= 0 || srcH <= 0 {
		return defaultFrameSide, defaultFrameSide * 9 / 16
	}
	scale := math.Min(1, float64(defaultFrameSide)/float64(max(srcW, srcH)))
	return max(1, int(float64(srcW)*scale)), max(1, int(float64(srcH)*scale))
}

func clampInt(v, lo, hi int) int {
	if v < lo {
		return lo
	}
	if v > hi {
		return hi
	}
	return v
}

func seconds(s float64) string {
	return strconv.FormatFloat(s, 'f', 3, 64)
}

func firstLine(s string, err error) string {
	s = strings.TrimSpace(s)
	if s == "" {
		return err.Error()
	}
	line, _, _ := strings.Cut(s, "\n")
	return line
}
