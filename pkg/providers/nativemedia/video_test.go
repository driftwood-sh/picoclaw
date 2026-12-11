package nativemedia

import (
	"context"
	"encoding/base64"
	"errors"
	"image/jpeg"
	"math"
	"strings"
	"testing"

	"github.com/sipeed/picoclaw/pkg/providers/nativemedia/mediatest"
)

func TestProbeVideoAndAudio(t *testing.T) {
	dir := t.TempDir()
	video := mediatest.Video(t, dir, "clip.mp4", 3, true)
	m, err := Probe(context.Background(), video)
	if err != nil {
		t.Fatal(err)
	}
	if !m.HasVideo || !m.HasAudio || m.Width != 320 || m.Height != 240 || m.SourceFPS != 10 ||
		math.Abs(m.DurationSeconds-3) > 0.2 {
		t.Fatalf("Probe(video) = %+v", m)
	}

	audio := mediatest.Audio(t, dir, "tone.mp3", 2)
	m, err = Probe(context.Background(), audio)
	if err != nil {
		t.Fatal(err)
	}
	if m.HasVideo || !m.HasAudio || math.Abs(m.DurationSeconds-2) > 0.2 {
		t.Fatalf("Probe(audio) = %+v", m)
	}

	if _, err := Probe(context.Background(), dir+"/missing.mp4"); err == nil {
		t.Fatal("Probe(missing file) returned no error")
	}
}

func TestReadSweepReturnsFramesInOrderAndAudio(t *testing.T) {
	dir := t.TempDir()
	video := mediatest.Video(t, dir, "clip.mp4", 3, true)
	meta, err := Probe(context.Background(), video)
	if err != nil {
		t.Fatal(err)
	}

	res, err := Read(context.Background(), video, meta, ReadRequest{
		StartSeconds: 0,
		EndSeconds:   2,
		Modalities:   []string{"frames", "audio"},
		Frames:       &FrameSpec{FPS: 2, Size: &FrameSize{Width: 160, Height: 120}},
	})
	if err != nil {
		t.Fatal(err)
	}
	wantTimes := []float64{0, 0.5, 1, 1.5}
	if len(res.Frames) != len(wantTimes) {
		t.Fatalf("got %d frames, want %d", len(res.Frames), len(wantTimes))
	}
	for i, f := range res.Frames {
		if f.TimestampSeconds != wantTimes[i] {
			t.Fatalf("frame %d at %v s, want %v s", i, f.TimestampSeconds, wantTimes[i])
		}
		w, h := jpegSize(t, f.ImageURL)
		if w != 160 || h != 120 {
			t.Fatalf("frame %d is %dx%d, want 160x120", i, w, h)
		}
	}
	if res.Audio == nil || res.Audio.StartSeconds != 0 ||
		!strings.HasPrefix(res.Audio.AudioURL, "data:audio/wav;base64,") {
		t.Fatalf("audio = %+v", res.Audio)
	}
	wav, err := base64.StdEncoding.DecodeString(strings.TrimPrefix(res.Audio.AudioURL, "data:audio/wav;base64,"))
	if err != nil || string(wav[:4]) != "RIFF" {
		t.Fatalf("audio is not a WAV file: %v", err)
	}
	// 2 s of 16 kHz mono 16-bit audio, plus a header.
	if len(wav) < 2*AudioBytesPerSecond {
		t.Fatalf("audio is %d bytes, want at least %d", len(wav), 2*AudioBytesPerSecond)
	}
	if res.AudioSeconds() != 2 || res.InlineBytes() <= 0 {
		t.Fatalf("AudioSeconds() = %v, InlineBytes() = %d", res.AudioSeconds(), res.InlineBytes())
	}
}

func TestReadCropAndClamp(t *testing.T) {
	dir := t.TempDir()
	video := mediatest.Video(t, dir, "clip.mp4", 2, false)
	meta, err := Probe(context.Background(), video)
	if err != nil {
		t.Fatal(err)
	}
	// Past the end is clamped to the video; audio on a silent video is
	// left out when frames are read.
	res, err := Read(context.Background(), video, meta, ReadRequest{
		StartSeconds: 1.5,
		EndSeconds:   9,
		Modalities:   []string{"frames", "audio"},
		Frames: &FrameSpec{
			FPS:  4,
			Crop: &FrameCrop{X: 100, Y: 50, Width: 101, Height: 77},
			Size: &FrameSize{Width: 101, Height: 77},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	if res.Audio != nil {
		t.Fatal("silent video returned audio")
	}
	if len(res.Frames) != 2 {
		t.Fatalf("got %d frames for 1.5-2.0 s at 4 fps, want 2", len(res.Frames))
	}
	if w, h := jpegSize(t, res.Frames[0].ImageURL); w != 101 || h != 77 {
		t.Fatalf("cropped frame is %dx%d, want 101x77", w, h)
	}
}

func TestReadRefusesWithAMessageForTheModel(t *testing.T) {
	dir := t.TempDir()
	video := mediatest.Video(t, dir, "clip.mp4", 2, false)
	meta, err := Probe(context.Background(), video)
	if err != nil {
		t.Fatal(err)
	}
	tests := []struct {
		name string
		req  ReadRequest
		want string
	}{
		{
			name: "empty range",
			req: ReadRequest{
				StartSeconds: 5,
				EndSeconds:   6,
				Modalities:   []string{"frames"},
				Frames:       &FrameSpec{FPS: 1},
			},
			want: "empty",
		},
		{
			name: "too many frames",
			req: ReadRequest{
				StartSeconds: 0,
				EndSeconds:   2,
				Modalities:   []string{"frames"},
				Frames:       &FrameSpec{FPS: 1000},
			},
			want: "too many",
		},
		{
			name: "audio of a silent video",
			req:  ReadRequest{StartSeconds: 0, EndSeconds: 1, Modalities: []string{"audio"}},
			want: "no audio",
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, err := Read(context.Background(), video, meta, tt.req)
			var readErr *ReadError
			if !errors.As(err, &readErr) {
				t.Fatalf("Read() error = %v, want a ReadError", err)
			}
			if !strings.Contains(readErr.Error(), tt.want) || strings.Contains(readErr.Error(), dir) {
				t.Fatalf("message %q must say %q and never name the path", readErr.Error(), tt.want)
			}
		})
	}
}

func jpegSize(t *testing.T, dataURL string) (int, int) {
	t.Helper()
	raw, err := base64.StdEncoding.DecodeString(strings.TrimPrefix(dataURL, "data:image/jpeg;base64,"))
	if err != nil {
		t.Fatalf("frame is not base64: %v", err)
	}
	cfg, err := jpeg.DecodeConfig(strings.NewReader(string(raw)))
	if err != nil {
		t.Fatalf("frame is not a JPEG: %v", err)
	}
	return cfg.Width, cfg.Height
}
