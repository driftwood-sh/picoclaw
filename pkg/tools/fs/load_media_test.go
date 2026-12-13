package fstools

import (
	"context"
	"image"
	"image/png"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"github.com/sipeed/picoclaw/pkg/media"
	"github.com/sipeed/picoclaw/pkg/providers/nativemedia"
	"github.com/sipeed/picoclaw/pkg/providers/nativemedia/mediatest"
)

var bothKinds = nativemedia.Kinds{Video: true, Audio: true}

func loadMediaCtx() context.Context {
	return WithToolContext(context.Background(), "test", "chat1")
}

func TestLoadMedia_VideoIsRegisteredForTheModel(t *testing.T) {
	dir := t.TempDir()
	video := mediatest.Video(t, dir, "demo.mp4", 2, true)
	store := media.NewFileMediaStore()
	tool := NewLoadMediaTool(dir, true, bothKinds, 0, 0, store)

	result := tool.Execute(loadMediaCtx(), map[string]any{"path": "demo.mp4"})
	if result.IsError {
		t.Fatalf("Execute() error: %s", result.ForLLM)
	}
	if len(result.Media) != 1 {
		t.Fatalf("Media = %v, want one ref", result.Media)
	}
	for _, want := range []string{"Video loaded: demo.mp4", "320x240", "with sound", "video_read", "[video: demo.mp4]"} {
		if !strings.Contains(result.ForLLM, want) {
			t.Fatalf("ForLLM = %q, want it to mention %q", result.ForLLM, want)
		}
	}
	path, meta, err := store.ResolveWithMeta(result.Media[0])
	if err != nil {
		t.Fatal(err)
	}
	if path != video || meta.ContentType != "video/mp4" || meta.Source != "tool:load_media" ||
		meta.CleanupPolicy != media.CleanupPolicyForgetOnly {
		t.Fatalf("stored %q with %+v", path, meta)
	}
}

func TestLoadMedia_AudioFormats(t *testing.T) {
	dir := t.TempDir()
	tool := NewLoadMediaTool(dir, true, bothKinds, 0, 0, media.NewFileMediaStore())
	for name, wantMIME := range map[string]string{
		"a.mp3":  "audio/mpeg",
		"a.wav":  "audio/wav",
		"a.m4a":  "audio/mp4",
		"a.ogg":  "audio/ogg",
		"a.webm": "audio/webm", // detected as video/webm; no video stream makes it audio
	} {
		t.Run(name, func(t *testing.T) {
			mediatest.Audio(t, dir, name, 1)
			result := tool.Execute(loadMediaCtx(), map[string]any{"path": name})
			if result.IsError {
				t.Fatalf("Execute(%s) error: %s", name, result.ForLLM)
			}
			if !strings.Contains(result.ForLLM, "Audio loaded: "+name) {
				t.Fatalf("ForLLM = %q", result.ForLLM)
			}
			_, meta, _ := tool.mediaStore.ResolveWithMeta(result.Media[0])
			if meta.ContentType != wantMIME {
				t.Fatalf("ContentType = %q, want %q", meta.ContentType, wantMIME)
			}
		})
	}
}

func TestLoadMedia_ClearErrors(t *testing.T) {
	dir := t.TempDir()
	mediatest.Video(t, dir, "clip.mp4", 1, false)
	mediatest.Audio(t, dir, "tone.mp3", 1)
	if out, err := runFFmpegForTest(dir, "-f", "lavfi", "-i", "testsrc=duration=1", "clip.mov"); err != nil {
		t.Fatalf("make mov: %v\n%s", err, out)
	}
	img, err := os.Create(filepath.Join(dir, "pic.png"))
	if err != nil {
		t.Fatal(err)
	}
	_ = png.Encode(img, image.NewRGBA(image.Rect(0, 0, 4, 4)))
	_ = img.Close()
	if err := os.WriteFile(filepath.Join(dir, "notes.txt"), []byte("hello"), 0o644); err != nil {
		t.Fatal(err)
	}

	tests := []struct {
		name  string
		tool  *LoadMediaTool
		path  string
		wants []string
	}{
		{
			"no path",
			NewLoadMediaTool(dir, true, bothKinds, 0, 0, media.NewFileMediaStore()),
			"",
			[]string{"path is required"},
		},
		{
			"image", NewLoadMediaTool(dir, true, bothKinds, 0, 0, media.NewFileMediaStore()), "pic.png",
			[]string{"is an image", "load_image"},
		},
		{
			"mov", NewLoadMediaTool(dir, true, bothKinds, 0, 0, media.NewFileMediaStore()), "clip.mov",
			[]string{"only MP4 video", "ffmpeg -i clip.mov"},
		},
		{
			"text", NewLoadMediaTool(dir, true, bothKinds, 0, 0, media.NewFileMediaStore()), "notes.txt",
			[]string{"not a video or audio file"},
		},
		{
			"video too large", NewLoadMediaTool(dir, true, bothKinds, 100, 0, media.NewFileMediaStore()), "clip.mp4",
			[]string{"limit for video is 100 bytes", "ffmpeg"},
		},
		{
			"audio too large", NewLoadMediaTool(dir, true, bothKinds, 0, 50, media.NewFileMediaStore()), "tone.mp3",
			[]string{"limit for audio is 50 bytes"},
		},
		{
			"kind not taken",
			NewLoadMediaTool(dir, true, nativemedia.Kinds{Audio: true}, 0, 0, media.NewFileMediaStore()),
			"clip.mp4",
			[]string{"cannot take video input"},
		},
		{
			"outside workspace",
			NewLoadMediaTool(dir, true, bothKinds, 0, 0, media.NewFileMediaStore()),
			"/etc/hostname",
			[]string{"invalid path"},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			result := tt.tool.Execute(loadMediaCtx(), map[string]any{"path": tt.path})
			if !result.IsError {
				t.Fatalf("Execute(%q) succeeded, want an error", tt.path)
			}
			for _, want := range tt.wants {
				if !strings.Contains(result.ForLLM, want) {
					t.Fatalf("error %q lacks %q", result.ForLLM, want)
				}
			}
		})
	}
}

func TestLoadMedia_AudioOverTwentyMinutesIsRefused(t *testing.T) {
	dir := t.TempDir()
	mediatest.Audio(t, dir, "talk.mp3", 1)
	tool := NewLoadMediaTool(dir, true, bothKinds, 0, 0, media.NewFileMediaStore())
	tool.probe = func(context.Context, string) (nativemedia.Metadata, error) {
		return nativemedia.Metadata{HasAudio: true, DurationSeconds: 34*60 + 12}, nil
	}
	result := tool.Execute(loadMediaCtx(), map[string]any{"path": "talk.mp3"})
	if !result.IsError || !strings.Contains(result.ForLLM, "34m12s long") ||
		!strings.Contains(result.ForLLM, "at most 20 minutes") {
		t.Fatalf("result = %+v", result)
	}
}

func TestLoadMedia_NoFFmpegIsAClearError(t *testing.T) {
	dir := t.TempDir()
	mediatest.Audio(t, dir, "tone.mp3", 1)
	tool := NewLoadMediaTool(dir, true, bothKinds, 0, 0, media.NewFileMediaStore())
	tool.probe = func(context.Context, string) (nativemedia.Metadata, error) {
		return nativemedia.Metadata{}, nativemedia.ErrNoFFmpeg
	}
	result := tool.Execute(loadMediaCtx(), map[string]any{"path": "tone.mp3"})
	if !result.IsError || !strings.Contains(result.ForLLM, "ffmpeg and ffprobe must be installed") {
		t.Fatalf("result = %+v", result)
	}
}

func TestLoadMedia_DescriptionNamesWhatTheModelTakes(t *testing.T) {
	both := NewLoadMediaTool("/ws", true, bothKinds, 0, 0, nil).Description()
	for _, want := range []string{
		"watch a local video", "listen to a local audio file", "MP4, up to 1.0 GiB",
		"100.0 MiB and 20 minutes", "load_image",
	} {
		if !strings.Contains(both, want) {
			t.Fatalf("Description() = %q, lacks %q", both, want)
		}
	}
	audioOnly := NewLoadMediaTool("/ws", true, nativemedia.Kinds{Audio: true}, 0, 0, nil).Description()
	if strings.Contains(audioOnly, "video") {
		t.Fatalf("audio-only Description() mentions video: %q", audioOnly)
	}
	if NewLoadMediaTool("/ws", true, bothKinds, 0, 1<<40, nil).maxAudioBytes != nativemedia.MaxAudioBytes {
		t.Fatal("max_audio_bytes above the API limit was not capped")
	}
}

func runFFmpegForTest(dir string, args ...string) ([]byte, error) {
	cmd := exec.Command("ffmpeg", append([]string{"-nostdin", "-v", "error", "-y"}, args...)...)
	cmd.Dir = dir
	return cmd.CombinedOutput()
}

func TestLookMixedMediaAndBoundaries(t *testing.T) {
	dir := t.TempDir()
	store := media.NewFileMediaStore()
	img := filepath.Join(dir, "photo.png")
	f, err := os.Create(img)
	if err != nil {
		t.Fatal(err)
	}
	if err = png.Encode(f, image.NewRGBA(image.Rect(0, 0, 10, 10))); err != nil {
		t.Fatal(err)
	}
	f.Close()
	voice := mediatest.Audio(t, dir, "talk.wav", 1)
	outside := mediatest.Video(t, t.TempDir(), "outside.mp4", 1, true)
	tool := NewLookTool(NewLoadImageTool(dir, true, 0, store), NewLoadMediaTool(dir, true, bothKinds, 0, 0, store),
		[]string{"sh", "-c", `cat "$0"`, img}, "")
	ctx := loadMediaCtx()
	result := tool.Execute(ctx, map[string]any{"sources": []any{"photo.png", voice, "art:still"}})
	if result.IsError || len(result.Media) != 3 {
		t.Fatal(result.ForLLM)
	}
	fetched, meta, err := store.ResolveWithMeta(result.Media[2])
	if err != nil || meta.CleanupPolicy != media.CleanupPolicyDeleteOnCleanup {
		t.Fatalf("unmanaged file: %v, %v", meta, err)
	}
	if err = store.ReleaseAll("tool:load_image:test:chat1"); err != nil {
		t.Fatal(err)
	}
	if _, err = os.Stat(fetched); !os.IsNotExist(err) {
		t.Fatal("temporary file survived cleanup")
	}
	if _, err = os.Stat(img); err != nil {
		t.Fatal("original deleted")
	}
	for _, sources := range [][]any{nil, {"1", "2", "3", "4", "5"}, {outside}, {"https://invalid.test/"}, {"art:../../x"}, {1}} {
		if !tool.Execute(ctx, map[string]any{"sources": sources}).IsError {
			t.Fatalf("accepted %v", sources)
		}
	}
	for _, source := range []string{img, outside, "art:still"} {
		if !tool.AttachVideos(ctx, []string{source}).IsError {
			t.Fatalf("unsafe attachment %s", source)
		}
	}
}
