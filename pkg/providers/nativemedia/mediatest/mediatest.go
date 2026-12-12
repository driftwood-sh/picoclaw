// Package mediatest makes small real video and audio files for tests of
// native media. It needs ffmpeg and ffprobe; tests that use it skip when
// they are not installed.
package mediatest

import (
	"os/exec"
	"path/filepath"
	"strconv"
	"testing"
)

// RequireFFmpeg skips the test when ffmpeg or ffprobe is missing.
func RequireFFmpeg(t testing.TB) {
	t.Helper()
	for _, bin := range []string{"ffmpeg", "ffprobe"} {
		if _, err := exec.LookPath(bin); err != nil {
			t.Skipf("%s not installed", bin)
		}
	}
}

// Video writes an H.264 MP4 of the given length at 320x240, 10 fps, with a
// sine-tone soundtrack when withAudio, and returns its path.
func Video(t testing.TB, dir, name string, seconds float64, withAudio bool) string {
	t.Helper()
	RequireFFmpeg(t)
	out := filepath.Join(dir, name)
	length := strconv.FormatFloat(seconds, 'f', 3, 64)
	args := []string{
		"-nostdin", "-v", "error", "-y",
		"-f", "lavfi", "-i", "testsrc=size=320x240:rate=10:duration=" + length,
	}
	if withAudio {
		args = append(args, "-f", "lavfi", "-i", "sine=frequency=440:duration="+length,
			"-c:a", "aac", "-shortest")
	}
	args = append(args, "-c:v", "libx264", "-pix_fmt", "yuv420p", out)
	run(t, args)
	return out
}

// Audio writes an audio file of the given length (the format follows the
// name's extension: .mp3, .wav, .m4a, .ogg, .webm) and returns its path.
func Audio(t testing.TB, dir, name string, seconds float64) string {
	t.Helper()
	RequireFFmpeg(t)
	out := filepath.Join(dir, name)
	args := []string{
		"-nostdin", "-v", "error", "-y",
		"-f", "lavfi", "-i", "sine=frequency=440:duration=" + strconv.FormatFloat(seconds, 'f', 3, 64),
	}
	switch filepath.Ext(name) {
	case ".ogg":
		args = append(args, "-c:a", "libvorbis")
	case ".webm":
		args = append(args, "-c:a", "libopus")
	}
	run(t, append(args, out))
	return out
}

func run(t testing.TB, args []string) {
	t.Helper()
	if out, err := exec.Command("ffmpeg", args...).CombinedOutput(); err != nil {
		t.Fatalf("ffmpeg %v: %v\n%s", args, err, out)
	}
}
