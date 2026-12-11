package nativemedia

import (
	"context"
	"errors"
	"slices"
	"strings"
	"testing"
	"time"
)

func TestParseKinds(t *testing.T) {
	tests := []struct {
		in      []string
		want    Kinds
		wantErr bool
	}{
		{in: nil, want: Kinds{}},
		{in: []string{"video"}, want: Kinds{Video: true}},
		{in: []string{" Audio ", "VIDEO"}, want: Kinds{Video: true, Audio: true}},
		{in: []string{"image"}, wantErr: true},
	}
	for _, tt := range tests {
		got, err := ParseKinds(tt.in)
		if (err != nil) != tt.wantErr {
			t.Fatalf("ParseKinds(%q) error = %v, wantErr %v", tt.in, err, tt.wantErr)
		}
		if got != tt.want {
			t.Fatalf("ParseKinds(%q) = %+v, want %+v", tt.in, got, tt.want)
		}
	}
}

func TestKindsListAndOptions(t *testing.T) {
	both := Kinds{Video: true, Audio: true}
	if got := both.List(); !slices.Equal(got, []string{"video", "audio"}) {
		t.Fatalf("List() = %q", got)
	}
	if (Kinds{}).Any() || (Kinds{}).List() != nil {
		t.Fatal("empty Kinds must report nothing")
	}
	for _, opts := range []map[string]any{
		{OptionKey: []string{"video", "audio"}},
		{OptionKey: []any{"video", "audio"}},
	} {
		if got := KindsFromOptions(opts); got != both {
			t.Fatalf("KindsFromOptions(%v) = %+v", opts, got)
		}
	}
	if got := KindsFromOptions(map[string]any{}); got.Any() {
		t.Fatalf("missing option = %+v, want none", got)
	}
	if got := KindsFromOptions(map[string]any{OptionKey: []string{"bogus"}}); got.Any() {
		t.Fatalf("bad option = %+v, want none", got)
	}
}

func TestNormalizeMIMEAndKind(t *testing.T) {
	tests := []struct {
		in       string
		want     string
		wantKind Kind
		ok       bool
	}{
		{in: "video/mp4", want: "video/mp4", wantKind: Video, ok: true},
		{in: "Audio/X-WAV; codecs=1", want: "audio/wav", wantKind: Audio, ok: true},
		{in: "audio/m4a", want: "audio/mp4", wantKind: Audio, ok: true},
		{in: "audio/mp3", want: "audio/mpeg", wantKind: Audio, ok: true},
		{in: "audio/ogg", want: "audio/ogg", wantKind: Audio, ok: true},
		{in: "video/quicktime", ok: false},
		{in: "video/webm", ok: false},
		{in: "audio/flac", ok: false},
		{in: "image/png", ok: false},
	}
	for _, tt := range tests {
		got, ok := NormalizeMIME(tt.in)
		if ok != tt.ok || got != tt.want {
			t.Fatalf("NormalizeMIME(%q) = %q, %v; want %q, %v", tt.in, got, ok, tt.want, tt.ok)
		}
		kind, ok := KindForMIME(tt.in)
		if ok != tt.ok || kind != tt.wantKind {
			t.Fatalf("KindForMIME(%q) = %q, %v; want %q, %v", tt.in, kind, ok, tt.wantKind, tt.ok)
		}
	}
}

func TestLocalRefRoundTrip(t *testing.T) {
	ref := LocalRef("audio/x-wav", "/work/a;b/clip.wav")
	if !IsLocalRef(ref) {
		t.Fatalf("IsLocalRef(%q) = false", ref)
	}
	mime, kind, path, ok := ParseLocalRef(ref)
	if !ok || mime != "audio/wav" || kind != Audio || path != "/work/a;b/clip.wav" {
		t.Fatalf("ParseLocalRef(%q) = %q %q %q %v", ref, mime, kind, path, ok)
	}
	for _, bad := range []string{"media://abc", "data:audio/wav;base64,AA", "local-media:audio/flac;/x.flac", "local-media:video/mp4;"} {
		if _, _, _, ok := ParseLocalRef(bad); ok {
			t.Fatalf("ParseLocalRef(%q) ok, want rejected", bad)
		}
	}
}

func TestUploadsReuseWithinTurnAndDeleteOnClose(t *testing.T) {
	u := NewUploads()
	now := time.Unix(1_000_000, 0)
	u.now = func() time.Time { return now }

	uploads := 0
	var deleted []string
	upload := func(context.Context) (string, error) {
		uploads++
		return "file-" + string(rune('0'+uploads)), nil
	}
	remove := func(_ context.Context, id string) error {
		deleted = append(deleted, id)
		return nil
	}
	ctx := WithUploads(context.Background(), u)
	if UploadsFromContext(ctx) != u {
		t.Fatal("UploadsFromContext did not return the turn's uploads")
	}

	first, err := u.FileID(ctx, "k", upload, remove)
	if err != nil || first != "file-1" {
		t.Fatalf("first FileID = %q, %v", first, err)
	}
	now = now.Add(UploadReuseAge - time.Minute)
	if again, _ := u.FileID(ctx, "k", upload, remove); again != "file-1" || uploads != 1 {
		t.Fatalf("reuse FileID = %q after %d uploads, want file-1 after 1", again, uploads)
	}
	// Past the reuse age the file is uploaded again, so a long turn never
	// references an upload that is about to expire.
	now = now.Add(2 * time.Minute)
	if fresh, _ := u.FileID(ctx, "k", upload, remove); fresh != "file-2" {
		t.Fatalf("FileID after reuse age = %q, want file-2", fresh)
	}
	if u.Len() != 2 {
		t.Fatalf("Len() = %d, want 2 (current and retired upload)", u.Len())
	}

	n, err := u.Close(context.Background())
	if err != nil || n != 2 {
		t.Fatalf("Close() = %d, %v; want 2, nil", n, err)
	}
	slices.Sort(deleted)
	if !slices.Equal(deleted, []string{"file-1", "file-2"}) {
		t.Fatalf("deleted = %q", deleted)
	}
	if u.Len() != 0 {
		t.Fatalf("Len() after Close = %d", u.Len())
	}
}

func TestUploadsFailedUploadIsNotCachedAndCloseReportsErrors(t *testing.T) {
	u := NewUploads()
	ctx := context.Background()
	failing := func(context.Context) (string, error) { return "", errors.New("network down") }
	if _, err := u.FileID(ctx, "k", failing, nil); err == nil {
		t.Fatal("FileID with a failing upload returned no error")
	}
	if u.Len() != 0 {
		t.Fatalf("a failed upload was recorded: Len() = %d", u.Len())
	}

	ok := func(context.Context) (string, error) { return "file-x", nil }
	removeFails := func(context.Context, string) error { return errors.New("HTTP 500") }
	if _, err := u.FileID(ctx, "k", ok, removeFails); err != nil {
		t.Fatal(err)
	}
	n, err := u.Close(ctx)
	if n != 0 || err == nil || !strings.Contains(err.Error(), "HTTP 500") {
		t.Fatalf("Close() = %d, %v; want 0 and the delete error", n, err)
	}
}

func TestParseProbe(t *testing.T) {
	raw := []byte(`{"format":{"duration":"49.966667"},"streams":[
		{"codec_type":"video","width":1920,"height":1080,"avg_frame_rate":"30000/1001"},
		{"codec_type":"audio"},
		{"codec_type":"video","width":300,"height":300,"avg_frame_rate":"0/0","disposition":{"attached_pic":1}}]}`)
	m, err := parseProbe(raw)
	if err != nil {
		t.Fatal(err)
	}
	if !m.HasVideo || !m.HasAudio || m.Width != 1920 || m.Height != 1080 || m.SourceFPS != 29.97 ||
		m.DurationSeconds < 49.96 || m.DurationSeconds > 49.97 {
		t.Fatalf("parseProbe = %+v", m)
	}

	coverArt := []byte(`{"format":{"duration":"12.0"},"streams":[{"codec_type":"audio"},
		{"codec_type":"video","width":300,"height":300,"disposition":{"attached_pic":1}}]}`)
	m, err = parseProbe(coverArt)
	if err != nil {
		t.Fatal(err)
	}
	if m.HasVideo || !m.HasAudio {
		t.Fatalf("audio with cover art = %+v, want audio only", m)
	}
}
