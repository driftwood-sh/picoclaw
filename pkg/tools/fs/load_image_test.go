package fstools

import (
	"context"
	"encoding/base64"
	"image"
	"image/png"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"

	"github.com/sipeed/picoclaw/pkg/config"
	"github.com/sipeed/picoclaw/pkg/media"
	"github.com/sipeed/picoclaw/pkg/providers/nativemedia"
)

func TestLoadImage_PathRequired(t *testing.T) {
	tool := NewLoadImageTool("/tmp", false, 0, nil)
	ctx := WithToolContext(context.Background(), "test", "chat1")
	result := tool.Execute(ctx, map[string]any{})
	if !result.IsError {
		t.Fatal("expected error for missing path")
	}
}

func TestLoadImage_ResizesForManyImageLimit(t *testing.T) {
	dir := t.TempDir()
	imgPath := filepath.Join(dir, "wide.png")
	f, err := os.Create(imgPath)
	if err != nil {
		t.Fatal(err)
	}
	if err := png.Encode(f, image.NewRGBA(image.Rect(0, 0, 2120, 100))); err != nil {
		t.Fatal(err)
	}
	if err := f.Close(); err != nil {
		t.Fatal(err)
	}

	store := media.NewFileMediaStore()
	tool := NewLoadImageTool(dir, false, 0, store)
	ctx := WithToolContext(context.Background(), "test", "chat1")
	result := tool.Execute(ctx, map[string]any{"path": imgPath})
	if result.IsError {
		t.Fatalf("expected success, got: %s", result.ForLLM)
	}

	storedPath, meta, err := store.ResolveWithMeta(result.Media[0])
	if err != nil {
		t.Fatal(err)
	}
	if storedPath == imgPath {
		t.Fatal("expected oversized image to be stored as a resized copy")
	}
	if meta.ContentType != "image/jpeg" {
		t.Fatalf("content type = %q, want image/jpeg", meta.ContentType)
	}
	resizedFile, err := os.Open(storedPath)
	if err != nil {
		t.Fatal(err)
	}
	defer resizedFile.Close()
	cfg, _, err := image.DecodeConfig(resizedFile)
	if err != nil {
		t.Fatal(err)
	}
	if cfg.Width != maxVisionImageDimension || cfg.Height >= maxVisionImageDimension {
		t.Fatalf("resized dimensions = %dx%d, want width %d and smaller height", cfg.Width, cfg.Height, maxVisionImageDimension)
	}
}

func TestLoadImage_NilMediaStore(t *testing.T) {
	tool := NewLoadImageTool("/tmp", false, 0, nil)
	ctx := WithToolContext(context.Background(), "test", "chat1")
	result := tool.Execute(ctx, map[string]any{"path": "test.png"})
	if !result.IsError || result.ForLLM != "media store not configured" {
		t.Fatalf("expected media store error, got: %s", result.ForLLM)
	}
}

func TestLoadImage_NoChannelContext(t *testing.T) {
	store := media.NewFileMediaStore()
	tool := NewLoadImageTool("/tmp", false, 0, store)
	// No WithToolContext — should fail
	result := tool.Execute(context.Background(), map[string]any{"path": "test.png"})
	if !result.IsError || result.ForLLM != "no target channel/chat available" {
		t.Fatalf("expected channel error, got: %s", result.ForLLM)
	}
}

func TestLoadImage_NonImageFile(t *testing.T) {
	dir := t.TempDir()
	txtFile := filepath.Join(dir, "readme.txt")
	os.WriteFile(txtFile, []byte("hello"), 0o644)

	store := media.NewFileMediaStore()
	tool := NewLoadImageTool(dir, false, 0, store)
	ctx := WithToolContext(context.Background(), "test", "chat1")
	result := tool.Execute(ctx, map[string]any{"path": txtFile})
	if !result.IsError {
		t.Fatal("expected error for non-image file")
	}
}

func TestLoadImage_DefaultMaxSize(t *testing.T) {
	tool := NewLoadImageTool("/tmp", false, 0, nil)
	if tool.maxFileSize != config.DefaultMaxMediaSize {
		t.Errorf("expected default max size %d, got %d", config.DefaultMaxMediaSize, tool.maxFileSize)
	}
}

func TestLoadImage_FileTooLarge(t *testing.T) {
	dir := t.TempDir()
	bigFile := filepath.Join(dir, "big.png")
	// Create a file with PNG header but exceeding max size
	data := make([]byte, 1024)
	copy(data, []byte{0x89, 0x50, 0x4E, 0x47}) // PNG magic bytes
	os.WriteFile(bigFile, data, 0o644)

	store := media.NewFileMediaStore()
	tool := NewLoadImageTool(dir, false, 512, store) // maxSize = 512
	ctx := WithToolContext(context.Background(), "test", "chat1")
	result := tool.Execute(ctx, map[string]any{"path": bigFile})
	if !result.IsError {
		t.Fatal("expected error for oversized file")
	}
}

func TestLoadImage_SuccessPath(t *testing.T) {
	dir := t.TempDir()

	// Create a minimal valid PNG file (8-byte signature + minimal IHDR + IEND).
	// The PNG spec requires the 8-byte magic header: 0x89 P N G \r \n 0x1a \n
	pngSignature := []byte{0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A}
	// IHDR chunk: length(13) + "IHDR" + 1x1 px, 8-bit RGB, no interlace + CRC
	ihdr := []byte{
		0x00, 0x00, 0x00, 0x0D, // chunk length = 13
		0x49, 0x48, 0x44, 0x52, // "IHDR"
		0x00, 0x00, 0x00, 0x01, // width = 1
		0x00, 0x00, 0x00, 0x01, // height = 1
		0x08,             // bit depth = 8
		0x02,             // color type = RGB
		0x00, 0x00, 0x00, // compression, filter, interlace
		0x90, 0x77, 0x53, 0xDE, // CRC (valid for this IHDR)
	}
	// IEND chunk
	iend := []byte{
		0x00, 0x00, 0x00, 0x00, // chunk length = 0
		0x49, 0x45, 0x4E, 0x44, // "IEND"
		0xAE, 0x42, 0x60, 0x82, // CRC
	}

	pngData := make([]byte, 0, len(pngSignature)+len(ihdr)+len(iend))
	pngData = append(pngData, pngSignature...)
	pngData = append(pngData, ihdr...)
	pngData = append(pngData, iend...)

	imgPath := filepath.Join(dir, "test_image.png")
	if err := os.WriteFile(imgPath, pngData, 0o644); err != nil {
		t.Fatalf("failed to create test PNG: %v", err)
	}

	store := media.NewFileMediaStore()
	tool := NewLoadImageTool(dir, false, 0, store)
	ctx := WithToolContext(context.Background(), "test", "chat1")

	result := tool.Execute(ctx, map[string]any{"path": imgPath})

	// 1. Must not be an error
	if result.IsError {
		t.Fatalf("expected success, got error: %s", result.ForLLM)
	}

	// 2. Media must contain exactly one media:// ref
	if len(result.Media) != 1 {
		t.Fatalf("expected 1 media ref, got %d", len(result.Media))
	}
	if !strings.HasPrefix(result.Media[0], "media://") {
		t.Errorf("expected media ref to start with 'media://', got: %s", result.Media[0])
	}

	// 3. ForLLM must contain the [image: marker
	if !strings.Contains(result.ForLLM, "[image:") {
		t.Errorf("expected ForLLM to contain '[image:' marker, got: %s", result.ForLLM)
	}

	// 4. ForLLM should contain the generic [image: photo] placeholder
	//    (resolveMediaRefs will replace it with the actual path later)
	if !strings.Contains(result.ForLLM, "[image: photo]") {
		t.Errorf("expected ForLLM to contain '[image: photo]' placeholder, got: %s", result.ForLLM)
	}

	// 5. Verify the ref is resolvable in the store
	resolved, err := store.Resolve(result.Media[0])
	if err != nil {
		t.Fatalf("media ref not resolvable: %v", err)
	}
	if resolved != imgPath {
		t.Errorf("expected resolved path %q, got %q", imgPath, resolved)
	}
}

// Fixed bytes: importing image/gif in this package's tests would register the
// decoder and hide its absence from the released binary.
const (
	stillRedGIF = "R0lGODlhCAAIAAAAACH5BAEAAAAALAAAAAAIAAgAgQAAAP8AAAAA/wAAAAIHjI+py+1dAAA7"
	// Two frames, red then blue.
	animatedGIF = "R0lGODlhCAAIAAAAACH/C05FVFNDQVBFMi4wAwEAAAAh+QQBCgAAACwAAAAACAAIAIEAAAD/AAAAAP8AAAACB4yPqcvtXQAAIfkEAQoAAAAsAAAAAAgACACBAAAA/wAAAAD/AAAAAgeUj6nL7V0AADs="
	// A 16x16 screen whose only frame covers the bottom half: transparent
	// on the left, red on the right.
	partialGIF = "R0lGODlhEAAQAIEAAAAAAP8AAAAA/wAAACH5BAEAAAAALAAACAAQAAgAAAIThG+hq4jM3IFLJhoswNly/XlYAQA7"
)

func writeImageFixture(t *testing.T, dir, name, encoded string) string {
	t.Helper()
	data, err := base64.StdEncoding.DecodeString(encoded)
	if err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(dir, name)
	if err := os.WriteFile(path, data, 0o644); err != nil {
		t.Fatal(err)
	}
	return path
}

func decodeStoredImage(t *testing.T, store media.MediaStore, ref string) (image.Image, string) {
	t.Helper()
	path, meta, err := store.ResolveWithMeta(ref)
	if err != nil {
		t.Fatal(err)
	}
	f, err := os.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	img, _, err := image.Decode(f)
	if err != nil {
		t.Fatal(err)
	}
	return img, meta.ContentType
}

func assertPixel(t *testing.T, img image.Image, x, y int, wantR, wantG, wantB uint32) {
	t.Helper()
	r, g, b, _ := img.At(x, y).RGBA()
	for _, c := range [][2]uint32{{r >> 8, wantR}, {g >> 8, wantG}, {b >> 8, wantB}} {
		if max(c[0], c[1])-min(c[0], c[1]) > 40 {
			t.Fatalf("pixel (%d,%d) = %d,%d,%d, want %d,%d,%d", x, y, r>>8, g>>8, b>>8, wantR, wantG, wantB)
		}
	}
}

func TestLoadImage_GIFShowsItsFirstFrame(t *testing.T) {
	for name, fixture := range map[string]string{"still": stillRedGIF, "animated": animatedGIF} {
		t.Run(name, func(t *testing.T) {
			dir := t.TempDir()
			path := writeImageFixture(t, dir, name+".gif", fixture)
			store := media.NewFileMediaStore()
			tool := NewLoadImageTool(dir, true, 0, store)
			ctx := WithToolContext(context.Background(), "test", "chat1")

			result := tool.Execute(ctx, map[string]any{"path": path})
			if result.IsError {
				t.Fatalf("expected success, got: %s", result.ForLLM)
			}
			if !strings.Contains(result.ForLLM, "only the first frame") {
				t.Fatalf("result does not say a single frame is shown: %s", result.ForLLM)
			}
			// Providers refuse animated GIFs, so the file itself is never sent.
			img, contentType := decodeStoredImage(t, store, result.Media[0])
			if contentType != "image/jpeg" {
				t.Fatalf("content type = %q, want image/jpeg", contentType)
			}
			if img.Bounds() != image.Rect(0, 0, 8, 8) {
				t.Fatalf("bounds = %v, want the GIF's own 8x8", img.Bounds())
			}
			assertPixel(t, img, 4, 4, 255, 0, 0)
			if _, err := os.Stat(path); err != nil {
				t.Fatalf("source GIF must be kept: %v", err)
			}
		})
	}
}

func TestLook_GIFPreviewReference(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("uses a shell resolver")
	}
	dir := t.TempDir()
	path := writeImageFixture(t, dir, "preview.gif", partialGIF)
	store := media.NewFileMediaStore()
	tool := NewLookTool(NewLoadImageTool(dir, true, 0, store), NewLoadMediaTool(dir, true, nativemedia.Kinds{}, 0, 0, store),
		[]string{"sh", "-c", `cat "$0"`, path}, "")
	ctx := WithToolContext(context.Background(), "test", "chat1")

	result := tool.Execute(ctx, map[string]any{"sources": []any{"demo:preview"}})
	if result.IsError {
		t.Fatalf("expected success, got: %s", result.ForLLM)
	}
	img, _ := decodeStoredImage(t, store, result.Media[0])
	if img.Bounds() != image.Rect(0, 0, 16, 16) {
		t.Fatalf("bounds = %v, want the GIF's 16x16 screen", img.Bounds())
	}
	// Uncovered and transparent areas are white, so dark text stays readable.
	assertPixel(t, img, 8, 2, 255, 255, 255)
	assertPixel(t, img, 2, 13, 255, 255, 255)
	assertPixel(t, img, 13, 13, 255, 0, 0)
}

func TestLoadImage_OpensEveryAdvertisedFormat(t *testing.T) {
	// 1x1 images.
	fixtures := map[string]string{
		"JPEG": "/9j/2wCEAAMCAgICAgMCAgIDAwMDBAYEBAQEBAgGBgUGCQgKCgkICQkKDA8MCgsOCwkJDRENDg8QEBEQCgwSExIQEw8QEBABAwMDBAMECAQECBALCQsQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEP/AAAsIAAEAAQEBEQD/xAAUAAEAAAAAAAAAAAAAAAAAAAAJ/8QAFBABAAAAAAAAAAAAAAAAAAAAAP/aAAgBAQAAPwBUQf/Z",
		"PNG":  "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC",
		"GIF":  stillRedGIF,
		"WebP": "UklGRiIAAABXRUJQVlA4IBYAAAAwAQCdASoBAAEADsD+JaQAA3AAAAAA",
		"BMP":  "Qk06AAAAAAAAADYAAAAoAAAAAQAAAAEAAAABABgAAAAAAAQAAAATCwAAEwsAAAAAAAAAAAAAAAD/AA==",
	}
	// The list the model reads, so a newly advertised format needs a fixture here.
	_, list, _ := strings.Cut(NewLoadImageTool("", true, 0, nil).Description(), "Supported formats: ")
	list, _, _ = strings.Cut(list, ".")
	for _, format := range strings.Split(list, ", ") {
		t.Run(format, func(t *testing.T) {
			fixture, ok := fixtures[format]
			if !ok {
				t.Fatalf("no fixture for advertised format %q", format)
			}
			dir := t.TempDir()
			path := writeImageFixture(t, dir, "a."+strings.ToLower(format), fixture)
			tool := NewLoadImageTool(dir, true, 0, media.NewFileMediaStore())
			ctx := WithToolContext(context.Background(), "test", "chat1")
			if result := tool.Execute(ctx, map[string]any{"path": path}); result.IsError {
				t.Fatalf("expected success, got: %s", result.ForLLM)
			}
		})
	}
}
