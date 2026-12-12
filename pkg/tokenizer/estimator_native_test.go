package tokenizer

import (
	"testing"

	"github.com/sipeed/picoclaw/pkg/providers"
	"github.com/sipeed/picoclaw/pkg/providers/nativemedia"
)

func TestEstimateMessageTokens_NativeMediaCountsWhatItSends(t *testing.T) {
	base := EstimateMessageTokens(providers.Message{Role: "user", Content: "[Loaded audio from tool result above]"})
	audio := nativemedia.LocalRef(nativemedia.LocalMedia{MIME: "audio/mpeg", Path: "/a.mp3", Seconds: 600})
	withAudio := EstimateMessageTokens(providers.Message{
		Role: "user", Content: "[Loaded audio from tool result above]", Media: []string{audio},
	})
	if got, want := withAudio-base, nativemedia.AudioTokens(600); got != want {
		t.Fatalf("10 minutes of audio estimated at %d tokens, want %d (not a flat 256)", got, want)
	}
	video := nativemedia.LocalRef(nativemedia.LocalMedia{MIME: "video/mp4", Path: "/v.mp4", Seconds: 600})
	withVideo := EstimateMessageTokens(providers.Message{
		Role: "user", Content: "[Loaded audio from tool result above]", Media: []string{video},
	})
	if got := withVideo - base; got != nativemedia.VideoReferenceTokens {
		t.Fatalf("a video reference estimated at %d tokens, want %d", got, nativemedia.VideoReferenceTokens)
	}
	image := EstimateMessageTokens(providers.Message{
		Role: "user", Content: "[Loaded audio from tool result above]", Media: []string{"data:image/png;base64,AA"},
	})
	if got := image - base; got != 256 {
		t.Fatalf("an image is estimated at %d tokens, want the unchanged 256", got)
	}
}
