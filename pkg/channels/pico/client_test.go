package pico

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/gorilla/websocket"

	"github.com/sipeed/picoclaw/pkg/bus"
	"github.com/sipeed/picoclaw/pkg/channels"
	"github.com/sipeed/picoclaw/pkg/config"
)

func TestNewPicoClientChannel_MissingURL(t *testing.T) {
	bc := &config.Channel{Type: config.ChannelPicoClient, Enabled: true}
	_, err := NewPicoClientChannel(bc, &config.PicoClientSettings{}, bus.NewMessageBus())
	if err == nil {
		t.Fatal("expected error for missing URL")
	}
	if !strings.Contains(err.Error(), "url is required") {
		t.Fatalf("unexpected error: %v", err)
	}
}

func TestNewPicoClientChannel_OK(t *testing.T) {
	bc := &config.Channel{Type: config.ChannelPicoClient, Enabled: true}
	ch, err := NewPicoClientChannel(bc, &config.PicoClientSettings{
		URL: "ws://localhost:9999/ws",
	}, bus.NewMessageBus())
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if ch.Name() != "pico_client" {
		t.Fatalf("name = %q, want pico_client", ch.Name())
	}
}

func TestSend_NotRunning(t *testing.T) {
	bc := &config.Channel{Type: config.ChannelPicoClient, Enabled: true}
	ch, err := NewPicoClientChannel(bc, &config.PicoClientSettings{
		URL: "ws://localhost:9999/ws",
	}, bus.NewMessageBus())
	if err != nil {
		t.Fatal(err)
	}
	_, err = ch.Send(context.Background(), bus.OutboundMessage{Content: "hi"})
	if !errors.Is(err, channels.ErrNotRunning) {
		t.Fatalf("expected ErrNotRunning, got %v", err)
	}
}

// testServer starts a WS server that echoes message.send back as message.create.
func testServer(t *testing.T, token string) *httptest.Server {
	t.Helper()
	upgrader := websocket.Upgrader{CheckOrigin: func(*http.Request) bool { return true }}

	return httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if token != "" {
			auth := r.Header.Get("Authorization")
			if auth != "Bearer "+token {
				http.Error(w, "unauthorized", http.StatusUnauthorized)
				return
			}
		}

		conn, err := upgrader.Upgrade(w, r, nil)
		if err != nil {
			t.Logf("upgrade error: %v", err)
			return
		}
		defer conn.Close()

		for {
			_, raw, err := conn.ReadMessage()
			if err != nil {
				return
			}

			var msg PicoMessage
			if err := json.Unmarshal(raw, &msg); err != nil {
				continue
			}

			if msg.Type == TypeMessageSend {
				reply := newMessage(TypeMessageCreate, msg.Payload)
				reply.SessionID = msg.SessionID
				if err := conn.WriteJSON(reply); err != nil {
					return
				}
			}
		}
	}))
}

func wsURL(httpURL string) string {
	return "ws" + strings.TrimPrefix(httpURL, "http")
}

func TestClientChannel_ConnectAndSend(t *testing.T) {
	srv := testServer(t, "test-token")
	defer srv.Close()

	mb := bus.NewMessageBus()
	bc := &config.Channel{Type: config.ChannelPicoClient, Enabled: true}
	ch, err := NewPicoClientChannel(bc, &config.PicoClientSettings{
		URL:          wsURL(srv.URL),
		Token:        *config.NewSecureString("test-token"),
		SessionID:    "sess-1",
		PingInterval: 60,
		ReadTimeout:  10,
	}, mb)
	if err != nil {
		t.Fatal(err)
	}

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()

	if err = ch.Start(ctx); err != nil {
		t.Fatalf("Start: %v", err)
	}
	defer ch.Stop(ctx)

	// Send a message
	_, err = ch.Send(ctx, bus.OutboundMessage{
		ChatID:  "pico_client:sess-1",
		Content: "hello",
	})
	if err != nil {
		t.Fatalf("Send: %v", err)
	}
}

func TestClientChannel_AuthFailure(t *testing.T) {
	srv := testServer(t, "correct-token")
	defer srv.Close()

	bc := &config.Channel{Type: config.ChannelPicoClient, Enabled: true}
	ch, err := NewPicoClientChannel(bc, &config.PicoClientSettings{
		URL:   wsURL(srv.URL),
		Token: *config.NewSecureString("wrong-token"),
	}, bus.NewMessageBus())
	if err != nil {
		t.Fatal(err)
	}

	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer cancel()

	err = ch.Start(ctx)
	if err == nil {
		ch.Stop(ctx)
		t.Fatal("expected auth failure")
	}
}

func TestClientChannel_ReceivesServerMessage(t *testing.T) {
	srv := testServer(t, "")
	defer srv.Close()

	mb := bus.NewMessageBus()

	bc := &config.Channel{Type: config.ChannelPicoClient, Enabled: true}
	ch, err := NewPicoClientChannel(bc, &config.PicoClientSettings{
		URL:         wsURL(srv.URL),
		SessionID:   "sess-echo",
		ReadTimeout: 10,
	}, mb)
	if err != nil {
		t.Fatal(err)
	}

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()

	if err = ch.Start(ctx); err != nil {
		t.Fatalf("Start: %v", err)
	}
	defer ch.Stop(ctx)

	// Send a message; the echo server replies with message.create
	_, err = ch.Send(ctx, bus.OutboundMessage{
		ChatID:  "pico_client:sess-echo",
		Content: "ping",
	})
	if err != nil {
		t.Fatalf("Send: %v", err)
	}

	// The echoed message.create is processed by handleServerMessage which
	// calls HandleMessage → PublishInbound. Consume it from the bus.
	select {
	case msg := <-mb.InboundChan():
		if msg.Content != "ping" {
			t.Fatalf("received = %q, want %q", msg.Content, "ping")
		}
	case <-ctx.Done():
		t.Fatal("timed out waiting for echoed message")
	}
}

func TestClientChannel_StartTyping(t *testing.T) {
	srv := testServer(t, "")
	defer srv.Close()

	bc := &config.Channel{Type: config.ChannelPicoClient, Enabled: true}
	ch, err := NewPicoClientChannel(bc, &config.PicoClientSettings{
		URL:         wsURL(srv.URL),
		SessionID:   "sess-type",
		ReadTimeout: 10,
	}, bus.NewMessageBus())
	if err != nil {
		t.Fatal(err)
	}

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()

	if err = ch.Start(ctx); err != nil {
		t.Fatalf("Start: %v", err)
	}
	defer ch.Stop(ctx)

	stop, err := ch.StartTyping(ctx, "pico_client:sess-type")
	if err != nil {
		t.Fatalf("StartTyping: %v", err)
	}
	stop() // should not panic
}

// A locally closed connection is redialed and the send goes out on the new
// one (it used to fail at once with ErrSendFailed, which the channel manager
// treats as permanent, so the reply was lost).
func TestSend_ClosedConnectionReconnects(t *testing.T) {
	srv := testServer(t, "")
	defer srv.Close()

	bc := &config.Channel{Type: config.ChannelPicoClient, Enabled: true}
	ch, err := NewPicoClientChannel(bc, &config.PicoClientSettings{
		URL:         wsURL(srv.URL),
		SessionID:   "sess-close",
		ReadTimeout: 10,
	}, bus.NewMessageBus())
	if err != nil {
		t.Fatal(err)
	}

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()

	if err = ch.Start(ctx); err != nil {
		t.Fatalf("Start: %v", err)
	}

	// Force close the underlying connection
	ch.mu.Lock()
	ch.conn.close()
	ch.mu.Unlock()

	_, err = ch.Send(ctx, bus.OutboundMessage{
		ChatID:  "pico_client:sess-close",
		Content: "should reconnect",
	})
	if err != nil {
		t.Fatalf("expected the send to wait for the reconnect, got %v", err)
	}

	ch.Stop(ctx)
}

func TestParseInlineImageMedia_Valid(t *testing.T) {
	media, err := parseInlineImageMedia(map[string]any{
		"media": []any{
			"data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+X2ioAAAAASUVORK5CYII=",
		},
	})
	if err != nil {
		t.Fatalf("parseInlineImageMedia() error = %v", err)
	}
	if len(media) != 1 {
		t.Fatalf("len(media) = %d, want 1", len(media))
	}
}

func TestParseInlineImageMedia_Attachments(t *testing.T) {
	imageURL := "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+X2ioAAAAASUVORK5CYII="
	media, err := parseInlineImageMedia(map[string]any{
		"attachments": []any{
			map[string]any{
				"type": "image",
				"url":  imageURL,
			},
		},
	})
	if err != nil {
		t.Fatalf("parseInlineImageMedia() error = %v", err)
	}
	if len(media) != 1 || media[0] != imageURL {
		t.Fatalf("media = %#v, want attachment image payload", media)
	}
}

func TestPicoChannel_HandleMessageSend_AllowsMediaOnly(t *testing.T) {
	mb := bus.NewMessageBus()
	bc := &config.Channel{Type: "pico", Enabled: true}
	ch, err := NewPicoChannel(bc, &config.PicoSettings{
		Token: *config.NewSecureString("test-token"),
	}, mb)
	if err != nil {
		t.Fatalf("NewPicoChannel() error = %v", err)
	}

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()

	if err := ch.Start(ctx); err != nil {
		t.Fatalf("Start() error = %v", err)
	}
	defer ch.Stop(ctx)

	pc := &picoConn{id: "conn-1", sessionID: "sess-1"}
	ch.handleMessageSend(pc, PicoMessage{
		ID: "msg-1",
		Payload: map[string]any{
			"media": []any{
				"data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+X2ioAAAAASUVORK5CYII=",
			},
		},
	})

	select {
	case msg := <-mb.InboundChan():
		if msg.Content != "" {
			t.Fatalf("msg.Content = %q, want empty", msg.Content)
		}
		if len(msg.Media) != 1 || !strings.HasPrefix(msg.Media[0], "data:image/png;base64,") {
			t.Fatalf("msg.Media = %#v, want inline image payload", msg.Media)
		}
	case <-ctx.Done():
		t.Fatal("timed out waiting for inbound media message")
	}
}

func newTestPicoClientChannel(t *testing.T) (*PicoClientChannel, *bus.MessageBus) {
	t.Helper()

	mb := bus.NewMessageBus()
	bc := &config.Channel{Type: config.ChannelPicoClient, Enabled: true}
	ch, err := NewPicoClientChannel(bc, &config.PicoClientSettings{
		URL: "ws://localhost:8080/ws",
	}, mb)
	if err != nil {
		t.Fatalf("NewPicoClientChannel() error = %v", err)
	}
	ch.ctx = context.Background()

	return ch, mb
}

func assertInboundMessage(
	t *testing.T,
	mb *bus.MessageBus,
	wantContent string,
	wantMedia []string,
	timeoutMessage string,
) {
	t.Helper()

	select {
	case msg := <-mb.InboundChan():
		if msg.Content != wantContent {
			t.Fatalf("msg.Content = %q, want %s", msg.Content, wantContent)
		}
		if len(msg.Media) != len(wantMedia) {
			t.Fatalf("msg.Media = %#v, want %#v", msg.Media, wantMedia)
		}
		for i := range wantMedia {
			if msg.Media[i] != wantMedia[i] {
				t.Fatalf("msg.Media = %#v, want %#v", msg.Media, wantMedia)
			}
		}
	case <-time.After(time.Second):
		t.Fatal(timeoutMessage)
	}
}

func TestPicoClientChannel_HandleServerMessage_ForwardsMedia(t *testing.T) {
	ch, mb := newTestPicoClientChannel(t)
	pc := &picoConn{sessionID: "sess-media"}
	imageURL := "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+X2ioAAAAASUVORK5CYII="

	ch.handleServerMessage(pc, PicoMessage{
		Type: TypeMessageCreate,
		Payload: map[string]any{
			PayloadKeyContent: "describe this",
			"attachments": []any{
				map[string]any{
					"type": "image",
					"url":  imageURL,
				},
			},
		},
	})

	assertInboundMessage(
		t,
		mb,
		"describe this",
		[]string{imageURL},
		"timed out waiting for forwarded media message",
	)
}

func TestPicoClientChannel_HandleInbound_ForwardsMediaCreate(t *testing.T) {
	ch, mb := newTestPicoClientChannel(t)
	pc := &picoConn{sessionID: "sess-media-create"}
	imageURL := "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+X2ioAAAAASUVORK5CYII="

	ch.handleInbound(pc, PicoMessage{
		Type: TypeMediaCreate,
		Payload: map[string]any{
			PayloadKeyContent: "describe media.create",
			"attachments": []any{
				map[string]any{
					"type": "image",
					"url":  imageURL,
				},
			},
		},
	})

	assertInboundMessage(
		t,
		mb,
		"describe media.create",
		[]string{imageURL},
		"timed out waiting for media.create message",
	)
}

func TestPicoClientChannel_HandleServerMessage_ForwardsTextWithDownloadAttachment(t *testing.T) {
	mb := bus.NewMessageBus()
	bc := &config.Channel{Type: config.ChannelPicoClient, Enabled: true}
	ch, err := NewPicoClientChannel(bc, &config.PicoClientSettings{
		URL: "ws://localhost:8080/ws",
	}, mb)
	if err != nil {
		t.Fatalf("NewPicoClientChannel() error = %v", err)
	}

	ch.ctx = context.Background()
	pc := &picoConn{sessionID: "sess-download-attachment"}

	ch.handleServerMessage(pc, PicoMessage{
		Type: TypeMessageCreate,
		Payload: map[string]any{
			PayloadKeyContent: "see attached",
			"attachments": []any{
				map[string]any{
					"type":         "image",
					"url":          "/pico/media/abc",
					"filename":     "image.png",
					"content_type": "image/png",
				},
			},
		},
	})

	select {
	case msg := <-mb.InboundChan():
		if msg.Content != "see attached" {
			t.Fatalf("msg.Content = %q, want see attached", msg.Content)
		}
		if len(msg.Media) != 0 {
			t.Fatalf("msg.Media = %#v, want no inline media", msg.Media)
		}
	case <-time.After(time.Second):
		t.Fatal("timed out waiting for text message with download attachment")
	}
}

func TestPicoClientChannel_HandleServerMessage_ForwardsTextWithInvalidMediaPayload(t *testing.T) {
	mb := bus.NewMessageBus()
	bc := &config.Channel{Type: config.ChannelPicoClient, Enabled: true}
	ch, err := NewPicoClientChannel(bc, &config.PicoClientSettings{
		URL: "ws://localhost:8080/ws",
	}, mb)
	if err != nil {
		t.Fatalf("NewPicoClientChannel() error = %v", err)
	}

	ch.ctx = context.Background()
	pc := &picoConn{sessionID: "sess-invalid-media"}

	ch.handleServerMessage(pc, PicoMessage{
		Type: TypeMessageCreate,
		Payload: map[string]any{
			PayloadKeyContent: "hello despite invalid media",
			"attachments":     "not-an-array",
		},
	})

	select {
	case msg := <-mb.InboundChan():
		if msg.Content != "hello despite invalid media" {
			t.Fatalf("msg.Content = %q, want hello despite invalid media", msg.Content)
		}
		if len(msg.Media) != 0 {
			t.Fatalf("msg.Media = %#v, want no inline media", msg.Media)
		}
	case <-time.After(time.Second):
		t.Fatal("timed out waiting for text message with invalid media payload")
	}
}

func TestIsThoughtPayload(t *testing.T) {
	tests := []struct {
		name    string
		payload map[string]any
		want    bool
	}{
		{
			name:    "explicit thought kind",
			payload: map[string]any{PayloadKeyKind: MessageKindThought},
			want:    true,
		},
		{
			name:    "thought kind ignores case and whitespace",
			payload: map[string]any{PayloadKeyKind: "  ThOuGhT  "},
			want:    true,
		},
		{
			name:    "legacy thought bool remains supported for inbound compatibility",
			payload: map[string]any{PayloadKeyThought: true},
			want:    true,
		},
		{
			name:    "legacy thought false",
			payload: map[string]any{PayloadKeyThought: false},
			want:    false,
		},
		{
			name:    "tool calls kind",
			payload: map[string]any{PayloadKeyKind: MessageKindToolCalls},
			want:    false,
		},
		{
			name:    "non-string kind ignored",
			payload: map[string]any{PayloadKeyKind: true},
			want:    false,
		},
		{
			name:    "default normal",
			payload: map[string]any{PayloadKeyContent: "hello"},
			want:    false,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := isThoughtPayload(tt.payload); got != tt.want {
				t.Fatalf("isThoughtPayload() = %v, want %v", got, tt.want)
			}
		})
	}
}

func TestPicoClientChannel_HandleServerMessage_IgnoresThought(t *testing.T) {
	mb := bus.NewMessageBus()
	bc := &config.Channel{Type: config.ChannelPicoClient, Enabled: true}
	ch, err := NewPicoClientChannel(bc, &config.PicoClientSettings{
		URL: "ws://localhost:8080/ws",
	}, mb)
	if err != nil {
		t.Fatalf("NewPicoClientChannel() error = %v", err)
	}

	ch.ctx = context.Background()
	pc := &picoConn{sessionID: "sess-thought"}

	ch.handleServerMessage(pc, PicoMessage{
		Type: TypeMessageCreate,
		Payload: map[string]any{
			PayloadKeyContent: "internal reasoning",
			PayloadKeyKind:    MessageKindThought,
		},
	})

	select {
	case msg := <-mb.InboundChan():
		t.Fatalf("expected no inbound publish for thought payload, got %+v", msg)
	case <-time.After(150 * time.Millisecond):
	}
}

func TestPicoClientChannel_HandleServerMessage_IgnoresLegacyThoughtBool(t *testing.T) {
	mb := bus.NewMessageBus()
	bc := &config.Channel{Type: config.ChannelPicoClient, Enabled: true}
	ch, err := NewPicoClientChannel(bc, &config.PicoClientSettings{
		URL: "ws://localhost:8080/ws",
	}, mb)
	if err != nil {
		t.Fatalf("NewPicoClientChannel() error = %v", err)
	}

	ch.ctx = context.Background()
	pc := &picoConn{sessionID: "sess-thought-legacy"}

	ch.handleServerMessage(pc, PicoMessage{
		Type: TypeMessageCreate,
		Payload: map[string]any{
			PayloadKeyContent: "legacy internal reasoning",
			PayloadKeyThought: true,
		},
	})

	select {
	case msg := <-mb.InboundChan():
		t.Fatalf("expected no inbound publish for legacy thought payload, got %+v", msg)
	case <-time.After(150 * time.Millisecond):
	}
}

func TestReconnectBackoff_JitteredAndCapped(t *testing.T) {
	for n := 1; n <= 40; n++ {
		d := min(reconnectBaseBackoff<<min(n-1, 15), reconnectMaxBackoff)
		for range 50 {
			got := reconnectBackoff(n)
			if got < d/2 || got > d {
				t.Fatalf("reconnectBackoff(%d) = %v, want within [%v, %v]", n, got, d/2, d)
			}
		}
	}
}

// recyclingServer closes the first connection right after the upgrade with
// 1012 (the driftwood relay's routine recycle), refuses dials for gap, then
// accepts and records every message.send content on later connections.
func recyclingServer(t *testing.T, gap time.Duration) (*httptest.Server, <-chan string) {
	t.Helper()
	upgrader := websocket.Upgrader{CheckOrigin: func(*http.Request) bool { return true }}
	got := make(chan string, 8)
	var (
		mu       sync.Mutex
		conns    int
		reopenAt time.Time
	)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		n := conns
		refuse := n == 1 && time.Now().Before(reopenAt)
		if !refuse {
			conns++
		}
		mu.Unlock()
		if refuse {
			http.Error(w, "recycling", http.StatusServiceUnavailable)
			return
		}
		conn, err := upgrader.Upgrade(w, r, nil)
		if err != nil {
			return
		}
		defer conn.Close()
		if n == 0 {
			mu.Lock()
			reopenAt = time.Now().Add(gap)
			mu.Unlock()
			_ = conn.WriteMessage(websocket.CloseMessage,
				websocket.FormatCloseMessage(websocket.CloseServiceRestart, "recycle"))
			return
		}
		for {
			_, raw, err := conn.ReadMessage()
			if err != nil {
				return
			}
			var msg PicoMessage
			if json.Unmarshal(raw, &msg) == nil && msg.Type == TypeMessageSend {
				content, _ := msg.Payload[PayloadKeyContent].(string)
				got <- content
			}
		}
	}))
	return srv, got
}

// A reply produced while the server is recycling the socket must park and go
// out on the next connection, not fail with the permanent ErrSendFailed.
func TestClientChannel_SendDuringRecycleWaitsForReconnect(t *testing.T) {
	srv, got := recyclingServer(t, 700*time.Millisecond)
	defer srv.Close()

	bc := &config.Channel{Type: config.ChannelPicoClient, Enabled: true}
	ch, err := NewPicoClientChannel(bc, &config.PicoClientSettings{
		URL:         wsURL(srv.URL),
		SessionID:   "sess-1",
		ReadTimeout: 10,
	}, bus.NewMessageBus())
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithTimeout(context.Background(), 15*time.Second)
	defer cancel()
	if err = ch.Start(ctx); err != nil {
		t.Fatalf("Start: %v", err)
	}
	defer ch.Stop(ctx)

	// Wait until the first connection is torn down: we are in the gap.
	for {
		ch.mu.Lock()
		pc := ch.conn
		ch.mu.Unlock()
		if pc.closed.Load() {
			break
		}
		select {
		case <-ctx.Done():
			t.Fatal("first connection never closed")
		case <-time.After(5 * time.Millisecond):
		}
	}

	if _, err = ch.Send(ctx, bus.OutboundMessage{ChatID: "pico_client:sess-1", Content: "reply"}); err != nil {
		t.Fatalf("Send during recycle: %v", err)
	}
	select {
	case content := <-got:
		if content != "reply" {
			t.Fatalf("server got %q, want %q", content, "reply")
		}
	case <-ctx.Done():
		t.Fatal("server never received the reply")
	}
}

// With no connection coming back, Send gives up after sendReconnectWait with
// ErrSendFailed instead of blocking forever.
func TestClientChannel_SendGivesUpWhenServerStaysDown(t *testing.T) {
	srv, _ := recyclingServer(t, time.Hour)
	defer srv.Close()

	old := sendReconnectWait
	sendReconnectWait = 300 * time.Millisecond
	defer func() { sendReconnectWait = old }()

	bc := &config.Channel{Type: config.ChannelPicoClient, Enabled: true}
	ch, err := NewPicoClientChannel(bc, &config.PicoClientSettings{
		URL:         wsURL(srv.URL),
		ReadTimeout: 10,
	}, bus.NewMessageBus())
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	if err = ch.Start(ctx); err != nil {
		t.Fatalf("Start: %v", err)
	}
	defer ch.Stop(ctx)

	for {
		ch.mu.Lock()
		pc := ch.conn
		ch.mu.Unlock()
		if pc.closed.Load() {
			break
		}
		time.Sleep(5 * time.Millisecond)
	}
	start := time.Now()
	_, err = ch.Send(ctx, bus.OutboundMessage{ChatID: "pico_client:x", Content: "lost"})
	if !errors.Is(err, channels.ErrSendFailed) {
		t.Fatalf("Send = %v, want ErrSendFailed", err)
	}
	if waited := time.Since(start); waited < 250*time.Millisecond {
		t.Fatalf("Send gave up after %v, want it to wait ~sendReconnectWait", waited)
	}
}

// Two gateway processes sharing one token kick each other off: the server
// closes every connection right after the upgrade. The client must back off
// instead of redialing in a hot loop (one DB lookup per dial server-side).
func TestClientChannel_FlappingConnectionBacksOff(t *testing.T) {
	upgrader := websocket.Upgrader{CheckOrigin: func(*http.Request) bool { return true }}
	var dials atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		conn, err := upgrader.Upgrade(w, r, nil)
		if err != nil {
			return
		}
		dials.Add(1)
		_ = conn.WriteMessage(websocket.CloseMessage,
			websocket.FormatCloseMessage(websocket.CloseServiceRestart, "replaced"))
		_ = conn.Close()
	}))
	defer srv.Close()

	bc := &config.Channel{Type: config.ChannelPicoClient, Enabled: true}
	ch, err := NewPicoClientChannel(bc, &config.PicoClientSettings{
		URL:         wsURL(srv.URL),
		ReadTimeout: 10,
	}, bus.NewMessageBus())
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	if err = ch.Start(ctx); err != nil {
		t.Fatalf("Start: %v", err)
	}
	time.Sleep(3 * time.Second)
	_ = ch.Stop(ctx)

	// Each flap counts as a failure: waits of >=250 ms, then 0.25-0.5 s,
	// 0.5-1 s, 1-2 s ... allow at most 8 dials in 3 s. A hot loop makes
	// hundreds.
	if n := dials.Load(); n < 2 || n > 8 {
		t.Fatalf("%d dials in 3s; want 2..8 (backed off, but still redialing)", n)
	}
}

func TestClientKeepsPreviewHandlesSeparate(t *testing.T) {
	ch, mb := newTestPicoClientChannel(t)
	ch.handleServerMessage(&picoConn{sessionID: "test"}, PicoMessage{
		Type:    TypeMessageCreate,
		Payload: map[string]any{PayloadKeyContent: "complete", "media_refs": []any{"clip:a", "clip:b"}},
	})
	select {
	case msg := <-mb.InboundChan():
		if len(msg.Media) != 0 || msg.Context.Raw["media_refs"] != `["clip:a","clip:b"]` {
			t.Fatalf("wrong media: %+v", msg)
		}
	case <-time.After(time.Second):
		t.Fatal("no completion")
	}
}
