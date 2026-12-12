package nativemedia

import (
	"context"
	"sync"
)

// Per-turn caps on video reads. Within one provider call the token budget
// bounds the reads (earlier reads are re-sent with every later round), but
// a turn makes many calls; these bound what one turn may decode and send
// in all: at gpt-6.3-astra's uncached rate a full allowance is about $8.
const (
	MaxTurnReadTokens = 1_000_000
	MaxTurnReadFrames = 3_000
)

// ReadQuota is what is left of one turn's video read allowance. It is
// carried in the turn's context (WithReadQuota); a provider called without
// one starts a fresh allowance for that call.
type ReadQuota struct {
	mu     sync.Mutex
	tokens int
	frames int
}

// NewReadQuota returns a full per-turn allowance.
func NewReadQuota() *ReadQuota {
	return &ReadQuota{tokens: MaxTurnReadTokens, frames: MaxTurnReadFrames}
}

type readQuotaKey struct{}

// WithReadQuota returns ctx carrying q.
func WithReadQuota(ctx context.Context, q *ReadQuota) context.Context {
	return context.WithValue(ctx, readQuotaKey{}, q)
}

// ReadQuotaFromContext returns the ReadQuota carried by ctx, or nil.
func ReadQuotaFromContext(ctx context.Context) *ReadQuota {
	if ctx == nil {
		return nil
	}
	q, _ := ctx.Value(readQuotaKey{}).(*ReadQuota)
	return q
}

// Take spends tokens and frames from the allowance when both fit, and
// reports whether they did and what is left.
func (q *ReadQuota) Take(tokens, frames int) (ok bool, leftTokens, leftFrames int) {
	q.mu.Lock()
	defer q.mu.Unlock()
	if tokens > q.tokens || frames > q.frames {
		return false, q.tokens, q.frames
	}
	q.tokens -= tokens
	q.frames -= frames
	return true, q.tokens, q.frames
}
