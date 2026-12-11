package nativemedia

import (
	"context"
	"errors"
	"sync"
	"time"
)

// UploadTTL is the expiry a provider sets on every file it uploads
// (OpenAI Files API expires_after, anchored at creation; 3600 s is the API's
// minimum). It is the timer that deletes a file when the process dies before
// the turn that uploaded it ends.
const UploadTTL = time.Hour

// UploadReuseAge is how long an upload is reused within one turn. An older
// one is uploaded again so a long turn never references a file that expires
// mid-request: the margin left (15 minutes) is longer than any LLM request.
const UploadReuseAge = 45 * time.Minute

// Uploads records the files a provider uploaded for one agent turn, so the
// same file is uploaded once per turn and every upload is deleted when the
// turn ends (Close). It is carried in the turn's context (WithUploads); a
// provider called without one deletes its uploads when the call returns.
type Uploads struct {
	mu      sync.Mutex
	entries map[string]*upload
	retired []*upload
	now     func() time.Time
}

type upload struct {
	fileID     string
	uploadedAt time.Time
	remove     func(ctx context.Context, fileID string) error
}

// NewUploads returns an empty upload record.
func NewUploads() *Uploads {
	return &Uploads{entries: map[string]*upload{}, now: time.Now}
}

type uploadsKey struct{}

// WithUploads returns ctx carrying u.
func WithUploads(ctx context.Context, u *Uploads) context.Context {
	return context.WithValue(ctx, uploadsKey{}, u)
}

// UploadsFromContext returns the Uploads carried by ctx, or nil.
func UploadsFromContext(ctx context.Context) *Uploads {
	if ctx == nil {
		return nil
	}
	u, _ := ctx.Value(uploadsKey{}).(*Uploads)
	return u
}

// FileID returns the provider file id for key, calling upload the first time
// key is seen in this turn and again once the earlier upload is older than
// UploadReuseAge (the earlier file is then deleted at Close with the rest).
// remove deletes one uploaded file; Close calls it for every upload.
func (u *Uploads) FileID(
	ctx context.Context,
	key string,
	uploadFn func(ctx context.Context) (string, error),
	remove func(ctx context.Context, fileID string) error,
) (string, error) {
	u.mu.Lock()
	defer u.mu.Unlock()

	if e, ok := u.entries[key]; ok {
		if u.now().Sub(e.uploadedAt) < UploadReuseAge {
			return e.fileID, nil
		}
		u.retired = append(u.retired, e)
		delete(u.entries, key)
	}

	fileID, err := uploadFn(ctx)
	if err != nil {
		return "", err
	}
	u.entries[key] = &upload{fileID: fileID, uploadedAt: u.now(), remove: remove}
	return fileID, nil
}

// Len reports how many uploads are waiting to be deleted.
func (u *Uploads) Len() int {
	u.mu.Lock()
	defer u.mu.Unlock()
	return len(u.entries) + len(u.retired)
}

// Close deletes every file uploaded during the turn and forgets them. It
// returns how many were deleted and the joined errors of those that were
// not (they still expire after UploadTTL).
func (u *Uploads) Close(ctx context.Context) (int, error) {
	u.mu.Lock()
	pending := append([]*upload(nil), u.retired...)
	for _, e := range u.entries {
		pending = append(pending, e)
	}
	u.entries = map[string]*upload{}
	u.retired = nil
	u.mu.Unlock()

	deleted := 0
	var errs []error
	for _, e := range pending {
		if e.remove == nil {
			continue
		}
		if err := e.remove(ctx, e.fileID); err != nil {
			errs = append(errs, err)
			continue
		}
		deleted++
	}
	return deleted, errors.Join(errs...)
}
