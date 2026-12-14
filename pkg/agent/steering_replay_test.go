package agent

import (
	"fmt"
	"sort"
	"testing"
	"time"

	"github.com/sipeed/picoclaw/pkg/providers"
)

// steeringReplayStep is one thing that happened to a session's steering queue:
// a message arriving (text set) or the turn polling the queue at a tool
// boundary (text empty). at counts from the start of the turn.
type steeringReplayStep struct {
	at   time.Duration
	text string
}

// kalmiaSteeringReplay reconstructs the shape of Kalmia's 41-minute turn that
// began at 12:20 UTC on 2026-12-14 (trace fc5a4edf), the one that logged seven
// "steering_enqueue: steering queue is full" errors:
//
//   - six loom wakes at 12:21, 12:23, 12:25, 12:27, 12:30 and 12:32 (the
//     "loom wake for kalmia: N films" lines in Logfire);
//   - batch and job wakes in between, which filled the queue to ten with no
//     poll yet (the trace shows no steered message injected before 12:43:50),
//     and one more wake at 12:42;
//   - a poll at 12:43:50, after a model step of several minutes, and a few
//     more at the ends of later 100-700 s model steps;
//   - 17 review-decided wakes, one per dashboard decision, from 12:47:49 to
//     12:49:53.
//
// The Logfire wake lines are the only exact times; the other arrivals and the
// later polls are placed inside the windows the trace gives.
func kalmiaSteeringReplay() []steeringReplayStep {
	at := func(minute, second int) time.Duration {
		return time.Duration(minute-20)*time.Minute + time.Duration(second)*time.Second
	}

	var steps []steeringReplayStep
	arrive := func(offset time.Duration, text string) {
		steps = append(steps, steeringReplayStep{at: offset, text: text})
	}
	poll := func(offset time.Duration) {
		steps = append(steps, steeringReplayStep{at: offset})
	}

	for i, minute := range []int{21, 23, 25, 27, 30, 32} {
		arrive(at(minute, 0), fmt.Sprintf("[Driftwood system: loom] loom wake for kalmia: %d films", i+2))
	}
	for i, minute := range []int{34, 36, 38, 40} {
		kind := "batch-finished"
		if i%2 == 1 {
			kind = "job-complete"
		}
		arrive(at(minute, 0), fmt.Sprintf("[Driftwood system: %s] %s %d finished", kind, kind, i+1))
	}
	arrive(at(42, 0), "[Driftwood system: batch-finished] batch 5 finished")

	poll(at(43, 50))
	poll(at(46, 20))

	const reviews = 17
	first, last := at(47, 49), at(49, 53)
	for i := 0; i < reviews; i++ {
		offset := first + (last-first)*time.Duration(i)/time.Duration(reviews-1)
		arrive(offset, fmt.Sprintf(
			"[Driftwood system: review-decided] review-decided: 1 approved, 0 denied (batch %02d)", i+1))
	}
	poll(at(49, 10))
	poll(at(50, 30))

	sort.SliceStable(steps, func(i, j int) bool { return steps[i].at < steps[j].at })
	return steps
}

// TestReplayKalmia20261214 plays that turn against the real enqueue and poll
// paths in both steering modes. Every message that arrived must reach the
// agent, in order: through a poll while the turn runs, or, once the turn has
// made its last poll, through the continuations that drain what is left.
func TestReplayKalmia20261214(t *testing.T) {
	for _, mode := range []SteeringMode{SteeringOneAtATime, SteeringAll} {
		t.Run(string(mode), func(t *testing.T) {
			al, _ := newAdmissionTestLoop(t, newTurnOrderProvider())
			al.SetSteeringMode(mode)

			const scope = "sk_v1_kalmia"
			var arrived, delivered []string
			collect := func() int {
				msgs := al.dequeueSteeringMessagesForScope(scope)
				for _, msg := range msgs {
					delivered = append(delivered, msg.Content)
				}
				return len(msgs)
			}

			for _, step := range kalmiaSteeringReplay() {
				if step.text == "" {
					collect()
					continue
				}
				arrived = append(arrived, step.text)
				if err := al.enqueueSteeringMessage(scope, "main", providers.Message{
					Role:    "user",
					Content: step.text,
				}); err != nil {
					t.Errorf("message %d of the turn, %q, was dropped at +%s: %v",
						len(arrived), step.text, step.at, err)
				}
			}

			// The turn is over: drain what is left the way
			// drainQueuedSteeringContinuations does.
			for al.pendingSteeringCountForScope(scope) > 0 {
				collect()
			}

			dropped := len(arrived) - len(delivered)
			t.Logf("mode %s: %d messages arrived, %d delivered, %d dropped",
				mode, len(arrived), len(delivered), dropped)
			if dropped != 0 {
				t.Fatalf("%d of %d messages never reached the agent", dropped, len(arrived))
			}
			for i := range arrived {
				if delivered[i] != arrived[i] {
					t.Fatalf("delivery %d is %q, want %q", i+1, delivered[i], arrived[i])
				}
			}
		})
	}
}
