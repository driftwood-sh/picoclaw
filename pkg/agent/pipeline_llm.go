// PicoClaw - Ultra-lightweight personal AI agent

package agent

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"time"

	"github.com/sipeed/picoclaw/pkg/constants"
	runtimeevents "github.com/sipeed/picoclaw/pkg/events"
	"github.com/sipeed/picoclaw/pkg/logger"
	"github.com/sipeed/picoclaw/pkg/providers"
)

// isRecoverableEmptyResponse reports whether a successful LLM response carried
// neither visible text nor tool calls and was not an explicit refusal — the
// signature of a thinking-only turn that ended without emitting a text block.
// These are worth retrying; refusals (a deliberate outcome) and normal
// responses are not.
func isRecoverableEmptyResponse(resp *providers.LLMResponse) bool {
	if resp == nil {
		return false
	}
	if len(resp.ToolCalls) > 0 {
		return false
	}
	if resp.FinishReason == "refusal" {
		return false
	}
	return strings.TrimSpace(resp.Content) == ""
}

// refusalFailoverEligible reports whether a refusal should re-run on the
// configured refusal failover model. All of these must hold:
//   - an explicit refusal with no tool calls;
//   - a failover model resolved on the agent;
//   - the failover model is not already at the front of the chain (after a
//     switch, or during a hold, the refusing primary sits at the tail);
//   - the refusal came from the front candidate, not from a later fallback
//     that answered after the front failed.
//
// Every other refusal surfaces as-is: a refusal from the failover model, a
// refusal from a fallback when the front never refused, and a refusal from
// the primary reached at the tail. So one call switches at most once, and a
// hold never arms for a model that did not refuse.
func refusalFailoverEligible(agent *AgentInstance, resp *providers.LLMResponse, exec *turnExecution) bool {
	if resp == nil || resp.FinishReason != "refusal" || len(resp.ToolCalls) > 0 {
		return false
	}
	if agent == nil || len(agent.RefusalFailoverCandidates) == 0 || exec == nil {
		return false
	}
	failover := agent.RefusalFailoverCandidates[0]
	if len(exec.activeCandidates) == 0 {
		// No candidate list: the active model is the only one that can answer.
		return exec.activeModel != failover.Model
	}
	front := exec.activeCandidates[0]
	if front.StableKey() == failover.StableKey() {
		return false
	}
	return exec.answeringKey == front.StableKey()
}

// refusalFailoverChain puts the refusal failover candidate first, keeps the
// other fallbacks in their order, and moves the dropped front candidate (the
// model that refused, or the primary during a hold) to the end, without
// duplicates. An error from the failover model then still reaches the
// original primary through the normal fallback chain.
func refusalFailoverChain(
	failover providers.FallbackCandidate,
	candidates []providers.FallbackCandidate,
) []providers.FallbackCandidate {
	chain := make([]providers.FallbackCandidate, 0, len(candidates)+1)
	seen := map[string]bool{failover.StableKey(): true}
	chain = append(chain, failover)
	add := func(candidate providers.FallbackCandidate) {
		key := candidate.StableKey()
		if seen[key] {
			return
		}
		seen[key] = true
		chain = append(chain, candidate)
	}
	for i, candidate := range candidates {
		if i == 0 {
			continue
		}
		add(candidate)
	}
	if len(candidates) > 0 {
		add(candidates[0])
	}
	return chain
}

// repointExecToCandidate switches the exec's candidate list, provider, and
// model to the given candidate so the next attempt runs on it, keeping the
// single-candidate path (which sends exec.llmOpts directly) correct. Thinking
// options are recomputed for the new candidate's model config — the previous
// model's thinking options must not be sent to a provider family that rejects
// them. Mirrors the per-candidate setup in runCandidate. Returns false when
// the candidate's provider cannot be resolved (leaving the exec untouched).
func (p *Pipeline) repointExecToCandidate(
	ts *turnState,
	exec *turnExecution,
	next providers.FallbackCandidate,
	candidates []providers.FallbackCandidate,
) bool {
	provider, err := providerForFallbackCandidate(
		ts.agent, exec.activeProvider, exec.activeCandidates, next.Provider, next.Model,
	)
	if err != nil {
		return false
	}
	exec.activeCandidates = candidates
	exec.activeProvider = provider
	exec.activeModel = next.Model
	exec.llmModel = next.Model
	exec.llmModelName = resolvedCandidateModelName([]providers.FallbackCandidate{next}, exec.llmModelName)
	exec.activeModelConfig = resolveActiveModelConfig(
		p.Cfg,
		ts.agent.Workspace,
		[]providers.FallbackCandidate{next},
		next.Model,
		p.Cfg.Agents.Defaults.Provider,
	)
	if exec.llmOpts != nil {
		delete(exec.llmOpts, "thinking_level")
		nextThinking := thinkingSettingsFromModelConfig(exec.activeModelConfig)
		applyThinkingOption(exec.llmOpts, provider, nextThinking, true, ts.agent.ID)
		exec.suppressReasoning = shouldSuppressReasoningFor(nextThinking)
	}
	return true
}

// escalateToFallbackModel drops the leading (just-failed) model candidate so the
// next attempt runs on the configured fallback model. It also repoints the
// active provider/model so the single-candidate path is correct if only one
// candidate remains. Returns the from/to model names and false when there is no
// fallback to escalate to (leaving the candidate list untouched).
func (p *Pipeline) escalateToFallbackModel(ts *turnState, exec *turnExecution) (string, string, bool) {
	if exec == nil || len(exec.activeCandidates) <= 1 {
		return "", "", false
	}
	from := exec.activeCandidates[0]
	next := exec.activeCandidates[1]
	if !p.repointExecToCandidate(ts, exec, next, exec.activeCandidates[1:]) {
		return "", "", false
	}
	return from.Model, next.Model, true
}

// switchToRefusalFailover fronts the refusal failover candidate so the next
// attempt runs on it. The remaining fallbacks stay behind the failover model,
// and the refusing lead candidate moves to the end (mirrors turn-start hold
// selection, see refusalFailoverChain). Returns the from/to model names and
// false when the exec could not be repointed.
func (p *Pipeline) switchToRefusalFailover(ts *turnState, exec *turnExecution) (string, string, bool) {
	if exec == nil || ts == nil || ts.agent == nil || len(ts.agent.RefusalFailoverCandidates) == 0 {
		return "", "", false
	}
	next := ts.agent.RefusalFailoverCandidates[0]
	candidates := refusalFailoverChain(next, exec.activeCandidates)
	from := exec.activeModel
	if !p.repointExecToCandidate(ts, exec, next, candidates) {
		return "", "", false
	}
	return from, next.Model, true
}

// CallLLM performs an LLM call with fallback support, hook invocation, and retry logic.
// It handles PreLLM setup, the actual LLM invocation with retry, and AfterLLM processing.
// Returns Control indicating what the coordinator should do next.
func (p *Pipeline) CallLLM(
	ctx context.Context,
	turnCtx context.Context,
	ts *turnState,
	exec *turnExecution,
	iteration int,
) (Control, error) {
	al := p.al
	maxMediaSize := p.Cfg.Agents.Defaults.GetMaxMediaSize()

	// PreLLM: resolve media refs (except on iteration 1 where user media is already resolved)
	if iteration > 1 {
		exec.messages = resolveMediaRefs(
			exec.messages,
			p.MediaStore,
			maxMediaSize,
			exec.currentTurnStart,
			ts.mediaTurn(),
		)
	}

	// PreLLM: graceful terminal handling
	exec.gracefulTerminal, _ = ts.gracefulInterruptRequested()
	exec.providerToolDefs = ts.agent.Tools.ToProviderDefs()
	exec.providerToolDefs = filterToolsByTurnProfile(exec.providerToolDefs, ts.profile)

	// Native web search support
	webSearchEnabled := al.cfg.Tools.IsToolEnabled("web") && turnProfileToolAllowed(ts.profile, "web_search")
	exec.useNativeSearch = webSearchEnabled && al.cfg.Tools.Web.PreferNative &&
		func() bool {
			if ns, ok := ts.agent.Provider.(providers.NativeSearchCapable); ok {
				return ns.SupportsNativeSearch()
			}
			return false
		}()
	if exec.useNativeSearch {
		filtered := make([]providers.ToolDefinition, 0, len(exec.providerToolDefs))
		for _, td := range exec.providerToolDefs {
			if td.Function.Name != "web_search" {
				filtered = append(filtered, td)
			}
		}
		exec.providerToolDefs = filtered
	}

	exec.callMessages = exec.messages
	if exec.gracefulTerminal {
		exec.callMessages = append(append([]providers.Message(nil), exec.messages...), ts.interruptHintMessage())
		exec.providerToolDefs = nil
		ts.markGracefulTerminalUsed()
	}
	if err := p.routeMediaTurn(ts, exec); err != nil {
		return ControlBreak, err
	}

	exec.llmOpts = map[string]any{
		"max_tokens":       ts.agent.MaxTokens,
		"temperature":      ts.agent.Temperature,
		"prompt_cache_key": ts.agent.ID,
	}
	if exec.useNativeSearch {
		exec.llmOpts["native_search"] = true
	}
	applyTurnThinkingOptions(exec, ts.agent, exec.activeProvider, true)

	exec.llmModel = exec.activeModel

	// Project only the definitions left by the registry, turn profile and
	// native search selection. Keep this exact call's routes for dispatch.
	exec.providerToolDefs, exec.toolRoutes = groupTools(exec.providerToolDefs, ts.agent.toolGroups)

	// BeforeLLM hook
	if p.Hooks != nil {
		llmReq, decision := p.Hooks.BeforeLLM(turnCtx, &LLMHookRequest{
			Meta:             ts.eventMeta("runTurn", "turn.llm.request"),
			Context:          cloneTurnContext(ts.turnCtx),
			Model:            exec.llmModel,
			Messages:         exec.callMessages,
			Tools:            exec.providerToolDefs,
			Options:          exec.llmOpts,
			GracefulTerminal: exec.gracefulTerminal,
		})
		switch decision.normalizedAction() {
		case HookActionContinue, HookActionModify:
			if llmReq != nil {
				prevModel := exec.llmModel
				exec.llmModel = llmReq.Model
				exec.callMessages = llmReq.Messages
				// HookManager preserves the original definitions. Refiltering
				// groups by raw names would drop every allowed grouped action.
				if len(exec.toolRoutes.groups) == 0 {
					exec.providerToolDefs = filterToolsByTurnProfile(llmReq.Tools, ts.profile)
				}
				exec.llmOpts = llmReq.Options
				nativeSearchAllowed := exec.useNativeSearch &&
					turnProfileToolAllowed(ts.profile, "web_search")
				if !nativeSearchAllowed {
					delete(exec.llmOpts, "native_search")
				}
				if strings.TrimSpace(exec.llmModel) != "" && (exec.llmModel != prevModel || llmReq.Fallbacks != nil) {
					p.applyBeforeLLMModelRewrite(ts, exec, llmReq.Fallbacks)
					applyTurnThinkingOptions(exec, ts.agent, exec.activeProvider, true)
				}
			}
		case HookActionAbortTurn:
			cancelConfiguredStreamingLLM(turnCtx, exec)
			exec.abortedByHook = true
			return ControlBreak, nil
		case HookActionHardAbort:
			cancelConfiguredStreamingLLM(turnCtx, exec)
			_ = ts.requestHardAbort()
			exec.abortedByHardAbort = true
			return ControlBreak, nil
		}
	}

	al.emitEvent(
		runtimeevents.KindAgentLLMRequest,
		ts.eventMeta("runTurn", "turn.llm.request"),
		LLMRequestPayload{
			Model:         exec.llmModel,
			MessagesCount: len(exec.callMessages),
			ToolsCount:    len(exec.providerToolDefs),
			MaxTokens:     ts.agent.MaxTokens,
			Temperature:   ts.agent.Temperature,
		},
	)

	logger.DebugCF("agent", "LLM request",
		map[string]any{
			"agent_id":          ts.agent.ID,
			"iteration":         iteration,
			"model":             exec.llmModel,
			"messages_count":    len(exec.callMessages),
			"tools_count":       len(exec.providerToolDefs),
			"max_tokens":        ts.agent.MaxTokens,
			"temperature":       ts.agent.Temperature,
			"system_prompt_len": len(exec.callMessages[0].Content),
		})
	logger.DebugCF("agent", "Full LLM request",
		map[string]any{
			"iteration":     iteration,
			"messages_json": formatMessagesForLog(exec.callMessages),
			"tools_json":    formatToolsForLog(exec.providerToolDefs),
		})

	// LLM call closure with fallback support
	callLLM := func(messagesForCall []providers.Message, toolDefsForCall []providers.ToolDefinition) (*providers.LLMResponse, error) {
		// The single-candidate paths (configured streaming and the direct
		// provider call) answer with the front candidate. The fallback chain
		// below overwrites this with the candidate that actually answered.
		exec.answeringKey = ""
		if len(exec.activeCandidates) > 0 {
			exec.answeringKey = exec.activeCandidates[0].StableKey()
		}
		providerCtx, providerCancel := context.WithCancel(turnCtx)
		ts.setProviderCancel(providerCancel)
		defer func() {
			providerCancel()
			ts.clearProviderCancel(providerCancel)
		}()

		al.activeRequestsInc()
		defer al.activeRequestsDec()

		// The front candidate's native media decide what the streaming and
		// direct paths send; each fallback candidate decides its own below.
		frontMedia := nativeMediaForCall(exec.activeModelConfig, exec.activeProvider)
		if response, handled, streamErr := p.tryConfiguredStreamingLLM(
			providerCtx,
			ts,
			exec,
			messagesForNativeMedia(messagesForCall, frontMedia, exec.llmModel),
			toolsForNativeMedia(toolDefsForCall, frontMedia),
		); handled {
			return response, streamErr
		}

		runCandidate := func(
			ctx context.Context,
			candidate providers.FallbackCandidate,
		) (*providers.LLMResponse, error) {
			candidateProvider, err := providerForFallbackCandidate(
				ts.agent,
				exec.activeProvider,
				exec.activeCandidates,
				candidate.Provider,
				candidate.Model,
			)
			if err != nil {
				return nil, err
			}
			callOpts := shallowCloneLLMOptions(exec.llmOpts)
			delete(callOpts, "thinking_level")
			candidateCfg := resolveActiveModelConfig(
				p.Cfg,
				ts.agent.Workspace,
				[]providers.FallbackCandidate{candidate},
				candidate.Model,
				p.Cfg.Agents.Defaults.Provider,
			)
			candidateThinking := thinkingSettingsFromModelConfig(candidateCfg)
			applyThinkingOption(callOpts, candidateProvider, candidateThinking, true, ts.agent.ID)
			exec.suppressReasoning = shouldSuppressReasoningFor(candidateThinking)
			candidateMedia := nativeMediaForCall(candidateCfg, candidateProvider)
			applyNativeMediaOption(callOpts, candidateMedia, ts.agent.ContextWindow)
			return candidateProvider.Chat(
				ctx,
				messagesForNativeMedia(messagesForCall, candidateMedia, candidate.Model),
				toolsForNativeMedia(toolDefsForCall, candidateMedia),
				candidate.Model,
				callOpts,
			)
		}

		if len(exec.activeCandidates) > 1 && p.Fallback != nil {
			var (
				fbResult *providers.FallbackResult
				fbErr    error
			)
			if hasMediaRefs(messagesForCall) {
				fbResult, fbErr = p.Fallback.ExecuteImage(
					providerCtx,
					exec.activeCandidates,
					func(ctx context.Context, provider, model string) (*providers.LLMResponse, error) {
						candidate := providers.FallbackCandidate{Provider: provider, Model: model}
						for _, configured := range exec.activeCandidates {
							if configured.Provider == provider && configured.Model == model {
								candidate = configured
								break
							}
						}
						return runCandidate(ctx, candidate)
					},
				)
			} else {
				fbResult, fbErr = p.Fallback.ExecuteCandidate(
					providerCtx,
					exec.activeCandidates,
					runCandidate,
				)
			}
			if fbErr != nil {
				return nil, fbErr
			}
			exec.answeringKey = fbResult.IdentityKey
			if fbResult.Provider != "" && len(fbResult.Attempts) > 0 {
				logger.InfoCF(
					"agent",
					fmt.Sprintf("Fallback: succeeded with %s/%s after %d attempts",
						fbResult.Provider, fbResult.Model, len(fbResult.Attempts)+1),
					map[string]any{"agent_id": ts.agent.ID, "iteration": iteration},
				)
			}
			for _, candidate := range exec.activeCandidates {
				if candidate.StableKey() != fbResult.IdentityKey {
					continue
				}
				exec.llmModelName = resolvedCandidateModelName(
					[]providers.FallbackCandidate{candidate},
					exec.llmModelName,
				)
				break
			}
			return fbResult.Response, nil
		}
		callOpts := exec.llmOpts
		if frontMedia.Any() {
			callOpts = shallowCloneLLMOptions(exec.llmOpts)
			applyNativeMediaOption(callOpts, frontMedia, ts.agent.ContextWindow)
		}
		return exec.activeProvider.Chat(
			providerCtx,
			messagesForNativeMedia(messagesForCall, frontMedia, exec.llmModel),
			toolsForNativeMedia(toolDefsForCall, frontMedia),
			exec.llmModel,
			callOpts,
		)
	}

	// Retry loop
	var err error
	maxRetries := p.Cfg.Agents.Defaults.MaxLLMRetries
	if maxRetries <= 0 {
		maxRetries = 2
	}
	backoffSecs := p.Cfg.Agents.Defaults.LLMRetryBackoffSecs
	if backoffSecs <= 0 {
		backoffSecs = 2
	}
	escalatedEmpty := false
	for retry := 0; retry <= maxRetries; retry++ {
		exec.response, err = callLLM(exec.callMessages, exec.providerToolDefs)
		if err == nil {
			// Recover from a successful-but-empty response: no text and no tool
			// calls. Turns that spend their budget on thinking and end without
			// emitting a text block (common on Claude/Fable with thinking on)
			// land here. Retry (bounded by maxRetries) — a fresh sample usually
			// produces text. Retry immediately: unlike a 429/529 this is not a
			// server-load signal, so a backoff would only add founder-visible
			// latency. An explicit refusal is NOT retried; it is surfaced with
			// an honest reason downstream.
			if retry < maxRetries && isRecoverableEmptyResponse(exec.response) {
				reason := "empty_response"
				// If the same model has come back empty on a retry, escalate the
				// remaining attempts to the configured fallback model. An empty
				// response is HTTP 200, so the fallback chain (which only advances
				// on classified errors) never switches on its own — a persistently
				// thinking-only primary would otherwise loop until the default.
				if retry >= 1 && !escalatedEmpty {
					if from, to, ok := p.escalateToFallbackModel(ts, exec); ok {
						escalatedEmpty = true
						reason = "empty_response_model_escalation"
						logger.WarnCF("agent", "Empty responses persist; escalating to fallback model", map[string]any{
							"agent_id":  ts.agent.ID,
							"iteration": iteration,
							"from":      from,
							"to":        to,
						})
					}
				}
				al.emitEvent(
					runtimeevents.KindAgentLLMRetry,
					ts.eventMeta("runTurn", "turn.llm.retry"),
					LLMRetryPayload{
						Attempt:    retry + 1,
						MaxRetries: maxRetries,
						Reason:     reason,
					},
				)
				logger.WarnCF("agent", "Empty LLM response (no content, no tool calls), retrying", map[string]any{
					"agent_id":      ts.agent.ID,
					"iteration":     iteration,
					"finish_reason": exec.response.FinishReason,
					"retry":         retry,
				})
				if ts.hardAbortRequested() {
					_ = ts.requestHardAbort()
					return ControlBreak, nil
				}
				continue
			}
			// A refusal is terminal for the refusing model — retrying it re-runs
			// the same classifier. When a failover model is configured, re-run
			// the call there and arm the hold so subsequent turns start on it.
			// Arm even with the retry budget exhausted: this turn dies, but the
			// next ones skip the refusing primary. Retry immediately — a refusal
			// is not a load signal. A refusal from the failover model itself is
			// not eligible and surfaces downstream unchanged.
			if refusalFailoverEligible(ts.agent, exec.response, exec) {
				ts.agent.ArmRefusalHold(p.Cfg.Agents.Defaults.RefusalFailover.HoldDuration())
				if retry < maxRetries {
					if from, to, ok := p.switchToRefusalFailover(ts, exec); ok {
						holdUntil, _ := ts.agent.RefusalHoldUntil()
						al.emitEvent(
							runtimeevents.KindAgentLLMRetry,
							ts.eventMeta("runTurn", "turn.llm.retry"),
							LLMRetryPayload{
								Attempt:    retry + 1,
								MaxRetries: maxRetries,
								Reason:     "refusal_model_failover",
							},
						)
						logger.WarnCF("agent", "Model refused; failing over to refusal failover model", map[string]any{
							"agent_id":   ts.agent.ID,
							"iteration":  iteration,
							"from":       from,
							"to":         to,
							"hold_until": holdUntil.Format(time.RFC3339),
						})
						if ts.hardAbortRequested() {
							_ = ts.requestHardAbort()
							return ControlBreak, nil
						}
						continue
					}
				}
			}
			break
		}
		if ts.hardAbortRequested() && errors.Is(err, context.Canceled) {
			_ = ts.requestHardAbort()
			exec.abortedByHardAbort = true
			return ControlBreak, nil
		}
		if isConfiguredStreamingVisibleError(err) {
			break
		}

		if hasMediaRefs(exec.callMessages) && isVisionUnsupportedError(err) {
			return ControlBreak, visionUnsupportedModelError(
				exec.llmModelName,
				len(ts.agent.ImageCandidates) > 0,
			)
		}

		errMsg := strings.ToLower(err.Error())
		retryReason, isTransientError := transientLLMRetryReason(err)
		isContextError := !isTransientError && (strings.Contains(errMsg, "context_length_exceeded") ||
			strings.Contains(errMsg, "context window") ||
			strings.Contains(errMsg, "context_window") ||
			strings.Contains(errMsg, "maximum context length") ||
			strings.Contains(errMsg, "token limit") ||
			strings.Contains(errMsg, "too many tokens") ||
			strings.Contains(errMsg, "max_tokens") ||
			strings.Contains(errMsg, "invalidparameter") ||
			strings.Contains(errMsg, "prompt is too long") ||
			strings.Contains(errMsg, "request too large"))

		if isTransientError && retry < maxRetries {
			backoff := time.Duration(retry+1) * time.Duration(backoffSecs) * time.Second
			al.emitEvent(
				runtimeevents.KindAgentLLMRetry,
				ts.eventMeta("runTurn", "turn.llm.retry"),
				LLMRetryPayload{
					Attempt:    retry + 1,
					MaxRetries: maxRetries,
					Reason:     retryReason,
					Error:      err.Error(),
					Backoff:    backoff,
				},
			)
			logger.WarnCF("agent", "Transient LLM error, retrying after backoff", map[string]any{
				"error":   err.Error(),
				"reason":  retryReason,
				"retry":   retry,
				"backoff": backoff.String(),
			})
			if sleepErr := sleepWithContext(turnCtx, backoff); sleepErr != nil {
				if ts.hardAbortRequested() {
					_ = ts.requestHardAbort()
					return ControlBreak, nil
				}
				err = sleepErr
				break
			}
			continue
		}

		if isContextError && retry < maxRetries && !ts.opts.NoHistory {
			al.emitEvent(
				runtimeevents.KindAgentLLMRetry,
				ts.eventMeta("runTurn", "turn.llm.retry"),
				LLMRetryPayload{
					Attempt:    retry + 1,
					MaxRetries: maxRetries,
					Reason:     "context_limit",
					Error:      err.Error(),
				},
			)
			logger.WarnCF(
				"agent",
				"Context window error detected, attempting compression",
				map[string]any{
					"error": err.Error(),
					"retry": retry,
				},
			)

			if retry == 0 && !constants.IsInternalChannel(ts.channel) {
				al.bus.PublishOutbound(ctx, outboundMessageForTurn(
					ts,
					"Context window exceeded. Compressing history and retrying...",
				))
			}

			if compactErr := p.ContextManager.Compact(ctx, &CompactRequest{
				SessionKey: ts.sessionKey,
				Reason:     ContextCompressReasonRetry,
				Budget:     ts.agent.ContextWindow,
			}); compactErr != nil {
				logger.WarnCF("agent", "Context overflow compact failed", map[string]any{
					"session_key": ts.sessionKey,
					"error":       compactErr.Error(),
				})
			}
			ts.refreshRestorePointFromSession(ts.agent)
			if asmResp, asmErr := p.ContextManager.Assemble(ctx, &AssembleRequest{
				SessionKey: ts.sessionKey,
				Budget:     ts.agent.ContextWindow,
				MaxTokens:  ts.agent.MaxTokens,
			}); asmErr == nil && asmResp != nil {
				exec.history = asmResp.History
				exec.summary = asmResp.Summary
			}
			contextualSkills := ts.activeSkills
			if ts.agent.ContextBuilder != nil {
				contextualSkills = ts.agent.ContextBuilder.ResolveActiveSkillsForContext(ts.activeSkills)
			}
			ts.recordSkillContextSnapshot(skillContextTriggerContextRetryRebuild, contextualSkills)
			stableHistory, protectedTurnTail := splitHistoryForActiveTurn(
				exec.history,
				ts.persistedMessagesSnapshot(),
			)
			buildMessages := func(trimmedHistory []providers.Message) []providers.Message {
				fullHistory := append(append([]providers.Message(nil), trimmedHistory...), protectedTurnTail...)
				rebuildPromptReq := promptBuildRequestForTurn(ts, fullHistory, exec.summary, "", nil, p.Cfg)
				rebuildPromptReq.ActiveSkills = append([]string(nil), contextualSkills...)
				// Keep the turn context message before this turn's own
				// messages, where it sat on the turn's first call.
				rebuildPromptReq.CurrentTurnHistory = len(protectedTurnTail)
				rebuilt := ts.agent.ContextBuilder.BuildMessagesFromPrompt(rebuildPromptReq)
				return resolveMediaRefs(
					rebuilt,
					p.MediaStore,
					maxMediaSize,
					len(rebuilt)-len(protectedTurnTail),
					ts.mediaTurn(),
				)
			}
			originalHistoryCount := len(exec.history)
			var fit bool
			var trimmedStableHistory []providers.Message
			trimmedStableHistory, exec.callMessages, fit = trimHistoryToFitContextWindow(
				stableHistory,
				func(trimmedHistory []providers.Message) []providers.Message {
					rebuilt := buildMessages(trimmedHistory)
					if exec.gracefulTerminal {
						return append(append([]providers.Message(nil), rebuilt...), ts.interruptHintMessage())
					}
					return rebuilt
				},
				ts.agent.ContextWindow,
				exec.providerToolDefs,
				ts.agent.MaxTokens,
			)
			exec.history = append(trimmedStableHistory, protectedTurnTail...)
			exec.messages = buildMessages(trimmedStableHistory)
			exec.currentTurnStart = len(exec.messages) - len(protectedTurnTail)
			if exec.gracefulTerminal {
				msgs := append([]providers.Message(nil), exec.messages...)
				exec.callMessages = append(msgs, ts.interruptHintMessage())
			}
			if dropped := originalHistoryCount - len(exec.history); dropped > 0 {
				logger.WarnCF("agent", "Trimmed rebuilt history after context retry compaction", map[string]any{
					"session_key":     ts.sessionKey,
					"retry":           retry,
					"dropped_msgs":    dropped,
					"remaining_msgs":  len(exec.history),
					"context_window":  ts.agent.ContextWindow,
					"max_tokens":      ts.agent.MaxTokens,
					"still_overlimit": !fit,
				})
			} else if !fit {
				logger.WarnCF("agent", "Context still exceeds budget after retry compaction rebuild", map[string]any{
					"session_key":         ts.sessionKey,
					"retry":               retry,
					"history_msgs":        len(exec.history),
					"protected_turn_msgs": len(protectedTurnTail),
					"context_window":      ts.agent.ContextWindow,
					"max_tokens":          ts.agent.MaxTokens,
				})
			}
			if !fit {
				err = fmt.Errorf(
					"context window still exceeded after retry compaction; refusing to drop active turn messages: %w",
					err,
				)
				break
			}
			continue
		}
		break
	}

	if err != nil {
		al.emitEvent(
			runtimeevents.KindAgentError,
			ts.eventMeta("runTurn", "turn.error"),
			ErrorPayload{
				Stage:   "llm",
				Message: err.Error(),
			},
		)
		logger.ErrorCF("agent", "LLM call failed",
			map[string]any{
				"agent_id":  ts.agent.ID,
				"iteration": iteration,
				"model":     exec.llmModel,
				"error":     err.Error(),
			})
		return ControlBreak, fmt.Errorf("LLM call failed after retries: %w", err)
	}

	// Each request the provider made before the final one (a native-media
	// call's video read rounds) is reported on its own, so its usage is
	// recorded and priced per request. These calls are observe-only: the
	// rounds are already spent, and a hook's decision applies to the final
	// response below.
	if p.Hooks != nil && exec.response != nil {
		for i := range exec.response.EarlierRequestUsage {
			usage := exec.response.EarlierRequestUsage[i]
			_, _ = p.Hooks.AfterLLM(turnCtx, &LLMHookResponse{
				Meta:     ts.eventMeta("runTurn", "turn.llm.response"),
				Context:  cloneTurnContext(ts.turnCtx),
				Model:    exec.llmModel,
				Response: &providers.LLMResponse{FinishReason: "video_read", Usage: &usage},
			})
		}
	}

	// AfterLLM hook
	if p.Hooks != nil {
		llmResp, decision := p.Hooks.AfterLLM(turnCtx, &LLMHookResponse{
			Meta:     ts.eventMeta("runTurn", "turn.llm.response"),
			Context:  cloneTurnContext(ts.turnCtx),
			Model:    exec.llmModel,
			Response: exec.response,
		})
		switch decision.normalizedAction() {
		case HookActionContinue, HookActionModify:
			if llmResp != nil && llmResp.Response != nil {
				exec.response = llmResp.Response
			}
		case HookActionAbortTurn:
			cancelConfiguredStreamingLLM(turnCtx, exec)
			exec.abortedByHook = true
			return ControlBreak, nil
		case HookActionHardAbort:
			cancelConfiguredStreamingLLM(turnCtx, exec)
			_ = ts.requestHardAbort()
			exec.abortedByHardAbort = true
			return ControlBreak, nil
		}
	}

	// Save finishReason and usage on the turn state. Use ts directly (the
	// authoritative turn state for this call) rather than a context lookup:
	// the raw ctx passed to CallLLM is not seeded with turnState (only turnCtx
	// is), so turnStateFromContext(ctx) returns nil here and silently dropped
	// both the finish reason and the per-turn token usage. ts is also exactly
	// what the streaming publisher reads via GetLastUsage at finalize.
	if ts != nil {
		ts.SetLastFinishReason(exec.response.FinishReason)
		if exec.response.Usage != nil {
			ts.SetLastUsage(exec.response.Usage)
		}
	}

	if exec.suppressReasoning {
		exec.response.Reasoning = ""
		exec.response.ReasoningContent = ""
		exec.response.ReasoningDetails = nil
	}
	reasoningContent := responseReasoningContent(exec.response)
	shouldPublishPicoToolCallInterim := ts.channel == "pico" && len(exec.response.ToolCalls) > 0
	if shouldPublishPicoToolCallInterim {
		// Pico tool-call turns publish their reasoning/content/tool summary as a
		// structured sequence after the tool-call payload is normalized below.
	} else if ts.channel == "pico" {
		if exec.streamingPublisher != nil && exec.streamingPublisher.ReasoningPublished() {
			if err := exec.streamingPublisher.FinalizeReasoning(turnCtx, reasoningContent); err != nil {
				logger.WarnCF("agent", "Failed to finalize streamed pico reasoning", map[string]any{
					"channel": ts.channel,
					"chat_id": ts.chatID,
					"error":   err.Error(),
				})
			}
		} else {
			// Publish pico thoughts before the turn context is canceled at return time.
			// The async variant can race with turn teardown and intermittently drop the
			// thought message in CI even though the LLM produced reasoning content.
			al.publishPicoReasoning(turnCtx, reasoningContent, ts.chatID, ts.sessionKey, exec.llmModelName)
		}
	} else {
		go al.handleReasoning(
			turnCtx,
			reasoningContent,
			ts.channel,
			al.targetReasoningChannelID(ts.channel),
		)
	}
	al.emitEvent(
		runtimeevents.KindAgentLLMResponse,
		ts.eventMeta("runTurn", "turn.llm.response"),
		LLMResponsePayload{
			ContentLen:   len(exec.response.Content),
			ToolCalls:    len(exec.response.ToolCalls),
			HasReasoning: exec.response.Reasoning != "" || exec.response.ReasoningContent != "",
		},
	)

	llmResponseFields := map[string]any{
		"agent_id":       ts.agent.ID,
		"iteration":      iteration,
		"content_chars":  len(exec.response.Content),
		"tool_calls":     len(exec.response.ToolCalls),
		"reasoning":      exec.response.Reasoning,
		"target_channel": al.targetReasoningChannelID(ts.channel),
		"channel":        ts.channel,
	}
	if exec.response.Usage != nil {
		llmResponseFields["prompt_tokens"] = exec.response.Usage.PromptTokens
		llmResponseFields["completion_tokens"] = exec.response.Usage.CompletionTokens
		llmResponseFields["total_tokens"] = exec.response.Usage.TotalTokens
	}
	logger.DebugCF("agent", "LLM response", llmResponseFields)

	// No-tool-call path: steering check and direct response
	if len(exec.response.ToolCalls) == 0 || exec.gracefulTerminal {
		responseContent := exec.response.Content
		if responseContent == "" {
			switch {
			case exec.response.FinishReason == "refusal":
				// Report the decline honestly instead of the generic empty-response
				// default (which reads as a provider/token error).
				responseContent = refusalResponse
			case exec.response.ReasoningContent != "" && ts.channel != "pico":
				responseContent = exec.response.ReasoningContent
			}
		}
		if steerMsgs := al.dequeueSteeringMessagesForScope(ts.sessionKey); len(steerMsgs) > 0 {
			cancelConfiguredStreamingLLM(turnCtx, exec)
			logger.InfoCF("agent", "Steering arrived after direct LLM response; continuing turn",
				map[string]any{
					"agent_id":       ts.agent.ID,
					"iteration":      iteration,
					"steering_count": len(steerMsgs),
				})
			exec.pendingMessages = append(exec.pendingMessages, steerMsgs...)
			return ControlContinue, nil
		}

		exec.finalContent = responseContent
		logger.InfoCF("agent", "LLM response without tool calls (direct answer)",
			map[string]any{
				"agent_id":      ts.agent.ID,
				"iteration":     iteration,
				"content_chars": len(exec.finalContent),
			})
		return ControlBreak, nil
	}
	cancelConfiguredStreamingLLM(turnCtx, exec)

	// Tool-call path: normalize and prepare for tool execution
	exec.normalizedToolCalls = make([]providers.ToolCall, 0, len(exec.response.ToolCalls))
	for _, tc := range exec.response.ToolCalls {
		exec.normalizedToolCalls = append(exec.normalizedToolCalls, providers.NormalizeToolCall(tc))
	}

	toolNames := make([]string, 0, len(exec.normalizedToolCalls))
	for _, tc := range exec.normalizedToolCalls {
		toolNames = append(toolNames, tc.Name)
	}
	logger.InfoCF("agent", "LLM requested tool calls",
		map[string]any{
			"agent_id":  ts.agent.ID,
			"tools":     toolNames,
			"count":     len(exec.normalizedToolCalls),
			"iteration": iteration,
		})

	exec.allResponsesHandled = len(exec.normalizedToolCalls) > 0
	assistantMsg := providers.Message{
		Role:             "assistant",
		Content:          exec.response.Content,
		ModelName:        exec.llmModelName,
		ReasoningContent: reasoningContent,
		Phase:            exec.response.Phase,
		// Replayed on this turn's next calls (Responses API, store=false);
		// in memory only, never persisted.
		ReasoningItems: exec.response.ReasoningItems,
	}
	for _, tc := range exec.normalizedToolCalls {
		argumentsJSON, _ := json.Marshal(tc.Arguments)
		toolFeedbackExplanation := toolFeedbackExplanationForToolCall(
			exec.response,
			tc,
			exec.messages,
		)
		extraContent := tc.ExtraContent
		if strings.TrimSpace(toolFeedbackExplanation) != "" {
			if extraContent == nil {
				extraContent = &providers.ExtraContent{}
			}
			extraContent.ToolFeedbackExplanation = toolFeedbackExplanation
		}
		thoughtSignature := ""
		if tc.Function != nil {
			thoughtSignature = tc.Function.ThoughtSignature
		}
		assistantMsg.ToolCalls = append(assistantMsg.ToolCalls, providers.ToolCall{
			ID:   tc.ID,
			Type: "function",
			Name: tc.Name,
			Function: &providers.FunctionCall{
				Name:             tc.Name,
				Arguments:        string(argumentsJSON),
				ThoughtSignature: thoughtSignature,
			},
			ExtraContent:     extraContent,
			ThoughtSignature: thoughtSignature,
		})
	}
	exec.messages = append(exec.messages, assistantMsg)
	if !ts.opts.NoHistory {
		ts.agent.Sessions.AddFullMessage(ts.sessionKey, assistantMsg)
		ts.recordPersistedMessage(assistantMsg)
		ts.ingestMessage(turnCtx, al, assistantMsg)
	}
	if shouldPublishPicoToolCallInterim {
		al.publishPicoToolCallInterim(
			turnCtx,
			ts,
			exec.llmModelName,
			reasoningContent,
			exec.response.Content,
			assistantMsg.ToolCalls,
		)
	}

	return ControlToolLoop, nil
}

func (p *Pipeline) applyBeforeLLMModelRewrite(ts *turnState, exec *turnExecution, fallbacks []string) {
	if p == nil || ts == nil || ts.agent == nil || exec == nil {
		return
	}
	rawModel := strings.TrimSpace(exec.llmModel)
	if rawModel == "" {
		return
	}

	defaultProvider := "openai"
	if p.Cfg != nil {
		if provider := strings.TrimSpace(p.Cfg.Agents.Defaults.Provider); provider != "" {
			defaultProvider = provider
		}
	}
	defaultProvider = effectiveDefaultProvider(defaultProvider)
	candidates := resolveModelCandidates(p.Cfg, defaultProvider, rawModel, fallbacks)
	exec.activeCandidates = candidates
	exec.activeModel = resolvedCandidateModel(candidates, rawModel)
	exec.llmModel = exec.activeModel
	exec.activeModelConfig = resolveActiveModelConfig(p.Cfg, ts.agent.Workspace, candidates, rawModel, defaultProvider)
}

func providerForFallbackCandidate(
	agent *AgentInstance,
	activeProvider providers.LLMProvider,
	activeCandidates []providers.FallbackCandidate,
	provider string,
	model string,
) (providers.LLMProvider, error) {
	if agent != nil {
		if cp, ok := agent.CandidateProviders[providers.ModelKey(provider, model)]; ok && cp != nil {
			return cp, nil
		}
	}
	if activeProvider == nil {
		return nil, fmt.Errorf("fallback model %q has no active provider", model)
	}
	return activeProvider, nil
}

func transientLLMRetryReason(err error) (string, bool) {
	if err == nil {
		return "", false
	}

	if failErr := providers.ClassifyError(err, "", ""); failErr != nil {
		switch failErr.Reason {
		case providers.FailoverTimeout:
			if failErr.Status >= 500 {
				return "server_error", true
			}
			return "timeout", true
		case providers.FailoverNetwork:
			return "network", true
		case providers.FailoverRateLimit, providers.FailoverOverloaded:
			return "rate_limit", true
		}
	}

	errMsg := strings.ToLower(err.Error())
	if errors.Is(err, context.DeadlineExceeded) ||
		strings.Contains(errMsg, "deadline exceeded") ||
		strings.Contains(errMsg, "client.timeout") ||
		strings.Contains(errMsg, "timed out") ||
		strings.Contains(errMsg, "timeout exceeded") {
		return "timeout", true
	}

	if strings.Contains(errMsg, "connection reset") ||
		strings.Contains(errMsg, "connection refused") ||
		strings.Contains(errMsg, "broken pipe") ||
		strings.Contains(errMsg, "no such host") ||
		strings.Contains(errMsg, "network is unreachable") ||
		strings.Contains(errMsg, "read tcp") ||
		strings.Contains(errMsg, "write tcp") ||
		strings.Contains(errMsg, "eof") {
		return "network", true
	}

	return "", false
}
