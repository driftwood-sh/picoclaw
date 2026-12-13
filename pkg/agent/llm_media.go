package agent

import (
	"fmt"
	"path/filepath"
	"regexp"
	"slices"
	"strings"

	"github.com/sipeed/picoclaw/pkg/config"
	"github.com/sipeed/picoclaw/pkg/logger"
	"github.com/sipeed/picoclaw/pkg/providers"
	"github.com/sipeed/picoclaw/pkg/providers/nativemedia"
)

var resolvedImagePathTagRegex = regexp.MustCompile(`\[image:[^\s\]][^\]]*\]`)

func messagesContainMedia(messages []providers.Message) bool {
	for _, msg := range messages {
		for _, ref := range msg.Media {
			if strings.TrimSpace(ref) != "" {
				return true
			}
		}
	}
	return false
}

func stripMessageMedia(messages []providers.Message) []providers.Message {
	if !messagesContainMedia(messages) {
		return messages
	}
	stripped := make([]providers.Message, len(messages))
	for i, msg := range messages {
		stripped[i] = msg
		stripped[i].Media = nil
	}
	return stripped
}

func isVisionUnsupportedError(err error) bool {
	if err == nil {
		return false
	}
	msg := strings.ToLower(err.Error())

	// OpenRouter (and OpenAI-compatible) style.
	if strings.Contains(msg, "no endpoints found that support image input") {
		return true
	}

	// Common provider variants.
	if strings.Contains(msg, "does not support image input") ||
		strings.Contains(msg, "does not support image inputs") ||
		strings.Contains(msg, "does not support images") ||
		strings.Contains(msg, "image input is not supported") ||
		strings.Contains(msg, "images are not supported") ||
		strings.Contains(msg, "does not support vision") ||
		strings.Contains(msg, "unsupported content type: image_url") {
		return true
	}

	// Some providers return a generic "invalid" message that still mentions image_url.
	if strings.Contains(msg, "image_url") && strings.Contains(msg, "invalid") {
		return true
	}

	// DeepSeek and other strict providers reject the image_url field at the
	// JSON schema level with an "unknown variant" error rather than a semantic
	// "not supported" message.
	if strings.Contains(msg, "unknown variant") && strings.Contains(msg, "image_url") {
		return true
	}

	return false
}

func visionUnsupportedModelError(modelName string, imageModelConfigured bool) error {
	modelName = strings.TrimSpace(modelName)
	if imageModelConfigured {
		if modelName != "" {
			return fmt.Errorf(
				"selected vision model %q does not support image input; update agents.defaults.image_model to a multimodal model",
				modelName,
			)
		}
		return fmt.Errorf(
			"selected vision model does not support image input; update agents.defaults.image_model to a multimodal model",
		)
	}
	if modelName != "" {
		return fmt.Errorf(
			"active model %q does not support image input; configure agents.defaults.image_model with a multimodal model",
			modelName,
		)
	}
	return fmt.Errorf(
		"the active model does not support image input; configure agents.defaults.image_model with a multimodal model",
	)
}

func sameCandidateSet(a, b []providers.FallbackCandidate) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i].StableKey() != b[i].StableKey() {
			return false
		}
	}
	return true
}

// messagesContainCurrentTurnImageMedia reports whether messages carry media
// other than native video or audio: images, or image path tags.
func messagesContainCurrentTurnImageMedia(messages []providers.Message) bool {
	for _, msg := range messages {
		for _, ref := range msg.Media {
			if !nativemedia.IsLocalRef(ref) {
				return true
			}
		}
		if resolvedImagePathTagRegex.MatchString(msg.Content) {
			return true
		}
	}
	return false
}

// providerSupportsNativeMedia reports whether a provider can give a model
// video and audio natively.
func providerSupportsNativeMedia(provider providers.LLMProvider) bool {
	nm, ok := provider.(providers.NativeMediaCapable)
	return ok && nm.SupportsNativeMedia()
}

// nativeMediaForCall is what one call's model takes natively: its model
// entry's native_media, when its provider can send it.
func nativeMediaForCall(cfg *config.ModelConfig, provider providers.LLMProvider) nativemedia.Kinds {
	if cfg == nil || len(cfg.NativeMedia) == 0 || !providerSupportsNativeMedia(provider) {
		return nativemedia.Kinds{}
	}
	kinds, err := nativemedia.ParseKinds(cfg.NativeMedia)
	if err != nil {
		return nativemedia.Kinds{}
	}
	return kinds
}

// applyNativeMediaOption tells the provider what the call's model takes
// natively and the agent's context window (its video reads are budgeted to
// stay under it), and nothing to a model that takes no native media.
func applyNativeMediaOption(opts map[string]any, kinds nativemedia.Kinds, contextWindow int) {
	if kinds.Any() {
		opts[nativemedia.OptionKey] = kinds.List()
		if contextWindow > 0 {
			opts[nativemedia.ContextWindowOption] = contextWindow
		}
		return
	}
	delete(opts, nativemedia.OptionKey)
	delete(opts, nativemedia.ContextWindowOption)
}

// messagesForNativeMedia returns messages for one call's model: native media
// it does not take (a fallback, a light or image model) become a note in the
// message that carried them, so the model knows what it was not shown.
// Messages without native media are returned as they are.
func messagesForNativeMedia(
	messages []providers.Message,
	kinds nativemedia.Kinds,
	modelName string,
) []providers.Message {
	var out []providers.Message
	for i, msg := range messages {
		var kept []string
		var notes []string
		changed := false
		for _, ref := range msg.Media {
			local, ok := nativemedia.ParseLocalRef(ref)
			if !ok || kinds.Has(local.Kind) {
				kept = append(kept, ref)
				continue
			}
			changed = true
			notes = append(notes, fmt.Sprintf(
				"[%s %s is not shown: the model answering now (%s) cannot take %s input]",
				local.Kind, filepath.Base(local.Path), modelName, local.Kind))
		}
		if !changed {
			continue
		}
		if out == nil {
			out = append([]providers.Message(nil), messages...)
		}
		msg.Media = kept
		msg.Content = strings.TrimSpace(msg.Content + "\n" + strings.Join(notes, "\n"))
		out[i] = msg
	}
	if out == nil {
		return messages
	}
	return out
}

// A native model sees one combined tool when opted in. Keep load_image
// available to image-only fallback models and leave the registry unchanged.
func toolsForNativeMedia(tools []providers.ToolDefinition, kinds nativemedia.Kinds) []providers.ToolDefinition {
	look := kinds.Any() && slices.ContainsFunc(tools, func(t providers.ToolDefinition) bool {
		return t.Function.Name == "look"
	})
	if kinds.Any() && !look {
		return tools
	}
	return slices.DeleteFunc(slices.Clone(tools), func(t providers.ToolDefinition) bool {
		switch t.Function.Name {
		case "load_media":
			return true
		case "look":
			return !look
		case "load_image":
			return look
		}
		return false
	})
}

func messagesContainCurrentTurnMediaTurn(messages []providers.Message) bool {
	for _, msg := range messages {
		if len(msg.Media) > 0 {
			return true
		}
		if resolvedImagePathTagRegex.MatchString(msg.Content) {
			return true
		}
	}
	return false
}

func (p *Pipeline) routeMediaTurn(ts *turnState, exec *turnExecution) error {
	if p == nil || ts == nil || ts.agent == nil || exec == nil {
		return nil
	}
	current := currentTurnMessages(exec.callMessages, exec.currentTurnStart)
	if !messagesContainCurrentTurnMediaTurn(current) {
		return nil
	}

	var targetCandidates []providers.FallbackCandidate
	var targetModelName string
	var routeReason string

	switch {
	// Native video or audio stays on the agent's own model, which takes it:
	// the image model is for images.
	case len(ts.agent.ImageCandidates) > 0 && messagesContainCurrentTurnImageMedia(current):
		targetCandidates = append([]providers.FallbackCandidate(nil), ts.agent.ImageCandidates...)
		targetModelName = strings.TrimSpace(p.Cfg.Agents.Defaults.ImageModel)
		routeReason = "configured_image_model"
	case exec.usedLight && len(ts.agent.Candidates) > 0:
		targetCandidates = append([]providers.FallbackCandidate(nil), ts.agent.Candidates...)
		targetModelName = strings.TrimSpace(ts.agent.Model)
		routeReason = "bypass_light_model_for_media"
	default:
		return nil
	}

	if len(targetCandidates) == 0 {
		return nil
	}

	targetModel := resolvedCandidateModel(targetCandidates, targetModelName)
	targetProvider := exec.activeProvider
	firstCandidate := targetCandidates[0]
	if provider, err := providerForFallbackCandidate(
		ts.agent,
		ts.agent.Provider,
		targetCandidates,
		firstCandidate.Provider,
		firstCandidate.Model,
	); err != nil {
		return err
	} else if provider != nil {
		targetProvider = provider
	}

	resolvedModelName := resolvedCandidateModelName(targetCandidates, targetModelName)
	if sameCandidateSet(exec.activeCandidates, targetCandidates) &&
		exec.activeModel == targetModel &&
		exec.llmModelName == resolvedModelName {
		return nil
	}

	exec.activeCandidates = targetCandidates
	exec.activeModel = targetModel
	exec.activeProvider = targetProvider
	exec.activeModelConfig = resolveActiveModelConfig(
		p.Cfg,
		ts.agent.Workspace,
		targetCandidates,
		targetModel,
		p.Cfg.Agents.Defaults.Provider,
	)
	exec.llmModelName = resolvedModelName
	exec.usedLight = false

	logger.InfoCF("agent", "Media turn routing selected model", map[string]any{
		"agent_id":       ts.agent.ID,
		"reason":         routeReason,
		"model":          exec.activeModel,
		"model_name":     exec.llmModelName,
		"candidates":     len(exec.activeCandidates),
		"messages_count": len(exec.callMessages),
	})

	return nil
}
