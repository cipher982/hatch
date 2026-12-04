package provider

import (
	"fmt"
	"strings"
)

const DefaultReasoningEffort = "medium"

// Zeta's Bedrock access: the AWS SSO profile and region every Bedrock run uses.
const (
	BedrockAWSProfile = "zh-ml-mlengineer"
	BedrockAWSRegion  = "us-east-1"
)

// isBedrockOpenAIModel reports whether a Bedrock model id carries an OpenAI
// model (amazon-bedrock/global.openai.gpt-6.1-terra). Those keep OpenAI
// reasoning semantics instead of the Claude cost profile.
func isBedrockOpenAIModel(model string) bool {
	return strings.HasPrefix(model, "amazon-bedrock/") && strings.Contains(model, "openai.")
}

// Claude Code offers low through max; Hatch defaults to medium, like every
// other model that offers it.
const defaultClaudeReasoningEffort = "medium"

var claudeEffortList = []string{"low", "medium", "high", "xhigh", "max"}

var reasoningEfforts = map[string]bool{
	"none":   true,
	"low":    true,
	"medium": true,
	"high":   true,
	"xhigh":  true,
	"max":    true,
}

var claudeReasoningEfforts = map[string]bool{
	"low":    true,
	"medium": true,
	"high":   true,
	"xhigh":  true,
	"max":    true,
}

// ReasoningPolicy is the resolved, visible policy for one run. Source keeps a
// default from being indistinguishable from an explicit user choice, while
// Support makes unsupported providers explicit instead of silently inheriting
// a provider or session default.
type ReasoningPolicy struct {
	Effort  string `json:"effort"`
	Source  string `json:"source"`
	Support string `json:"support"`
}

func IsValidReasoningEffort(value string) bool {
	return reasoningEfforts[value]
}

// ResolveReasoning applies Hatch's policy before a provider process or HTTP
// request is created. Known OpenAI model variants are checked here because
// Pi's --thinking levels are provider-specific rather than a universal
// reasoning API.
func ResolveReasoning(backend, model, requested string) (ReasoningPolicy, error) {
	if requested != "" && !IsValidReasoningEffort(requested) {
		return ReasoningPolicy{}, fmt.Errorf("invalid reasoning effort %q", requested)
	}

	switch backend {
	case "claude":
		return resolveClaudeReasoning(requested)
	case "codex":
		if model == "" {
			// Raw -b codex with no model: codex runs its own default model,
			// which takes every effort but none.
			return resolveDeclaredReasoning("codex's default model", requested, []string{"low", "medium", "high", "xhigh", "max"})
		}
		return resolveOpenAIReasoning(model, requested)
	case "pi", "omp":
		return resolvePiReasoning(backend, model, requested)
	case "cursor":
		if requested != "" {
			return ReasoningPolicy{}, fmt.Errorf("--reasoning-effort is unsupported for %s", backend)
		}
		return ReasoningPolicy{Source: "unsupported", Support: "unsupported"}, nil
	case "antigravity":
		if requested != "" {
			return ReasoningPolicy{}, fmt.Errorf("--reasoning-effort is unsupported for antigravity: the model id carries the tier (e.g. gemini-4-neon-high, gemini-4-carbon-medium, gemini-4-hydrogen-low)")
		}
		return ReasoningPolicy{Source: "unsupported", Support: "unsupported"}, nil
	default:
		if requested != "" {
			return ReasoningPolicy{}, fmt.Errorf("--reasoning-effort is unsupported for backend %q", backend)
		}
		return ReasoningPolicy{Source: "unsupported", Support: "unsupported"}, nil
	}
}

func resolvePiReasoning(backend, model, requested string) (ReasoningPolicy, error) {
	if model == "" {
		return ReasoningPolicy{}, fmt.Errorf("%s backend requires an explicit model", backend)
	}
	if efforts, declared := modelEfforts[model]; declared {
		return resolveDeclaredReasoning(model, requested, efforts)
	}
	if isBedrockOpenAIModel(model) || strings.HasPrefix(model, "openai/") {
		return resolveOpenAIReasoning(model, requested)
	}
	if strings.HasPrefix(model, "google-antigravity/") || strings.HasPrefix(model, "google/") {
		effort, source := requested, "explicit"
		if effort == "" {
			effort, source = DefaultReasoningEffort, "default"
		}
		return ReasoningPolicy{Effort: effort, Source: source, Support: "native"}, nil
	}
	if requested == "" {
		return ReasoningPolicy{Source: "unsupported", Support: "unsupported"}, nil
	}
	return ReasoningPolicy{Effort: requested, Source: "explicit", Support: "unknown"}, nil
}

func resolveClaudeReasoning(requested string) (ReasoningPolicy, error) {
	if requested != "" && !claudeReasoningEfforts[requested] {
		return ReasoningPolicy{}, fmt.Errorf("reasoning effort %q is not supported by Claude Code; supported values: low, medium, high, xhigh, max", requested)
	}
	effort, source := requested, "explicit"
	if effort == "" {
		effort, source = defaultClaudeReasoningEffort, "default"
	}
	return ReasoningPolicy{Effort: effort, Source: source, Support: "native"}, nil
}

// resolveOpenAIReasoning applies the effort table to an OpenAI model under any
// prefix (openai/gpt-6.2-sol, amazon-bedrock/global.openai.gpt-6.2-sol). An
// OpenAI model Hatch does not list must name its effort: Hatch will not guess
// the levels of an unverified model.
func resolveOpenAIReasoning(model, requested string) (ReasoningPolicy, error) {
	name := model
	for _, prefix := range []string{"openai/", "openai."} {
		if index := strings.LastIndex(name, prefix); index >= 0 {
			name = name[index+len(prefix):]
		}
	}
	if efforts, declared := modelEfforts[name]; declared {
		return resolveDeclaredReasoning(model, requested, efforts)
	}
	if requested == "" {
		return ReasoningPolicy{}, fmt.Errorf("model %q has no verified reasoning levels; pass --reasoning-effort explicitly", model)
	}
	return ReasoningPolicy{Effort: requested, Source: "explicit", Support: "unknown"}, nil
}
