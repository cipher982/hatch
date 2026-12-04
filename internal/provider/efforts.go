package provider

import (
	"fmt"
	"strings"
)

// effortOrder is every reasoning effort Hatch accepts, lowest first.
var effortOrder = []string{"none", "low", "medium", "high", "xhigh", "max"}

// piThinkingKeys is every key of a Pi thinkingLevelMap. Hatch writes all of
// them, because Pi merges a models.json map into its own catalog entry key by
// key: a key Hatch leaves out would fall back to whatever Pi's catalog says.
var piThinkingKeys = []string{"off", "minimal", "low", "medium", "high", "xhigh", "max"}

// piModelEfforts lists, for every model Hatch surfaces through Pi or Oh My Pi,
// the reasoning efforts the provider accepts. Hatch writes the matching
// thinkingLevelMap into each run's models.json and refuses any other effort.
// This matters because Pi never refuses a level: it rounds a level the model
// lacks up to the next one it has (Pi 0.85.1 clampThinkingLevel), so
// DeepSeek asked for "medium" ran at "high" and "none" still thought at "low".
//
// A model missing here gets no default from Hatch, so Pi would fall back to
// the user's defaultThinkingLevel; TestEverySurfacedPiModelDeclaresEfforts
// keeps that from happening to a surfaced alias.
var piModelEfforts = map[string][]string{
	// Personal OpenAI account (hatch codex). Astra and Sol refuse "none";
	// GPT-5.x has no "max".
	"openai/gpt-6.2-astra": {"low", "medium", "high", "xhigh", "max"},
	"openai/gpt-6.2-sol":   {"low", "medium", "high", "xhigh", "max"},
	"openai/gpt-6.1-sol":   {"low", "medium", "high", "xhigh", "max"},
	"openai/gpt-6.1-terra": {"none", "low", "medium", "high", "xhigh", "max"},
	"openai/gpt-6-luna":    {"none", "low", "medium", "high", "xhigh", "max"},
	"openai/gpt-5.4-nano":  {"none", "low", "medium", "high", "xhigh"},
	"openai/gpt-5.4-mini":  {"none", "low", "medium", "high", "xhigh"},
	"openai/gpt-5.5":       {"none", "low", "medium", "high", "xhigh"},

	// Zeta Bedrock. Claude takes the efforts Claude Code takes; Fable always
	// thinks.
	"amazon-bedrock/global.anthropic.claude-opus-5-5":   {"low", "medium", "high", "xhigh", "max"},
	"amazon-bedrock/global.anthropic.claude-sonnet-5-5": {"low", "medium", "high", "xhigh", "max"},
	"amazon-bedrock/global.anthropic.claude-fable-5-2":  {"low", "medium", "high", "xhigh", "max"},
	"amazon-bedrock/global.openai.gpt-6.2-astra":        {"low", "medium", "high", "xhigh", "max"},
	"amazon-bedrock/global.openai.gpt-6.2-sol":          {"low", "medium", "high", "xhigh", "max"},
	"amazon-bedrock/global.openai.gpt-6.1-sol":          {"low", "medium", "high", "xhigh", "max"},
	"amazon-bedrock/global.openai.gpt-6.1-terra":        {"none", "low", "medium", "high", "xhigh", "max"},
	"amazon-bedrock/global.openai.gpt-6-luna":           {"none", "low", "medium", "high", "xhigh", "max"},

	// DeepSeek V4.1 Flash and GLM 5.3 Flash offer three levels. Only
	// OpenRouter's DeepSeek lets reasoning be turned off.
	"opencode-go/deepseek-v4.1-flash":              {"low", "high", "max"},
	"openrouter/deepseek/deepseek-v4.1-flash-1017": {"none", "low", "high", "max"},
	"openrouter/z-ai/glm-5.3-flash":                {"low", "high", "max"},
}

// piThinkingLevelMap is the full Pi thinkingLevelMap for a declared model:
// each accepted effort maps to the value sent to the provider ("none" goes out
// as Pi's "off" level, sent as "none"), and every other level is null, which
// Pi treats as not offered.
func piThinkingLevelMap(model string) map[string]any {
	efforts, ok := piModelEfforts[model]
	if !ok {
		return nil
	}
	accepted := map[string]bool{}
	for _, effort := range efforts {
		accepted[effort] = true
	}
	levels := make(map[string]any, len(piThinkingKeys))
	for _, key := range piThinkingKeys {
		levels[key] = nil
	}
	if accepted["none"] {
		levels["off"] = "none"
	}
	for _, effort := range effortOrder[1:] {
		if accepted[effort] {
			levels[effort] = effort
		}
	}
	return levels
}

// defaultEffort is medium, or high when the model has no medium, or the
// model's lowest level when it has neither.
func defaultEffort(efforts []string) string {
	for _, preferred := range []string{"medium", "high"} {
		for _, effort := range efforts {
			if effort == preferred {
				return preferred
			}
		}
	}
	if len(efforts) > 0 {
		return efforts[0]
	}
	return ""
}

// resolveDeclaredReasoning applies a model's declared effort list: the default
// when none was asked for, the requested effort when the model has it, and an
// error naming the choices otherwise.
func resolveDeclaredReasoning(model, requested string, efforts []string) (ReasoningPolicy, error) {
	if requested == "" {
		return ReasoningPolicy{Effort: defaultEffort(efforts), Source: "default", Support: "native"}, nil
	}
	for _, effort := range efforts {
		if effort == requested {
			return ReasoningPolicy{Effort: requested, Source: "explicit", Support: "native"}, nil
		}
	}
	return ReasoningPolicy{}, fmt.Errorf("reasoning effort %q is not offered by %s; choose %s", requested, model, strings.Join(efforts, ", "))
}

// ModelEfforts reports the reasoning efforts a surfaced model accepts and the
// one Hatch uses when the caller names none. Empty when the model has no
// effort setting (Cursor, and Antigravity, whose model id carries the tier).
func ModelEfforts(backend, model string) (efforts []string, def string) {
	switch backend {
	case "claude":
		efforts = claudeEffortList
	case "pi", "omp":
		efforts = piModelEfforts[model]
	}
	return efforts, defaultEffort(efforts)
}
