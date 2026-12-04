package provider

import (
	"sort"
	"strings"
)

// CatalogEntry is one stable Hatch surface alias. It is intentionally local
// configuration, not a live provider listing: agents must only be taught
// aliases that Hatch can invoke.
type CatalogEntry struct {
	Surface string `json:"surface"`
	Alias   string `json:"alias"`
	Model   string `json:"model"`
	// Efforts lists the --reasoning-effort values the model accepts and
	// DefaultEffort the one Hatch uses when none is given. Both are empty for
	// a model without an effort setting (Cursor, Antigravity).
	Efforts       []string `json:"efforts,omitempty"`
	DefaultEffort string   `json:"default_effort,omitempty"`
}

// RoutingPolicy configures upstream provider preferences and fallbacks for models
// routed through aggregators (such as OpenRouter).
type RoutingPolicy struct {
	ProviderOrder  []string `json:"provider_order,omitempty"`
	AllowFallbacks bool     `json:"allow_fallbacks"`
}

// ModelSpec defines a single surfaced model, its canonical model identifier,
// backend harness, retired aliases, and routing constraints.
type ModelSpec struct {
	Surface    string         `json:"surface"`
	Alias      string         `json:"alias"`
	Model      string         `json:"model"`
	Backend    string         `json:"backend"`
	Deprecated []string       `json:"deprecated,omitempty"`
	Routing    *RoutingPolicy `json:"routing,omitempty"`
	// RoutingPrefix registers Routing under a model-family prefix instead of the
	// exact Model, so later dated snapshots (deepseek-v4.1-flash-1031) keep the
	// same upstream pin without a catalog edit.
	RoutingPrefix string `json:"routing_prefix,omitempty"`
	// NoShorthand keeps the alias reachable only through its surface
	// (`hatch bedrock opus`), so it cannot shadow another surface's bare alias
	// (`hatch opus`).
	NoShorthand bool `json:"no_shorthand,omitempty"`
	// PriorityEfforts lists the reasoning efforts that request the provider's
	// priority processing tier. Priority is billed above standard rates, so it
	// stays opt-in per model and effort instead of a blanket default.
	PriorityEfforts []string `json:"priority_efforts,omitempty"`
}

// ModelRegistry is the single source of truth for surfaced models in Hatch.
// Order defines the stable public model preference used for help and choices.
var ModelRegistry = []ModelSpec{
	// Codex: the personal OpenAI account (ChatGPT/Codex subscription or an OpenAI
	// API key). Explicit-only (`hatch codex <alias>`): bare OpenAI aliases
	// resolve to the Bedrock surface below, which is the Zeta route.
	// "max" was a GPT-5.5 compatibility alias; retired so `max` reads as an
	// error, not as a model, now that it is also an effort level.
	{Surface: "codex", Alias: "astra", Model: "openai/gpt-6.2-astra", Backend: "pi", NoShorthand: true, Deprecated: []string{"max"}},
	{Surface: "codex", Alias: "sol", Model: "openai/gpt-6.2-sol", Backend: "pi", NoShorthand: true},
	{Surface: "codex", Alias: "terra", Model: "openai/gpt-6.1-terra", Backend: "pi", NoShorthand: true},
	{Surface: "codex", Alias: "luna", Model: "openai/gpt-6-luna", Backend: "pi", NoShorthand: true, PriorityEfforts: []string{"xhigh"}},
	{Surface: "codex", Alias: "nano", Model: "openai/gpt-5.4-nano", Backend: "pi"},
	{Surface: "codex", Alias: "mini", Model: "openai/gpt-5.4-mini", Backend: "pi"},

	// Claude
	{Surface: "claude", Alias: "haiku", Model: "claude-haiku-5-5", Backend: "claude"},
	{Surface: "claude", Alias: "sonnet", Model: "claude-sonnet-5-5", Backend: "claude"},
	{Surface: "claude", Alias: "opus", Model: "claude-opus-5-5", Backend: "claude", Deprecated: []string{"opus-5"}},
	{Surface: "claude", Alias: "fable", Model: "claude-fable-5-2", Backend: "claude", Deprecated: []string{"fable-5", "fable-5.1"}},
	{Surface: "claude", Alias: "fable-5.2", Model: "claude-fable-5-2", Backend: "claude"},

	// Bedrock: Zeta work. Runs on the employer AWS account through Pi and hosts
	// both Anthropic Claude and OpenAI models. Bare OpenAI aliases resolve here;
	// personal work uses the claude/gemini surfaces. GPT-6.2 exists only as
	// Astra and Sol, so terra and luna stay on 6.1 and 6.
	{Surface: "bedrock", Alias: "opus", Model: "amazon-bedrock/global.anthropic.claude-opus-5-5", Backend: "pi", NoShorthand: true},
	{Surface: "bedrock", Alias: "sonnet", Model: "amazon-bedrock/global.anthropic.claude-sonnet-5-5", Backend: "pi", NoShorthand: true},
	// Fable runs on Oh My Pi: Pi (0.85.1 and 1.8.0) gets "data retention mode
	// 'default' is not available for this model" from Zeta's account for every
	// Fable 5.x request, while OMP's identical model id succeeds (2026-12-04).
	{Surface: "bedrock", Alias: "fable", Model: "amazon-bedrock/global.anthropic.claude-fable-5-2", Backend: "omp", NoShorthand: true},
	{Surface: "bedrock", Alias: "astra", Model: "amazon-bedrock/global.openai.gpt-6.2-astra", Backend: "pi"},
	{Surface: "bedrock", Alias: "sol", Model: "amazon-bedrock/global.openai.gpt-6.2-sol", Backend: "pi"},
	{Surface: "bedrock", Alias: "terra", Model: "amazon-bedrock/global.openai.gpt-6.1-terra", Backend: "pi"},
	{Surface: "bedrock", Alias: "luna", Model: "amazon-bedrock/global.openai.gpt-6-luna", Backend: "pi"},

	// Cursor: Zeta work. Runs on the Cursor subscription (cursor-agent login
	// drose@zetaglobal.com). gemini-4-carbon carries no bare shorthand so a
	// personal caller cannot silently bill the employer account.
	{Surface: "cursor", Alias: "grok", Model: "grok-4.7-high", Backend: "cursor"},
	{Surface: "cursor", Alias: "gemini-4-carbon", Model: "gemini-4-carbon-medium", Backend: "cursor", NoShorthand: true, Deprecated: []string{"gemini-4-argon"}},

	// Gemini: personal work. Runs on Google's Antigravity CLI (agy) with the
	// personal Google AI Ultra subscription; Zeta Gemini work uses the
	// explicit `hatch cursor gemini-4-carbon` route instead. Antigravity model
	// ids carry the reasoning tier (-low, -medium, -high, -xhigh), so each
	// surfaced alias pins the -medium tier.
	{Surface: "gemini", Alias: "neon", Model: "gemini-4-neon-medium", Backend: "antigravity"},
	{Surface: "gemini", Alias: "carbon", Model: "gemini-4-carbon-medium", Backend: "antigravity", Deprecated: []string{"argon"}},
	{Surface: "gemini", Alias: "hydrogen", Model: "gemini-4-hydrogen-medium", Backend: "antigravity"},

	// OpenCode Go: personal flat-rate plan. `hatch deepseek` lands here. The
	// workspace privacy region must be Global or DeepSeek calls are refused.
	{Surface: "opencode-go", Alias: "deepseek", Model: "opencode-go/deepseek-v4.1-flash", Backend: "pi"},

	// OpenRouter
	{
		Surface: "openrouter",
		Alias:   "deepseek",
		Model:   "openrouter/deepseek/deepseek-v4.1-flash-1017",
		Backend: "pi",
		// The bare `deepseek` shorthand belongs to the OpenCode Go surface
		// (flat-rate plan); OpenRouter stays reachable as an explicit fallback.
		NoShorthand: true,
		Deprecated:  []string{"deepseek-v4.1-flash", "deepseek-v4-flash", "deepseek-v4-pro"},
		// The September alias resolved to the 20260910 snapshot; 1017 is the
		// October 17 checkpoint. Pin the family so future snapshots inherit it.
		RoutingPrefix: "openrouter/deepseek/deepseek-v4.1-flash",
		Routing: &RoutingPolicy{
			ProviderOrder:  []string{"DeepSeek"},
			AllowFallbacks: false,
		},
	},
	{
		Surface: "openrouter",
		Alias:   "glm-5.3-flash",
		Model:   "openrouter/z-ai/glm-5.3-flash",
		Backend: "pi",
		Routing: &RoutingPolicy{
			ProviderOrder:  []string{"Modal", "Z.AI", "Novita", "Together", "Parasail", "DeepInfra"},
			AllowFallbacks: true,
		},
	},

	// Cursor
	{Surface: "cursor", Alias: "kimi-k3", Model: "kimi-k3", Backend: "cursor"},
}

// Surface model maps generated from ModelRegistry for backward compatibility.
var (
	BedrockSurfaceModels    = map[string]string{}
	ClaudeSurfaceModels     = map[string]string{}
	CodexSurfaceModels      = map[string]string{}
	CursorSurfaceModels     = map[string]string{}
	GeminiSurfaceModels     = map[string]string{}
	OpenRouterSurfaceModels = map[string]string{}
	OpenCodeGoSurfaceModels = map[string]string{}

	shorthandMap       = map[string]string{}
	deprecatedAliasMap = map[string]string{}
	surfaceBackendMap  = map[string]string{}
	aliasBackendMap    = map[string]string{}
	surfacedPairMap    = map[string]bool{}
	routingPolicyMap   = map[string]*RoutingPolicy{}
	priorityEffortMap  = map[string]map[string]bool{}
	routingPrefixes    = []string{}
)

func init() {
	for _, spec := range ModelRegistry {
		switch spec.Surface {
		case "bedrock":
			BedrockSurfaceModels[spec.Alias] = spec.Model
		case "claude":
			ClaudeSurfaceModels[spec.Alias] = spec.Model
		case "codex":
			CodexSurfaceModels[spec.Alias] = spec.Model
		case "cursor":
			CursorSurfaceModels[spec.Alias] = spec.Model
		case "gemini":
			GeminiSurfaceModels[spec.Alias] = spec.Model
		case "openrouter":
			OpenRouterSurfaceModels[spec.Alias] = spec.Model
		case "opencode-go":
			OpenCodeGoSurfaceModels[spec.Alias] = spec.Model
		}

		if !spec.NoShorthand {
			shorthandMap[spec.Alias] = spec.Surface
		}
		for _, dep := range spec.Deprecated {
			shorthandMap[dep] = spec.Surface
			deprecatedAliasMap[dep] = spec.Surface
		}
		if _, seen := surfaceBackendMap[spec.Surface]; !seen {
			surfaceBackendMap[spec.Surface] = spec.Backend
		}
		aliasBackendMap[spec.Surface+"."+spec.Alias] = spec.Backend
		for _, dep := range spec.Deprecated {
			aliasBackendMap[spec.Surface+"."+dep] = spec.Backend
		}
		surfacedPairMap[spec.Surface+"."+spec.Alias] = true

		if spec.Routing != nil {
			key := spec.Model
			if spec.RoutingPrefix != "" {
				key = spec.RoutingPrefix
			}
			routingPolicyMap[key] = spec.Routing
		}
		if len(spec.PriorityEfforts) > 0 {
			efforts := make(map[string]bool, len(spec.PriorityEfforts))
			for _, effort := range spec.PriorityEfforts {
				efforts[effort] = true
			}
			priorityEffortMap[spec.Model] = efforts
		}
	}
	for prefix := range routingPolicyMap {
		routingPrefixes = append(routingPrefixes, prefix)
	}
	sort.Slice(routingPrefixes, func(i, j int) bool {
		return len(routingPrefixes[i]) > len(routingPrefixes[j])
	})
}

// SurfaceAccount names who pays for, and may see, work sent through a surface
// or a manifest surface label such as "bedrock.sol": "zeta" for the employer
// accounts (Bedrock, Cursor) and "personal" for everything else. Work and
// personal content never cross, so a follow-up refuses to move a run's text
// from one to the other.
func SurfaceAccount(surface string) string {
	name, _, _ := strings.Cut(surface, ".")
	switch name {
	case "bedrock", "cursor":
		return "zeta"
	default:
		return "personal"
	}
}

// ShorthandSurface returns the canonical surface for a shorthand model alias (active or deprecated).
func ShorthandSurface(alias string) string {
	return shorthandMap[alias]
}

// IsDeprecatedAlias returns whether an alias is a retired alias for the given surface.
func IsDeprecatedAlias(surface, alias string) bool {
	return deprecatedAliasMap[alias] == surface
}

// IsSurfacedModel reports whether surface.alias is a model Hatch currently
// surfaces. A NoShorthand alias is still surfaced on its own surface even when
// a different surface owns the bare shorthand.
func IsSurfacedModel(surface, alias string) bool {
	return surfacedPairMap[surface+"."+alias]
}

// SurfaceBackend returns the default backend harness for a surfaced provider name.
func SurfaceBackend(surface string) string {
	return surfaceBackendMap[surface]
}

// AliasBackend returns the backend that runs one surfaced alias. Callers never
// choose it: most aliases on a surface share its default, and an alias whose
// model only works on another runtime (bedrock fable) names its own.
func AliasBackend(surface, alias string) string {
	if backend := aliasBackendMap[surface+"."+alias]; backend != "" {
		return backend
	}
	return surfaceBackendMap[surface]
}

// FindRoutingPolicy returns the routing policy for an OpenRouter model if configured.
// It matches exact model names first, then the longest registered prefix deterministically.
func FindRoutingPolicy(model string) *RoutingPolicy {
	if policy, ok := routingPolicyMap[model]; ok {
		return policy
	}
	for _, prefix := range routingPrefixes {
		if strings.HasPrefix(model, prefix) {
			return routingPolicyMap[prefix]
		}
	}
	return nil
}

// RequestsPriorityTier reports whether a surfaced model at the given reasoning
// effort should ask its provider for priority processing (OpenAI's
// service_tier=priority). Priority is billed above standard rates, so only the
// model/effort pairs declared in ModelRegistry qualify.
func RequestsPriorityTier(model, effort string) bool {
	return priorityEffortMap[model][effort]
}

// PublicModelOrder returns the documented public alias order across all surfaces.
func PublicModelOrder() []string {
	order := make([]string, 0, len(ModelRegistry))
	seen := make(map[string]bool, len(ModelRegistry))
	for _, m := range ModelRegistry {
		if !seen[m.Alias] {
			seen[m.Alias] = true
			order = append(order, m.Alias)
		}
	}
	return order
}

// SurfaceCatalog returns every surfaced model in a stable order for help,
// automation, and generated agent context.
func SurfaceCatalog() []CatalogEntry {
	catalogs := []struct {
		surface string
		models  map[string]string
	}{
		{"bedrock", BedrockSurfaceModels},
		{"claude", ClaudeSurfaceModels},
		{"codex", CodexSurfaceModels},
		{"cursor", CursorSurfaceModels},
		{"gemini", GeminiSurfaceModels},
		{"openrouter", OpenRouterSurfaceModels},
		{"opencode-go", OpenCodeGoSurfaceModels},
	}
	entries := make([]CatalogEntry, 0, 16)
	for _, catalog := range catalogs {
		aliases := make([]string, 0, len(catalog.models))
		for alias := range catalog.models {
			aliases = append(aliases, alias)
		}
		sort.Strings(aliases)
		for _, alias := range aliases {
			model := catalog.models[alias]
			efforts, def := ModelEfforts(AliasBackend(catalog.surface, alias), model)
			entries = append(entries, CatalogEntry{Surface: catalog.surface, Alias: alias, Model: model, Efforts: efforts, DefaultEffort: def})
		}
	}
	return entries
}
