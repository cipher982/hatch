package provider

import "strings"

func buildPiInvocation(req Request, policy ReasoningPolicy) (Invocation, error) {
	if req.Model == "" {
		return Invocation{}, invalidModelForBackend(req.Backend)
	}

	// --no-extensions: Hatch loads its own copy of David's DCG guard extension
	// with -e (writePiRuntimeFiles), and his other extensions are interactive-only.
	// Pi has no --cwd flag; it works in the directory it is launched in, and the
	// coordinator launches every run in the requested directory.
	argv := []string{
		"pi", "--print", "--mode", "json", "--no-session", "--approve",
		"--no-extensions", "--no-prompt-templates", "--no-themes",
		"--model", req.Model,
	}
	if policy.Effort != "" && policy.Support != "unsupported" {
		argv = append(argv, "--thinking", piThinkingLevel(policy.Effort))
	}
	argv = append(argv, PreparePrompt(req.Prompt))

	invocation := Invocation{
		Argv:                  argv,
		SetEnv:                map[string]string{},
		StreamFormat:          "jsonl",
		Adapter:               "pi",
		ReasoningPolicy:       policy,
		TranscriptPersistence: TranscriptSuppressed,
		UnsetEnv: []string{
			"AWS_PROFILE", "AWS_REGION", "AWS_DEFAULT_REGION",
			"OPENAI_API_KEY", "OPENROUTER_API_KEY", "OPENCODE_API_KEY", "ANTHROPIC_API_KEY",
			"ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_OAUTH_TOKEN", "ANTHROPIC_BASE_URL",
			"GEMINI_API_KEY", "CODEX_API_KEY", "PI_CODING_AGENT_DIR",
			"PI_CODING_AGENT_SESSION_DIR",
		},
	}
	if strings.HasPrefix(req.Model, "openai/") && req.APIKey != "" {
		invocation.SetEnv["OPENAI_API_KEY"] = req.APIKey
	}
	if strings.HasPrefix(req.Model, "opencode-go/") && req.APIKey != "" {
		invocation.SetEnv["OPENCODE_API_KEY"] = req.APIKey
	}
	if strings.HasPrefix(req.Model, "openrouter/") && req.APIKey != "" {
		invocation.SetEnv["OPENROUTER_API_KEY"] = req.APIKey
	}
	if strings.HasPrefix(req.Model, "amazon-bedrock/") {
		invocation.SetEnv["AWS_PROFILE"] = BedrockAWSProfile
		invocation.SetEnv["AWS_REGION"] = BedrockAWSRegion
	}
	// Priority processing (OpenAI's service tier) also rides in models.json.
	invocation.PiModelsJSON = PiModelsJSON(req.Model, policy.Effort)
	return redactInvocation(invocation, len(invocation.Argv)-1), nil
}

// piThinkingLevel maps Hatch's effort names to Pi's: "none" is Pi's "off".
func piThinkingLevel(effort string) string {
	if effort == "none" {
		return "off"
	}
	return effort
}

func invalidModelForBackend(backend string) error {
	return &backendModelError{backend: backend}
}

type backendModelError struct {
	backend string
}

func (e *backendModelError) Error() string {
	return e.backend + " backend requires an explicit model"
}
