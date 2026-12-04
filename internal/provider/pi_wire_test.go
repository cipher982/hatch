package provider

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"
)

// TestPiSendsTheDeclaredEffort runs the installed Pi against a fake provider
// with the exact models.json and --thinking value Hatch gives a run, and
// checks the effort that reaches the provider. It is the proof that Hatch's
// effort table means what it says on the wire: before it, Pi rounded DeepSeek
// "medium" up to "high" and a run with no effort took the user's Pi
// defaultThinkingLevel. A Pi upgrade that changes either fails here.
//
// Bedrock models are not covered: Pi signs those requests with the AWS SDK and
// cannot be pointed at a local endpoint the same way.
func TestPiSendsTheDeclaredEffort(t *testing.T) {
	piBinary, err := exec.LookPath("pi")
	if err != nil {
		t.Skip("pi is not installed")
	}

	var mu sync.Mutex
	var bodies []map[string]any
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		raw, _ := io.ReadAll(r.Body)
		var body map[string]any
		_ = json.Unmarshal(raw, &body)
		mu.Lock()
		bodies = append(bodies, body)
		mu.Unlock()
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusBadRequest)
		_, _ = w.Write([]byte(`{"error":{"message":"fake provider stops here"}}`))
	}))
	defer server.Close()

	// Pi picks provider quirks from the base URL, so the fake keeps the real
	// host name in its path.
	baseURLs := map[string]string{
		"opencode-go": server.URL + "/opencode.ai/zen/go/v1",
		"openrouter":  server.URL + "/openrouter.ai/api/v1",
		"openai":      server.URL + "/api.openai.com/v1",
	}

	for _, model := range []string{
		"opencode-go/deepseek-v4.1-flash",
		"openrouter/deepseek/deepseek-v4.1-flash-1017",
		"openrouter/z-ai/glm-5.3-flash",
		"openai/gpt-6.2-sol",
		"openai/gpt-6.1-terra",
	} {
		providerName, _, _ := strings.Cut(model, "/")
		efforts, _ := ModelEfforts("pi", model)
		for _, requested := range append([]string{""}, efforts...) {
			policy, err := ResolveReasoning("pi", model, requested)
			if err != nil {
				t.Fatalf("%s %q: %v", model, requested, err)
			}
			mu.Lock()
			bodies = nil
			mu.Unlock()

			agentDir := t.TempDir()
			writePiTestConfig(t, agentDir, model, policy.Effort, providerName, baseURLs[providerName])
			ctx, cancel := context.WithTimeout(context.Background(), 60*time.Second)
			cmd := exec.CommandContext(ctx, piBinary, "-p", "--mode", "json", "--no-session",
				"--no-extensions", "--no-skills", "--model", model,
				"--thinking", piThinkingLevel(policy.Effort), "hi")
			cmd.Dir = agentDir
			cmd.Env = append(os.Environ(), "PI_CODING_AGENT_DIR="+agentDir, "PI_TELEMETRY=0",
				"OPENAI_API_KEY=fake", "OPENROUTER_API_KEY=fake", "OPENCODE_API_KEY=fake")
			cmd.Stdin = nil
			output, _ := cmd.CombinedOutput()
			cancel()

			mu.Lock()
			got := append([]map[string]any(nil), bodies...)
			mu.Unlock()
			if len(got) == 0 {
				t.Fatalf("%s effort %q: no request reached the fake provider; pi output:\n%s", model, requested, output)
			}
			if sent := sentEffort(got[0]); sent != policy.Effort {
				t.Errorf("%s: Hatch effort %q (asked %q) went out as %q; body %v", model, policy.Effort, requested, sent, got[0])
			}
		}
	}
}

// writePiTestConfig writes the run's own models.json with the provider
// pointed at the fake, plus a settings.json whose default level differs from
// Hatch's, so a run that fell back to Pi's settings would show it.
func writePiTestConfig(t *testing.T, dir, model, effort, providerName, baseURL string) {
	t.Helper()
	config := map[string]any{"providers": map[string]any{}}
	if raw := PiModelsJSON(model, effort); raw != nil {
		if err := json.Unmarshal(raw, &config); err != nil {
			t.Fatal(err)
		}
	}
	providers := config["providers"].(map[string]any)
	entry, _ := providers[providerName].(map[string]any)
	if entry == nil {
		entry = map[string]any{}
		providers[providerName] = entry
	}
	entry["baseUrl"] = baseURL
	entry["apiKey"] = "fake"
	if models, ok := entry["models"].([]any); ok {
		for _, definition := range models {
			definition.(map[string]any)["baseUrl"] = baseURL
		}
	}
	encoded, err := json.Marshal(config)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "models.json"), encoded, 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "settings.json"), []byte(`{"defaultThinkingLevel":"low"}`), 0o600); err != nil {
		t.Fatal(err)
	}
}

// sentEffort reads the effort from a chat-completions body (reasoning_effort)
// or a Responses or OpenRouter body (reasoning.effort). A body that turns
// reasoning off without naming an effort reads as "none".
func sentEffort(body map[string]any) string {
	if effort, ok := body["reasoning_effort"].(string); ok {
		return effort
	}
	if reasoning, ok := body["reasoning"].(map[string]any); ok {
		if effort, ok := reasoning["effort"].(string); ok {
			return effort
		}
		if enabled, ok := reasoning["enabled"].(bool); ok && !enabled {
			return "none"
		}
	}
	if thinking, ok := body["thinking"].(map[string]any); ok && thinking["type"] == "disabled" {
		return "none"
	}
	return ""
}
