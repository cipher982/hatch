package cli

import (
	"bytes"
	"encoding/json"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"testing"

	"github.com/cipher982/hatch/internal/provider"
)

func TestMainRawCodexVerticalSlice(t *testing.T) {
	root := t.TempDir()
	fake := filepath.Join(root, "testprovider")
	command := exec.Command("go", "build", "-o", fake, "./internal/testprovider")
	command.Dir = filepath.Join("..", "..")
	if output, err := command.CombinedOutput(); err != nil {
		t.Fatalf("build test provider: %v\n%s", err, output)
	}
	if err := os.Symlink(fake, filepath.Join(root, "codex")); err != nil {
		t.Fatal(err)
	}
	t.Setenv("PATH", root+string(os.PathListSeparator)+os.Getenv("PATH"))
	t.Setenv("HATCH_RUN_ARTIFACT_ROOT", filepath.Join(root, "runs"))
	t.Setenv("HATCH_TEST_SCENARIO", "success_text")
	t.Setenv("HATCH_TEST_RECORD", filepath.Join(root, "invocation.json"))

	var stdout, stderr bytes.Buffer
	exitCode := Main([]string{"-b", "codex", "--output-format", "text", "--json", "-"}, bytes.NewBufferString("oracle prompt"), &stdout, &stderr, true)
	if exitCode != 0 {
		t.Fatalf("exit=%d stderr=%s stdout=%s", exitCode, stderr.String(), stdout.String())
	}
	var result struct {
		OK           bool   `json:"ok"`
		Output       string `json:"output"`
		ArtifactPath string `json:"artifact_path"`
		Run          struct {
			RunID     string `json:"run_id"`
			Lifecycle string `json:"lifecycle"`
			Outcome   string `json:"outcome"`
			Surface   string `json:"surface"`
			Backend   string `json:"backend"`
			Provider  string `json:"provider"`
		} `json:"run"`
	}
	if err := json.Unmarshal(stdout.Bytes(), &result); err != nil {
		t.Fatal(err)
	}
	if !result.OK || result.Output != "fake provider output\n" || result.Run.Lifecycle != "terminal" || result.Run.Outcome != "succeeded" ||
		result.Run.Surface != "codex.raw" || result.Run.Backend != "codex" || result.Run.Provider != "openai" {
		t.Fatalf("unexpected result: %#v", result)
	}
	if result.ArtifactPath == "" || result.Run.RunID == "" {
		t.Fatalf("durable identity missing: %#v", result)
	}
	var inspectOut, inspectErr bytes.Buffer
	if exit := Main([]string{"runs", "inspect", result.Run.RunID, "--json"}, bytes.NewReader(nil), &inspectOut, &inspectErr, true); exit != 0 {
		t.Fatalf("inspect exit=%d stdout=%s stderr=%s", exit, inspectOut.String(), inspectErr.String())
	}
	var inspected map[string]any
	if err := json.Unmarshal(inspectOut.Bytes(), &inspected); err != nil || inspected["kind"] != "hatch_run" || inspected["manifest"] == nil {
		t.Fatalf("inspect = %#v, %v", inspected, err)
	}
}

func TestMainRunsSurfacedModelsOnPi(t *testing.T) {
	root := t.TempDir()
	fake := buildTestProviderForCLI(t, root)
	for _, name := range []string{"pi", "omp"} {
		if err := os.Symlink(fake, filepath.Join(root, name)); err != nil {
			t.Fatal(err)
		}
	}
	if err := os.WriteFile(filepath.Join(root, "aws"), []byte("#!/bin/sh\nprintf '{\"Account\":\"123\"}\\n'\n"), 0o700); err != nil {
		t.Fatal(err)
	}
	t.Setenv("PATH", root+string(os.PathListSeparator)+os.Getenv("PATH"))
	t.Setenv("OPENCODE_API_KEY", "test-key")
	t.Setenv("HATCH_TEST_SCENARIO", "success_pi")
	t.Setenv("HATCH_TEST_SESSION", "pi-session-cli")
	t.Setenv("HATCH_RUN_ARTIFACT_ROOT", filepath.Join(root, "runs"))

	var stdout, stderr bytes.Buffer
	exitCode := Main([]string{"deepseek", "--json", "prompt"}, bytes.NewReader(nil), &stdout, &stderr, true)
	if exitCode != 0 {
		t.Fatalf("exit=%d stderr=%s stdout=%s", exitCode, stderr.String(), stdout.String())
	}
	var result struct {
		OK     bool   `json:"ok"`
		Output string `json:"output"`
		Run    struct {
			Surface string `json:"surface"`
			Backend string `json:"backend"`
			Model   string `json:"model"`
		} `json:"run"`
	}
	if err := json.Unmarshal(stdout.Bytes(), &result); err != nil {
		t.Fatal(err)
	}
	if !result.OK || result.Output != "fake success_pi output" || result.Run.Surface != "opencode-go.deepseek" || result.Run.Backend != "pi" || result.Run.Model != "opencode-go/deepseek-v4.1-flash" {
		t.Fatalf("unexpected Pi result: %#v", result)
	}
	for _, test := range []struct {
		args                    []string
		surface, model, backend string
	}{
		{[]string{"sol", "--json", "prompt"}, "bedrock.sol", "amazon-bedrock/global.openai.gpt-6.2-sol", "pi"},
		{[]string{"terra", "--json", "prompt"}, "bedrock.terra", "amazon-bedrock/global.openai.gpt-6.1-terra", "pi"},
		{[]string{"luna", "--json", "prompt"}, "bedrock.luna", "amazon-bedrock/global.openai.gpt-6-luna", "pi"},
		{[]string{"bedrock", "fable", "--json", "prompt"}, "bedrock.fable", "amazon-bedrock/global.anthropic.claude-fable-5-2", "omp"},
	} {
		stdout.Reset()
		stderr.Reset()
		if exit := Main(test.args, bytes.NewReader(nil), &stdout, &stderr, true); exit != 0 {
			t.Fatalf("%v exit=%d stdout=%s stderr=%s", test.args, exit, stdout.String(), stderr.String())
		}
		if err := json.Unmarshal(stdout.Bytes(), &result); err != nil {
			t.Fatal(err)
		}
		if !result.OK || result.Run.Surface != test.surface || result.Run.Backend != test.backend || result.Run.Model != test.model {
			t.Fatalf("unexpected GPT-6 result for %v: %#v", test.args, result)
		}
	}
}

// hatch codex runs OpenAI's Codex CLI on the ChatGPT login. An OpenAI key in
// the caller's environment must never reach it, or codex would bill the API.
func TestMainRunsCodexOnTheChatGPTLogin(t *testing.T) {
	root := t.TempDir()
	fake := buildTestProviderForCLI(t, root)
	if err := os.Symlink(fake, filepath.Join(root, "codex")); err != nil {
		t.Fatal(err)
	}
	t.Setenv("PATH", root+string(os.PathListSeparator)+os.Getenv("PATH"))
	t.Setenv("OPENAI_API_KEY", "must-not-leak")
	t.Setenv("CODEX_API_KEY", "must-not-leak")
	t.Setenv("HATCH_TEST_SCENARIO", "success_codex")
	t.Setenv("HATCH_TEST_RECORD", filepath.Join(root, "invocation.json"))
	t.Setenv("HATCH_RUN_ARTIFACT_ROOT", filepath.Join(root, "runs"))

	for _, alias := range []string{"astra", "sol", "terra", "luna"} {
		var stdout, stderr bytes.Buffer
		if exit := Main([]string{"codex", alias, "--json", "prompt"}, bytes.NewReader(nil), &stdout, &stderr, true); exit != 0 {
			t.Fatalf("%s exit=%d stdout=%s stderr=%s", alias, exit, stdout.String(), stderr.String())
		}
		var result struct {
			OK        bool    `json:"ok"`
			Output    string  `json:"output"`
			SessionID *string `json:"session_id"`
			Run       struct {
				Surface string `json:"surface"`
				Backend string `json:"backend"`
				Model   string `json:"model"`
			} `json:"run"`
		}
		if err := json.Unmarshal(stdout.Bytes(), &result); err != nil {
			t.Fatal(err)
		}
		if !result.OK || result.Output != "fake codex output" || result.SessionID == nil || *result.SessionID != "codex-thread-oracle" ||
			result.Run.Surface != "codex."+alias || result.Run.Backend != "codex" || result.Run.Model != provider.CodexSurfaceModels[alias] {
			t.Fatalf("%s result = %#v", alias, result)
		}
		var recorded struct {
			Argv        []string          `json:"argv"`
			Environment map[string]string `json:"environment"`
		}
		data, err := os.ReadFile(filepath.Join(root, "invocation.json"))
		if err != nil || json.Unmarshal(data, &recorded) != nil {
			t.Fatalf("invocation record: %v", err)
		}
		if _, leaked := recorded.Environment["OPENAI_API_KEY"]; leaked {
			t.Fatalf("OPENAI_API_KEY reached codex: %#v", recorded.Environment)
		}
		if _, leaked := recorded.Environment["CODEX_API_KEY"]; leaked {
			t.Fatalf("CODEX_API_KEY reached codex: %#v", recorded.Environment)
		}
		if !slices.Contains(recorded.Argv, "--json") || !slices.Contains(recorded.Argv, provider.CodexSurfaceModels[alias]) {
			t.Fatalf("codex argv = %#v", recorded.Argv)
		}
	}
}

func TestMainSelectsAntigravityForSurfacedGeminiRun(t *testing.T) {
	root := t.TempDir()
	fake := buildTestProviderForCLI(t, root)
	if err := os.Symlink(fake, filepath.Join(root, "agy")); err != nil {
		t.Fatal(err)
	}
	t.Setenv("PATH", root+string(os.PathListSeparator)+os.Getenv("PATH"))
	t.Setenv("HATCH_TEST_SCENARIO", "success_antigravity")
	t.Setenv("HATCH_RUN_ARTIFACT_ROOT", filepath.Join(root, "runs"))

	var stdout, stderr bytes.Buffer
	exitCode := Main([]string{"neon", "--json", "prompt"}, bytes.NewReader(nil), &stdout, &stderr, true)
	if exitCode != 0 {
		t.Fatalf("exit=%d stderr=%s stdout=%s", exitCode, stderr.String(), stdout.String())
	}
	var result struct {
		OK     bool   `json:"ok"`
		Output string `json:"output"`
		Run    struct {
			Surface string `json:"surface"`
			Backend string `json:"backend"`
			Model   string `json:"model"`
		} `json:"run"`
	}
	if err := json.Unmarshal(stdout.Bytes(), &result); err != nil {
		t.Fatal(err)
	}
	if !result.OK || result.Output != "fake antigravity output\n" || result.Run.Surface != "gemini.neon" ||
		result.Run.Backend != "antigravity" || result.Run.Model != "gemini-4-neon-medium" {
		t.Fatalf("unexpected Antigravity Gemini result: %#v", result)
	}
}

func buildTestProviderForCLI(t *testing.T, root string) string {
	t.Helper()
	fake := filepath.Join(root, "testprovider")
	command := exec.Command("go", "build", "-o", fake, "./internal/testprovider")
	command.Dir = filepath.Join("..", "..")
	if output, err := command.CombinedOutput(); err != nil {
		t.Fatalf("build test provider: %v\n%s", err, output)
	}
	return fake
}

func TestIdentityUsesStableSurfaceAliases(t *testing.T) {
	for _, test := range []struct{ model, backend, want string }{
		{"gpt-6.2-astra", "codex", "codex.astra"},
		{"gpt-6-luna", "codex", "codex.luna"},
		{"gpt-test", "codex", "codex.raw"},
		{"amazon-bedrock/global.anthropic.claude-fable-5-2", "pi", "bedrock.fable"},
		{"kimi-k3", "cursor", "cursor.kimi-k3"},
		{"gemini-4-carbon-medium", "cursor", "cursor.gemini-4-carbon"},
		{"gemini-4-neon-medium", "antigravity", "gemini.neon"},
		{"gemini-4-carbon-medium", "antigravity", "gemini.carbon"},
		{"gemini-4-hydrogen-medium", "antigravity", "gemini.hydrogen"},
	} {
		if got, _ := identity(test.backend, test.model); got != test.want {
			t.Fatalf("identity(%q)=%q want=%q", test.model, got, test.want)
		}
	}
}

// hatch expert is gone: it now fails as a config error and runs nothing.
func TestMainRejectsRemovedExpertCommand(t *testing.T) {
	t.Setenv("HATCH_RUN_ARTIFACT_ROOT", filepath.Join(t.TempDir(), "runs"))
	var stdout, stderr bytes.Buffer
	exit := Main([]string{"expert", "--json", "question"}, bytes.NewReader(nil), &stdout, &stderr, true)
	if exit != 4 || !bytes.Contains(stdout.Bytes(), []byte("hatch expert was removed")) {
		t.Fatalf("exit=%d stdout=%s stderr=%s", exit, stdout.String(), stderr.String())
	}
	if entries, _ := os.ReadDir(filepath.Join(os.Getenv("HATCH_RUN_ARTIFACT_ROOT"))); len(entries) != 0 {
		t.Fatalf("removed command created run artifacts: %v", entries)
	}
}

func TestMainFailsClosedBeforeProviderWhenArtifactRootUnavailable(t *testing.T) {
	root := filepath.Join(t.TempDir(), "root-file")
	if err := os.WriteFile(root, []byte("x"), 0o600); err != nil {
		t.Fatal(err)
	}
	t.Setenv("HATCH_RUN_ARTIFACT_ROOT", root)
	var stdout, stderr bytes.Buffer
	exitCode := Main([]string{"-b", "codex", "--output-format", "text", "--json", "prompt"}, bytes.NewReader(nil), &stdout, &stderr, true)
	if exitCode == 0 {
		t.Fatalf("unexpected success: %s", stdout.String())
	}
	var result map[string]any
	if err := json.Unmarshal(stdout.Bytes(), &result); err != nil {
		t.Fatal(err)
	}
	if result["ok"] != false {
		t.Fatalf("unexpected result: %#v", result)
	}
}

func TestMainDoctorJSON(t *testing.T) {
	directory := t.TempDir()
	cursorBinary := filepath.Join(directory, "cursor-agent")
	if err := os.WriteFile(cursorBinary, []byte("#!/bin/sh\nprintf '%s\\n' 'grok-4.7-high - Grok' 'kimi-k3 - Kimi K3' 'gemini-4-carbon-medium - Gemini 4 Carbon Medium'\n"), 0o700); err != nil {
		t.Fatal(err)
	}
	piBinary := filepath.Join(directory, "pi")
	piScript := `#!/bin/sh
if [ "$1" = "--version" ]; then printf '%s\n' 'pi test'; exit 0; fi
printf '%s\n' 'provider model context' \
 'amazon-bedrock global.anthropic.claude-opus-5-5 1M' 'amazon-bedrock global.anthropic.claude-sonnet-5-5 1M' \
 'amazon-bedrock global.openai.gpt-6-astra 1M' 'amazon-bedrock global.openai.gpt-6-luna 1M' \
 'openrouter z-ai/glm-5.3-flash 1M'
`
	if err := os.WriteFile(piBinary, []byte(piScript), 0o700); err != nil {
		t.Fatal(err)
	}
	ompBinary := filepath.Join(directory, "omp")
	if err := os.WriteFile(ompBinary, []byte("#!/bin/sh\nprintf '%s\\n' 'omp test'\n"), 0o700); err != nil {
		t.Fatal(err)
	}
	agyBinary := filepath.Join(directory, "agy")
	agyScript := `#!/bin/sh
if [ "$1" = "--version" ]; then printf '%s\n' 'agy test'; exit 0; fi
printf 'gemini-4-neon-medium\tGemini 4 Neon (Medium)\n'
printf 'gemini-4-carbon-medium\tGemini 4 Carbon (Medium)\n'
printf 'gemini-4-hydrogen-medium\tGemini 4 Hydrogen (Medium)\n'
`
	if err := os.WriteFile(agyBinary, []byte(agyScript), 0o700); err != nil {
		t.Fatal(err)
	}
	codexScript := `#!/bin/sh
if [ "$1" = "--version" ]; then printf '%s\n' 'codex-cli test'; exit 0; fi
printf '%s\n' 'Logged in using ChatGPT'
`
	if err := os.WriteFile(filepath.Join(directory, "codex"), []byte(codexScript), 0o700); err != nil {
		t.Fatal(err)
	}
	helper := filepath.Join(directory, "credential-helper")
	if err := os.WriteFile(helper, []byte("#!/bin/sh\nprintf 'test-secret\\n'\n"), 0o700); err != nil {
		t.Fatal(err)
	}
	t.Setenv("PATH", directory)
	t.Setenv("CURSOR_API_KEY", "")
	t.Setenv(credentialHelperEnv, helper)
	var stdout, stderr bytes.Buffer
	if exit := Main([]string{"doctor", "--json"}, bytes.NewReader(nil), &stdout, &stderr, true); exit != 0 {
		t.Fatalf("exit=%d stdout=%s stderr=%s", exit, stdout.String(), stderr.String())
	}
	var result struct {
		OK     bool `json:"ok"`
		Checks []struct {
			Name string `json:"name"`
			OK   bool   `json:"ok"`
		} `json:"checks"`
	}
	if err := json.Unmarshal(stdout.Bytes(), &result); err != nil {
		t.Fatal(err)
	}
	if !result.OK || len(result.Checks) != 10 {
		t.Fatalf("doctor = %#v", result)
	}
	for _, check := range result.Checks {
		if !check.OK {
			t.Fatalf("doctor = %#v", result)
		}
	}
}

func TestMainCatalogJSON(t *testing.T) {
	var stdout, stderr bytes.Buffer
	if exit := Main([]string{"catalog", "--json"}, bytes.NewReader(nil), &stdout, &stderr, true); exit != 0 {
		t.Fatalf("exit=%d stdout=%s stderr=%s", exit, stdout.String(), stderr.String())
	}
	var catalog []provider.CatalogEntry
	if err := json.Unmarshal(stdout.Bytes(), &catalog); err != nil {
		t.Fatal(err)
	}
	if !catalogHas(catalog, "claude", "opus", "claude-opus-5-5") ||
		!catalogHas(catalog, "claude", "fable", "claude-fable-5-2") ||
		!catalogHas(catalog, "claude", "fable-5.2", "claude-fable-5-2") ||
		!catalogHas(catalog, "cursor", "gemini-4-carbon", "gemini-4-carbon-medium") ||
		!catalogHas(catalog, "gemini", "neon", "gemini-4-neon-medium") ||
		!catalogHas(catalog, "gemini", "carbon", "gemini-4-carbon-medium") ||
		!catalogHas(catalog, "gemini", "hydrogen", "gemini-4-hydrogen-medium") ||
		!catalogHas(catalog, "codex", "sol", "gpt-6.2-sol") ||
		!catalogHas(catalog, "bedrock", "fable", "amazon-bedrock/global.anthropic.claude-fable-5-2") ||
		!catalogHas(catalog, "codex", "luna", "gpt-6-luna") ||
		!catalogHas(catalog, "openrouter", "deepseek", "openrouter/deepseek/deepseek-v4.1-flash-1017") ||
		!catalogHas(catalog, "openrouter", "glm-5.3-flash", "openrouter/z-ai/glm-5.3-flash") {
		t.Fatalf("catalog = %#v", catalog)
	}
	geminiModels := 0
	for _, entry := range catalog {
		if entry.Surface == "gemini" {
			geminiModels++
		}
	}
	if geminiModels != 3 {
		t.Fatalf("catalog contains %d Gemini models, want 3: %#v", geminiModels, catalog)
	}
}

func TestMainAdvancedHelpSeparatesRawFlags(t *testing.T) {
	var normal, advanced, stderr bytes.Buffer
	if exit := Main([]string{"--help"}, bytes.NewReader(nil), &normal, &stderr, true); exit != 0 {
		t.Fatal(exit)
	}
	if exit := Main([]string{"--advanced-help"}, bytes.NewReader(nil), &advanced, &stderr, true); exit != 0 {
		t.Fatal(exit)
	}
	if bytes.Contains(normal.Bytes(), []byte("--api-key")) || !bytes.Contains(normal.Bytes(), []byte("--reasoning-effort")) ||
		!bytes.Contains(advanced.Bytes(), []byte("--api-key")) || !bytes.Contains(advanced.Bytes(), []byte("--automation")) {
		t.Fatalf("normal=%s\nadvanced=%s", normal.String(), advanced.String())
	}
}

// Pi rounds a level a model lacks up to the next one it has, so Hatch must
// refuse it before launch instead of letting "medium" quietly run as "high".
func TestMainRefusesEffortTheModelLacks(t *testing.T) {
	var stdout, stderr bytes.Buffer
	exit := Main([]string{"deepseek", "--reasoning-effort", "medium", "--json", "prompt"}, bytes.NewReader(nil), &stdout, &stderr, true)
	if exit != 4 || !bytes.Contains(stdout.Bytes(), []byte("not offered")) || !bytes.Contains(stdout.Bytes(), []byte("low, high, max")) {
		t.Fatalf("exit=%d stdout=%s stderr=%s", exit, stdout.String(), stderr.String())
	}
}

// "max" is an effort level, not a model: the old GPT-5.5 codex alias is gone.
func TestMainRefusesRetiredCodexMaxAlias(t *testing.T) {
	for _, args := range [][]string{{"codex", "max"}, {"max"}} {
		var stdout, stderr bytes.Buffer
		exit := Main(append(args, "--json", "prompt"), bytes.NewReader(nil), &stdout, &stderr, true)
		if exit != 4 || !bytes.Contains(stdout.Bytes(), []byte("astra")) {
			t.Fatalf("%v: exit=%d stdout=%s stderr=%s", args, exit, stdout.String(), stderr.String())
		}
	}
}

func catalogHas(entries []provider.CatalogEntry, surface, alias, model string) bool {
	return slices.ContainsFunc(entries, func(entry provider.CatalogEntry) bool {
		return entry.Surface == surface && entry.Alias == alias && entry.Model == model
	})
}
