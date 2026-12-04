package doctor

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/cipher982/hatch/internal/provider"
)

func TestParseCursorModelIDs(t *testing.T) {
	got := ParseCursorModelIDs("cursor-auto - Auto\ngrok-4.7-high - Grok 4.7 High\nnoise\n")
	if _, ok := got["grok-4.7-high"]; !ok || len(got) != 2 {
		t.Fatalf("models = %#v", got)
	}
}

const piModelTable = `provider        model                          context  max-out  thinking  images
openrouter      z-ai/glm-5.3-flash             1.0M     943.7K   yes       yes
openrouter      deepseek/deepseek-v4.1-flash   1.0M     943.7K   yes       yes
openai          gpt-6-astra                    272K     128K     yes       yes
amazon-bedrock  global.openai.gpt-6-astra      1.1M     128K     yes       yes
`

func TestParsePiModelIDs(t *testing.T) {
	got := ParsePiModelIDs(piModelTable)
	if _, ok := got["openai/gpt-6-astra"]; !ok || len(got) != 4 {
		t.Fatalf("models = %#v", got)
	}
	if _, header := got["provider/model"]; header {
		t.Fatal("table header parsed as a model")
	}
}

func fakePi(t *testing.T, listing string) {
	t.Helper()
	directory := t.TempDir()
	script := "#!/bin/sh\nwhile IFS= read -r line; do printf '%s\\n' \"$line\"; done <<'EOF'\n" + listing + "EOF\n"
	if err := os.WriteFile(filepath.Join(directory, "pi"), []byte(script), 0o700); err != nil {
		t.Fatal(err)
	}
	t.Setenv("PATH", directory)
}

func TestCheckPiModelsAcceptsCatalogAndHatchDeclaredModels(t *testing.T) {
	fakePi(t, piModelTable)
	// gpt-6.1-sol and the 1017 DeepSeek snapshot are absent from the listing:
	// Hatch declares them in its own models.json.
	check := checkPiModels("bedrock.catalog", []string{"amazon-bedrock/global.openai.gpt-6-astra", "amazon-bedrock/global.openai.gpt-6.1-sol"})
	if !check.OK {
		t.Fatalf("check = %#v", check)
	}
	check = checkPiModels("openrouter.catalog", modelValues(provider.OpenRouterSurfaceModels))
	if !check.OK {
		t.Fatalf("check = %#v", check)
	}
}

func TestCheckPiModelsDetectsDrift(t *testing.T) {
	fakePi(t, "provider model\nopenrouter other 1M 1M yes yes\n")
	check := checkPiModels("openrouter.catalog", []string{"openrouter/z-ai/glm-5.3-flash"})
	if check.OK || !strings.Contains(check.Detail, "glm-5.3-flash") || !strings.Contains(check.Detail, "pi update") {
		t.Fatalf("check = %#v", check)
	}
}

func TestCheckPiModelsReportsMissingPi(t *testing.T) {
	t.Setenv("PATH", t.TempDir())
	check := checkPiModels("codex.catalog", []string{"openai/gpt-6-astra"})
	if check.OK || !strings.Contains(check.Detail, "not installed") {
		t.Fatalf("check = %#v", check)
	}
}

func TestCheckCodexLogin(t *testing.T) {
	for _, test := range []struct {
		script string
		ok     bool
		detail string
	}{
		{"printf 'Logged in using ChatGPT\\n'", true, "Logged in using ChatGPT"},
		{"printf 'Logged in using an API key - sk-***\\n'", false, "needs the ChatGPT login"},
		{"printf 'Not logged in\\n'; exit 1", false, "run codex login"},
	} {
		directory := t.TempDir()
		if err := os.WriteFile(filepath.Join(directory, "codex"), []byte("#!/bin/sh\n"+test.script+"\n"), 0o700); err != nil {
			t.Fatal(err)
		}
		t.Setenv("PATH", directory)
		check := checkCodexLogin()
		if check.OK != test.ok || !strings.Contains(check.Detail, test.detail) {
			t.Fatalf("script %q: check = %#v", test.script, check)
		}
	}
	t.Setenv("PATH", t.TempDir())
	if check := checkCodexLogin(); check.OK || !strings.Contains(check.Detail, "not installed") {
		t.Fatalf("missing codex: check = %#v", check)
	}
}

func TestCheckCursorModel(t *testing.T) {
	directory := t.TempDir()
	binary := filepath.Join(directory, "cursor-agent")
	if err := os.WriteFile(binary, []byte("#!/bin/sh\nprintf '%s\\n' 'grok-4.7-high - Grok' 'kimi-k3 - Kimi K3' 'gemini-4-carbon-medium - Gemini 4 Carbon Medium'\n"), 0o700); err != nil {
		t.Fatal(err)
	}
	t.Setenv("PATH", directory)
	check := checkCursorModel(Credential{}, nil)
	if !check.OK || check.Name != "cursor.catalog" || check.Detail != "3 configured models are available" {
		t.Fatalf("check = %#v", check)
	}
}

func TestCheckCursorModelMissing(t *testing.T) {
	t.Setenv("PATH", t.TempDir())
	check := checkCursorModel(Credential{}, nil)
	if check.OK || !strings.Contains(check.Detail, "not installed") {
		t.Fatalf("check = %#v", check)
	}
}

func TestCheckHarness(t *testing.T) {
	directory := t.TempDir()
	binary := filepath.Join(directory, "omp")
	if err := os.WriteFile(binary, []byte("#!/bin/sh\nprintf '%s\\n' 'omp v17.2.10'\n"), 0o700); err != nil {
		t.Fatal(err)
	}
	t.Setenv("PATH", directory)
	check := checkHarness("harness.omp", "omp")
	if !check.OK || check.Name != "harness.omp" || check.Detail != "omp v17.2.10" {
		t.Fatalf("check = %#v", check)
	}
}

func TestCheckAntigravityModels(t *testing.T) {
	directory := t.TempDir()
	binary := filepath.Join(directory, "agy")
	script := `#!/bin/sh
printf 'Fetching available models...\n'
printf 'gemini-4-neon-medium\tGemini 4 Neon (Medium)\n'
printf 'gemini-4-carbon-medium\tGemini 4 Carbon (Medium)\n'
printf 'gemini-4-hydrogen-medium\tGemini 4 Hydrogen (Medium)\n'
printf 'gemini-3.8-flash-medium\tGemini 3.8 Flash (Medium)\n'
`
	if err := os.WriteFile(binary, []byte(script), 0o700); err != nil {
		t.Fatal(err)
	}
	t.Setenv("PATH", directory)
	check := checkAntigravityModels("gemini.catalog", modelValues(provider.GeminiSurfaceModels))
	if !check.OK || check.Name != "gemini.catalog" {
		t.Fatalf("check = %#v", check)
	}
}

func TestCheckAntigravityModelsReportsMissingModel(t *testing.T) {
	directory := t.TempDir()
	binary := filepath.Join(directory, "agy")
	script := `#!/bin/sh
printf 'gemini-4-argon-medium\tGemini 4 Argon (Medium)\n'
`
	if err := os.WriteFile(binary, []byte(script), 0o700); err != nil {
		t.Fatal(err)
	}
	t.Setenv("PATH", directory)
	check := checkAntigravityModels("gemini.catalog", []string{"gemini-4-carbon-medium"})
	if check.OK || !strings.Contains(check.Detail, "gemini-4-carbon-medium") {
		t.Fatalf("check = %#v", check)
	}
}

// An unlisted alias is asked about through the injected probe, never by the
// doctor starting cursor-agent on a request itself.
func TestCheckCursorModelProbesUnlistedAliases(t *testing.T) {
	directory := t.TempDir()
	script := `#!/bin/sh
if [ "$1" = "models" ]; then printf '%s\n' 'grok-4.7-high - Grok' 'gemini-4-carbon-medium - Gemini 4 Carbon Medium'; exit 0; fi
echo "doctor sent cursor-agent a request: $*" >&2; exit 1
`
	if err := os.WriteFile(filepath.Join(directory, "cursor-agent"), []byte(script), 0o700); err != nil {
		t.Fatal(err)
	}
	t.Setenv("PATH", directory)
	asked := []string{}
	rejects := func(model string) bool {
		asked = append(asked, model)
		return model == "retired-model"
	}
	check := checkCursorModel(Credential{}, rejects)
	if !check.OK || !strings.Contains(check.Detail, "1 accepted by Cursor but not listed") || len(asked) != 1 {
		t.Fatalf("unlisted-but-valid alias must pass: %#v asked=%v", check, asked)
	}

	original := provider.CursorSurfaceModels["kimi-k3"]
	provider.CursorSurfaceModels["kimi-k3"] = "retired-model"
	defer func() { provider.CursorSurfaceModels["kimi-k3"] = original }()
	check = checkCursorModel(Credential{}, rejects)
	if check.OK || !strings.Contains(check.Detail, "retired-model") {
		t.Fatalf("rejected alias must fail: %#v", check)
	}
}
