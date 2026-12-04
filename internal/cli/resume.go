package cli

import (
	"fmt"
	"os"

	runner "github.com/cipher982/hatch/internal/run"
)

// inheritFromPriorRun fills what a follow-up left unsaid from the run it
// continues, so `hatch --resume <run-id> "task"` needs nothing else: the same
// model, reasoning effort and working directory. Naming a model, effort or
// --cwd overrides the inherited value.
func inheritFromPriorRun(request *Request, prior runner.PriorRun) {
	if request.Backend == "" && request.Model == "" {
		request.Backend, request.Model = prior.Backend, prior.Model
		// Oh My Pi was retired as a harness; its runs continue on Pi, which
		// takes the same provider/model ids.
		if request.Backend == "omp" {
			request.Backend = "pi"
		}
		if request.ReasoningEffort == "" {
			request.ReasoningEffort = prior.Effort
		}
	}
	if request.CWD == "" && prior.CWD != "" {
		if info, err := os.Stat(prior.CWD); err == nil && info.IsDir() {
			request.CWD = prior.CWD
		}
	}
}

// checkFlagSupport rejects a flag the chosen backend would silently ignore.
// Every surfaced provider supports the same documented options; only these two
// raw escape-hatch flags are tied to one backend each.
func checkFlagSupport(request Request) error {
	if request.SkipGitRepoCheck && request.Backend != "codex" {
		return fmt.Errorf("--skip-git-repo-check only applies to the raw codex backend (-b codex)")
	}
	if request.IncludePartialMessages && request.Backend != "claude" {
		return fmt.Errorf("--include-partial-messages only applies to the claude backend")
	}
	return nil
}
