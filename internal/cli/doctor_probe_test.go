package cli

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// The doctor's Cursor probe is a normal Hatch run: Cursor stores a transcript
// of every request, so the probe must be labelled for Longhouse and listed in
// the run ledger, and it still reports Cursor's refusal of a model ID.
func TestCursorProbeRunsAsALabelledHatchRun(t *testing.T) {
	home := t.TempDir()
	bin := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("LONGHOUSE_HOME", "")
	t.Setenv("XDG_STATE_HOME", filepath.Join(home, "state"))
	t.Setenv("HATCH_RUN_ARTIFACT_ROOT", "")
	t.Setenv("PATH", bin+":"+os.Getenv("PATH"))
	if err := os.MkdirAll(filepath.Join(home, ".longhouse"), 0o700); err != nil {
		t.Fatal(err)
	}
	script := `#!/bin/sh
while [ "$1" != "--model" ]; do shift; done
printf '%s\n' '{"type":"system","subtype":"init","session_id":"probe-session"}'
case "$2" in
  retired-model) echo "Cannot use this model: $2. Available models: auto"; exit 1 ;;
  *) printf '%s\n' '{"type":"result","subtype":"success","is_error":false,"result":"ok","session_id":"probe-session"}' ;;
esac
`
	if err := os.WriteFile(filepath.Join(bin, "cursor-agent"), []byte(script), 0o755); err != nil {
		t.Fatal(err)
	}
	rejects := cursorRejects("")
	if !rejects("retired-model") {
		t.Fatal("probe missed Cursor's refusal")
	}
	if rejects("grok-4.7-high") {
		t.Fatal("probe reported an accepted model as refused")
	}
	label, err := os.ReadFile(filepath.Join(home, ".longhouse", "provider-session-metadata", "cursor", "probe-session.json"))
	if err != nil || !strings.Contains(string(label), `"origin_kind":"hatch_automation"`) {
		t.Fatalf("probe was not labelled: %s %v", label, err)
	}
	runs, err := filepath.Glob(filepath.Join(home, "state", "hatch", "runs", "hatch_*"))
	if err != nil || len(runs) != 2 {
		t.Fatalf("probe runs in the ledger = %v %v", runs, err)
	}
}
