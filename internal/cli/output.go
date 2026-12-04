package cli

import (
	"encoding/json"
	"fmt"
	"io"
	"strconv"
	"strings"

	runner "github.com/cipher982/hatch/internal/run"
)

const (
	defaultOutputBytes = 8192
	maxOutputBytes     = 32768
	maxResponseBytes   = 64 << 10
)

func parseOutputLimit(value string) (int, error) {
	n, err := strconv.Atoi(value)
	if err != nil || n < 256 || n > maxOutputBytes {
		return 0, fmt.Errorf("--max-output-bytes must be between 256 and %d; full output remains in the run artifact", maxOutputBytes)
	}
	return n, nil
}

// Display limits never change the coordinator result or its durable projection.
type resultDisplay struct {
	runner.PublicResult
	OutputTruncated   bool `json:"output_truncated"`
	StderrTruncated   bool `json:"stderr_truncated"`
	ErrorTruncated    bool `json:"error_truncated"`
	MetadataTruncated bool `json:"metadata_truncated"`
	// FollowUp is the exact command that continues this run with the same
	// model, from the same directory, with its request and answer as context.
	FollowUp        string   `json:"follow_up,omitempty"`
	ReadCommand     []string `json:"read_command,omitempty"`
	ManifestCommand []string `json:"manifest_command,omitempty"`
	StderrCommand   []string `json:"stderr_command,omitempty"`
}

func displayResult(result runner.PublicResult, limit int) resultDisplay {
	d := resultDisplay{PublicResult: result}
	d.Output, d.OutputTruncated = runner.ClipText(result.Output, limit, false)
	if result.Stderr != nil {
		text, clipped := runner.ClipText(*result.Stderr, 2048, true)
		d.Stderr, d.StderrTruncated = &text, clipped
	}
	if result.Error != nil {
		text, clipped := runner.ClipText(*result.Error, 2048, true)
		d.Error, d.ErrorTruncated = &text, clipped
	}
	if result.Run != nil {
		d.Run, d.MetadataTruncated = displayManifest(result.Run)
		d.FollowUp = FollowUpCommand(result.Run.RunID)
		d.ReadCommand = []string{"hatch", "runs", "read", result.Run.RunID, "--part", "result", "--json"}
		d.ManifestCommand = []string{"hatch", "runs", "read", result.Run.RunID, "--part", "manifest", "--json"}
		if d.StderrTruncated || d.ErrorTruncated {
			d.StderrCommand = []string{"hatch", "runs", "read", result.Run.RunID, "--part", "stderr", "--json"}
		}
	}
	// Compatibility fields can contain arbitrarily large provider recovery hints.
	if d.ResumeCommand != nil {
		value, clipped := runner.ClipText(*d.ResumeCommand, 1024, false)
		d.ResumeCommand = &value
		d.MetadataTruncated = d.MetadataTruncated || clipped
	}
	return d
}

// FollowUpCommand is how a caller continues a run, for example to act on what
// an investigation found.
func FollowUpCommand(runID string) string {
	return `hatch --resume ` + runID + ` "<next task>"`
}

func renderResult(result runner.PublicResult, limit int, jsonOutput bool, stdout, stderr io.Writer) int {
	d := displayResult(result, limit)
	if jsonOutput {
		for {
			encoded, err := json.Marshal(d)
			if err != nil {
				return renderConfigError(true, stdout, stderr, err)
			}
			if len(encoded)+1 <= maxResponseBytes {
				if _, err := stdout.Write(append(encoded, '\n')); err != nil {
					return 1
				}
				break
			}
			if len(d.Output) > 256 {
				d.Output, _ = runner.ClipText(d.Output, len(d.Output)/2, false)
				d.OutputTruncated = true
				continue
			}
			// Pathological metadata is available through the separate manifest reader.
			d.Run = minimalManifest(result.Run)
			d.ArtifactPath, d.SessionID, d.ResumeCommand = nil, nil, nil
			d.MetadataTruncated = true
		}
	} else {
		if result.OK {
			fmt.Fprintln(stdout, strings.TrimRight(d.Output, "\n"))
		}
		if d.Error != nil {
			fmt.Fprintf(stderr, "Error: %s\n", *d.Error)
		}
		if d.FollowUp != "" && result.OK {
			fmt.Fprintf(stderr, "[hatch] Follow up on this run: %s\n", d.FollowUp)
		}
		if d.OutputTruncated {
			fmt.Fprintf(stderr, "Output preview truncated; read the full result with: %s\n", commandText(d.ReadCommand))
		}
		if d.ErrorTruncated || d.StderrTruncated {
			fmt.Fprintf(stderr, "Diagnostics preview truncated; read: %s\n", commandText(d.StderrCommand))
		}
	}
	return result.CLIExitCode()
}

func minimalManifest(m *runner.Manifest) *runner.Manifest {
	if m == nil {
		return nil
	}
	title, _ := runner.ClipText(m.Title, 512, false)
	surface, _ := runner.ClipText(m.Surface, 128, false)
	backend, _ := runner.ClipText(m.Backend, 128, false)
	provider, _ := runner.ClipText(m.Provider, 128, false)
	model, _ := runner.ClipText(m.Model, 256, false)
	cwd, _ := runner.ClipText(m.CWD, 1024, false)
	execution, _ := runner.ClipText(m.Execution, 128, false)
	output, _ := runner.ClipText(m.Result.Output, 1024, false)
	marker, _ := runner.ClipText(m.Result.TerminalMarker, 128, false)
	var provenance *runner.Provenance
	if m.Provenance != nil {
		copy := *m.Provenance
		copy.CallerCWD, _ = runner.ClipText(copy.CallerCWD, 1024, false)
		copy.CallerKind, _ = runner.ClipText(copy.CallerKind, 128, false)
		copy.CallerSessionID, _ = runner.ClipText(copy.CallerSessionID, 512, false)
		copy.CallerRequestID, _ = runner.ClipText(copy.CallerRequestID, 512, false)
		copy.ParentRunID, _ = runner.ClipText(copy.ParentRunID, 512, false)
		provenance = &copy
	}
	return &runner.Manifest{
		SchemaVersion: m.SchemaVersion, Writer: m.Writer, RunID: m.RunID,
		CreatedAt: m.CreatedAt, UpdatedAt: m.UpdatedAt, Lifecycle: m.Lifecycle, Outcome: m.Outcome,
		Surface: surface, Backend: backend, Provider: provider, Model: model, Title: title,
		ReasoningPolicy: m.ReasoningPolicy, CWD: cwd, Provenance: provenance, Execution: execution,
		Result: runner.Result{Output: output, TerminalMarker: marker, OutputBytes: m.Result.OutputBytes},
	}
}

func displayManifest(m *runner.Manifest) (*runner.Manifest, bool) {
	// Ordinary manifests remain exact; large ones use an explicitly partial projection.
	// Error text can be the full provider stderr. Do not serialize it just to measure it.
	if m.Result.Error != nil && len(*m.Result.Error) > 2048 {
		return minimalManifest(m), true
	}
	if len(m.Warnings) > 16 || len(m.Invocation.RedactedArgv) > 64 {
		return minimalManifest(m), true
	}
	for _, warning := range m.Warnings {
		if len(warning.Message) > 2048 {
			return minimalManifest(m), true
		}
	}
	for _, arg := range m.Invocation.RedactedArgv {
		if len(arg) > 4096 {
			return minimalManifest(m), true
		}
	}
	data, err := json.Marshal(m)
	if err == nil && len(data) <= 12<<10 {
		return m, false
	}
	return minimalManifest(m), true
}

func commandText(args []string) string {
	parts := make([]string, len(args))
	for i, arg := range args {
		if arg != "" && !strings.ContainsAny(arg, " \t\n'\"$`\\;&|()<>*?[]{}!") {
			parts[i] = arg
		} else {
			parts[i] = "'" + strings.ReplaceAll(arg, "'", "'\\''") + "'"
		}
	}
	return strings.Join(parts, " ")
}

func newProgressSink(w io.Writer) func(string) {
	remaining := 16 << 10
	notified := false
	return func(message string) {
		if remaining <= 0 {
			if !notified {
				fmt.Fprintln(w, "[hatch] progress preview limit reached; inspect the announced run ID for durable results")
				notified = true
			}
			return
		}
		message, _ = runner.ClipText(message, min(remaining, 1024), false)
		fmt.Fprintln(w, message)
		remaining -= len(message) + 1
	}
}
