// Command testprovider is a hermetic stand-in for Hatch provider CLIs.
// It records the process boundary and emits deterministic fixture output.
package main

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"syscall"
	"time"
)

type invocation struct {
	Argv        []string          `json:"argv"`
	CWD         string            `json:"cwd"`
	StdinSHA256 string            `json:"stdin_sha256"`
	StdinBytes  int               `json:"stdin_bytes"`
	Stdin       string            `json:"stdin"`
	Environment map[string]string `json:"environment"`
}

func main() {
	stdin, err := io.ReadAll(os.Stdin)
	if err != nil {
		fmt.Fprintf(os.Stderr, "testprovider: read stdin: %v\n", err)
		os.Exit(98)
	}

	if recordPath := os.Getenv("HATCH_TEST_RECORD"); recordPath != "" {
		if err := writeRecord(recordPath, stdin); err != nil {
			fmt.Fprintf(os.Stderr, "testprovider: write record: %v\n", err)
			os.Exit(97)
		}
	}

	switch os.Getenv("HATCH_TEST_SCENARIO") {
	case "", "success_text":
		fmt.Fprintln(os.Stdout, "fake provider output")
	case "success_claude":
		emitJSON(map[string]any{
			"type": "system", "subtype": "init", "model": "haiku",
			"session_id": "claude-session-oracle",
		})
		emitJSON(map[string]any{
			"type": "result", "result": "fake claude output", "duration_ms": 42,
		})
	case "success_cursor":
		emitJSON(map[string]any{
			"type": "system", "subtype": "init", "model": "grok-4.7-high",
			"session_id": "cursor-session-oracle",
		})
		emitJSON(map[string]any{
			"type": "result", "subtype": "success", "is_error": false,
			"duration_ms": 1250, "result": "fake cursor output",
		})
	case "success_cursor_kimi":
		emitJSON(map[string]any{
			"type": "system", "subtype": "init", "model": "kimi-k3",
			"session_id": "cursor-kimi-session-oracle",
		})
		emitJSON(map[string]any{
			"type": "result", "subtype": "success", "is_error": false,
			"duration_ms": 1250, "result": "fake cursor kimi output",
		})
	case "success_antigravity":
		emitJSON(map[string]any{
			"event": "init", "conversation_id": "agy-session-oracle",
			"init": map[string]any{"model": "gemini-4-carbon-medium", "cwd": "/oracle"},
		})
		emitJSON(map[string]any{
			"event": "step_update",
			"step_update": map[string]any{
				"conversation_id": "agy-session-oracle", "step_index": 1,
				"state": "DONE", "step_type": "agent_response",
			},
		})
		emitJSON(map[string]any{
			"event": "result",
			"result": map[string]any{
				"conversation_id": "agy-session-oracle", "status": "SUCCESS",
				"response": "fake antigravity output\n", "duration_seconds": 2.5, "num_turns": 1,
			},
		})
	case "antigravity_error":
		emitJSON(map[string]any{
			"event": "result",
			"result": map[string]any{
				"conversation_id": "", "status": "ERROR", "response": "",
				"error": "invalid model selection",
			},
		})
	case "success_pi", "success_omp":
		emitJSON(map[string]any{"type": "session", "id": os.Getenv("HATCH_TEST_SESSION")})
		emitJSON(map[string]any{
			"type":    "message_end",
			"message": map[string]any{"role": "assistant", "content": []any{map[string]any{"type": "text", "text": "fake " + os.Getenv("HATCH_TEST_SCENARIO") + " output"}}},
		})
		emitJSON(map[string]any{"type": "agent_end", "isTerminal": true})
	case "pi_error":
		emitJSON(map[string]any{"type": "session", "id": "pi-error-session"})
		emitJSON(map[string]any{"type": "message_end", "message": map[string]any{"role": "assistant", "content": []any{}, "stopReason": "error", "errorMessage": "provider unavailable"}})
		emitJSON(map[string]any{"type": "agent_end", "isTerminal": true})
	case "pi_transient_then_success":
		emitJSON(map[string]any{"type": "session", "id": "pi-recovered-session"})
		emitJSON(map[string]any{"type": "message_end", "message": map[string]any{"role": "assistant", "content": []any{}, "stopReason": "error", "errorMessage": "transient transport error"}})
		emitJSON(map[string]any{"type": "message_end", "message": map[string]any{"role": "assistant", "content": []any{map[string]any{"type": "text", "text": "recovered answer"}}}})
		emitJSON(map[string]any{"type": "agent_end", "isTerminal": true})
	case "pi_missing_terminal":
		emitJSON(map[string]any{"type": "session", "id": "pi-incomplete-session"})
		emitJSON(map[string]any{"type": "message_update", "delta": "useful evidence"})
	case "success_codex":
		// codex exec --json, as recorded from Codex CLI 0.167.1.
		emitJSON(map[string]any{"type": "thread.started", "thread_id": "codex-thread-oracle"})
		emitJSON(map[string]any{"type": "item.completed", "item": map[string]any{"id": "item_0", "type": "error", "message": "Codex is ignoring 1 unrecognized configuration setting."}})
		emitJSON(map[string]any{"type": "turn.started"})
		emitJSON(map[string]any{"type": "item.completed", "item": map[string]any{"id": "item_1", "type": "agent_message", "text": "I will check."}})
		emitJSON(map[string]any{"type": "item.started", "item": map[string]any{"id": "item_2", "type": "command_execution", "command": "echo hi", "status": "in_progress"}})
		emitJSON(map[string]any{"type": "item.completed", "item": map[string]any{"id": "item_2", "type": "command_execution", "command": "echo hi", "exit_code": 0, "status": "completed"}})
		emitJSON(map[string]any{"type": "item.completed", "item": map[string]any{"id": "item_3", "type": "agent_message", "text": "fake codex output"}})
		emitJSON(map[string]any{"type": "turn.completed", "usage": map[string]any{"input_tokens": 10, "output_tokens": 2}})
	case "codex_error":
		emitJSON(map[string]any{"type": "thread.started", "thread_id": "codex-error-thread"})
		emitJSON(map[string]any{"type": "turn.started"})
		emitJSON(map[string]any{"type": "error", "message": "The 'x' model is not supported when using Codex with a ChatGPT account."})
		emitJSON(map[string]any{"type": "turn.failed", "error": map[string]any{"message": "The 'x' model is not supported when using Codex with a ChatGPT account."}})
	case "cursor_error":
		emitJSON(map[string]any{"type": "system", "subtype": "init", "session_id": "cursor-error-session"})
		emitJSON(map[string]any{"type": "result", "subtype": "error", "is_error": true, "result": "request rejected"})
	case "stderr_nonzero":
		fmt.Fprintln(os.Stderr, "fake provider failure")
		os.Exit(23)
	case "malformed_then_text":
		fmt.Fprintln(os.Stdout, "{not-json")
		fmt.Fprintln(os.Stdout, "fake provider output")
	case "hang":
		fmt.Fprintln(os.Stdout, "partial output")
		time.Sleep(10 * time.Second)
	case "hang_with_child":
		child := exec.Command("sh", "-c", `sleep 2; printf survived > "$HATCH_CHILD_SENTINEL"`)
		child.Env = os.Environ()
		if err := child.Start(); err != nil {
			fmt.Fprintln(os.Stderr, err)
			os.Exit(93)
		}
		fmt.Fprintln(os.Stdout, "partial output")
		time.Sleep(10 * time.Second)
	case "hang_with_detached_child":
		child := exec.Command(os.Args[0])
		child.Env = append(os.Environ(), "HATCH_TEST_SCENARIO=detached_child")
		child.SysProcAttr = &syscall.SysProcAttr{Setsid: true}
		child.Stdout = os.Stdout
		child.Stderr = os.Stderr
		if err := child.Start(); err != nil {
			fmt.Fprintln(os.Stderr, err)
			os.Exit(92)
		}
		fmt.Fprintln(os.Stdout, "partial output")
		time.Sleep(10 * time.Second)
	case "detached_child":
		time.Sleep(10 * time.Second)
	case "hang_with_detached_sentinel_child":
		startDetachedSentinelChild()
		fmt.Fprintln(os.Stdout, "partial output")
		time.Sleep(10 * time.Second)
	case "exit_with_detached_sentinel_child":
		startDetachedSentinelChild()
		fmt.Fprintln(os.Stdout, "answer")
	case "detached_sentinel_child":
		time.Sleep(1500 * time.Millisecond)
		_ = os.WriteFile(os.Getenv("HATCH_CHILD_SENTINEL"), []byte("survived"), 0o600)
	case "invalid_utf8":
		_, _ = os.Stdout.Write([]byte{'o', 'k', ':', 0xff, 0xfe, '\n'})
	case "large_answer":
		fmt.Fprint(os.Stdout, strings.Repeat("€<&\n", 1<<15))
	case "large_failure":
		fmt.Fprint(os.Stderr, strings.Repeat("failure:\x00", 1<<14))
		os.Exit(23)
	case "large_output":
		chunk := make([]byte, 1024*1024)
		for index := range chunk {
			chunk[index] = 'x'
		}
		for range 34 {
			_, _ = os.Stdout.Write(chunk)
		}
	default:
		fmt.Fprintf(os.Stderr, "testprovider: unknown scenario %q\n", os.Getenv("HATCH_TEST_SCENARIO"))
		os.Exit(96)
	}
}

// startDetachedSentinelChild starts a child in its own session (as a coding
// agent's bash tool can) that writes HATCH_CHILD_SENTINEL if it is left alive.
// It has no pipes to the parent, so it cannot be reaped through them.
func startDetachedSentinelChild() {
	child := exec.Command(os.Args[0])
	child.Env = append(os.Environ(), "HATCH_TEST_SCENARIO=detached_sentinel_child")
	child.SysProcAttr = &syscall.SysProcAttr{Setsid: true}
	if err := child.Start(); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(92)
	}
}

func emitJSON(value any) {
	if err := json.NewEncoder(os.Stdout).Encode(value); err != nil {
		fmt.Fprintf(os.Stderr, "testprovider: encode output: %v\n", err)
		os.Exit(95)
	}
}

func writeRecord(path string, stdin []byte) error {
	cwd, err := os.Getwd()
	if err != nil {
		return err
	}
	digest := sha256.Sum256(stdin)
	record := invocation{
		Argv:        append([]string(nil), os.Args...),
		CWD:         cwd,
		StdinSHA256: hex.EncodeToString(digest[:]),
		StdinBytes:  len(stdin),
		Stdin:       string(stdin),
		Environment: selectedEnvironment(),
	}
	encoded, err := json.MarshalIndent(record, "", "  ")
	if err != nil {
		return err
	}
	encoded = append(encoded, '\n')
	if err := os.MkdirAll(filepath.Dir(path), 0o700); err != nil {
		return err
	}
	return os.WriteFile(path, encoded, 0o600)
}

func selectedEnvironment() map[string]string {
	result := make(map[string]string)
	for _, name := range []string{
		"DCG_BYPASS",
		"DCG_NO_SELF_HEAL",
		"CLAUDE_CODE_USE_BEDROCK",
		"CODEX_API_KEY",
		"GEMINI_API_KEY",
		"OPENAI_API_KEY",
		"HATCH_AUTOMATION",
		"HATCH_RUN_ID",
		"HATCH_CALLER_SESSION_ID",
		"HATCH_CALLER_REQUEST_ID",
		"HATCH_CALLER_KIND",
		"LONGHOUSE_HATCH_RUN_ID",
		"LONGHOUSE_IS_SIDECHAIN",
		"LONGHOUSE_ORIGIN_KIND",
		"LONGHOUSE_PARENT_SESSION_ID",
		"LONGHOUSE_PARENT_THREAD_ID",
		"LONGHOUSE_PARENT_PROVIDER_SESSION_ID",
		"LONGHOUSE_OPENCODE_SESSION_METADATA_ROOT",
		"PI_CODING_AGENT_DIR",
		"PI_CODING_AGENT_SESSION_DIR",
		"PI_TELEMETRY",
	} {
		if value, ok := os.LookupEnv(name); ok {
			result[name] = value
		}
	}
	return result
}
