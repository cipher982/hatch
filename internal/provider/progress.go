package provider

import (
	"encoding/json"
	"fmt"
	"strings"
)

type ProgressParser struct {
	Adapter string
	Label   string
	seen    map[string]bool
}

func NewProgressParser(adapter, label string) *ProgressParser {
	return &ProgressParser{Adapter: adapter, Label: label, seen: map[string]bool{}}
}

func (p *ProgressParser) Observe(line []byte) []string {
	var event map[string]any
	if json.Unmarshal(line, &event) != nil {
		return nil
	}
	typeName, _ := event["type"].(string)
	switch p.Adapter {
	case "claude":
		if typeName == "system" && event["subtype"] == "init" {
			return []string{startedMessage("Claude", event, "session_id")}
		}
		if typeName == "assistant" {
			return p.claudeTools(event)
		}
		if typeName == "result" {
			return []string{completedMessage("Claude", event["duration_ms"])}
		}
	case "cursor":
		if typeName == "system" && event["subtype"] == "init" {
			return []string{startedMessage("Cursor", event, "session_id")}
		}
		if typeName == "tool_call" && event["subtype"] == "started" {
			id, _ := event["call_id"].(string)
			if id != "" && p.seen[id] {
				return nil
			}
			p.seen[id] = true
			call, _ := event["tool_call"].(map[string]any)
			return []string{summarizeCursorTool(call)}
		}
		if typeName == "result" && event["subtype"] == "success" && event["is_error"] != true {
			return []string{completedMessage("Cursor", event["duration_ms"])}
		}
	case "pi", "omp":
		label := p.Label
		if label == "" {
			label = defaultName(p.Adapter, "Agent")
		}
		if typeName == "session" {
			return []string{startedMessage(label, event, "id")}
		}
		if typeName == "tool_execution_start" {
			id, _ := event["toolCallId"].(string)
			if id == "" {
				id, _ = event["toolCallID"].(string)
			}
			if id != "" && p.seen[id] {
				return nil
			}
			p.seen[id] = true
			return []string{summarizePiLikeTool(event)}
		}
		if typeName == "agent_end" {
			terminal, hasTerminal := event["isTerminal"].(bool)
			if !hasTerminal || terminal {
				return []string{"[hatch] " + label + " completed"}
			}
		}
	case "codex":
		item, _ := event["item"].(map[string]any)
		switch typeName {
		case "thread.started":
			return []string{startedMessage("Codex", event, "thread_id")}
		case "item.started":
			id, _ := item["id"].(string)
			if id != "" && p.seen[id] {
				return nil
			}
			p.seen[id] = true
			if summary := summarizeCodexItem(item); summary != "" {
				return []string{summary}
			}
		case "turn.completed":
			return []string{"[hatch] Codex completed"}
		}
	case "antigravity":
		name, _ := event["event"].(string)
		payload, _ := event[name].(map[string]any)
		switch name {
		case "init":
			init, _ := event["init"].(map[string]any)
			flat := map[string]any{"model": init["model"], "conversation_id": event["conversation_id"]}
			return []string{startedMessage("Antigravity", flat, "conversation_id")}
		case "step_update":
			if payload["step_type"] != "tool" || payload["state"] != "ACTIVE" {
				return nil
			}
			id := fmt.Sprintf("%v/%v", payload["conversation_id"], payload["step_index"])
			if p.seen[id] {
				return nil
			}
			p.seen[id] = true
			return []string{summarizeAntigravityTool(payload)}
		case "result":
			if payload["status"] == "SUCCESS" {
				return []string{completedSeconds("Antigravity", payload["duration_seconds"])}
			}
		}
	}
	return nil
}

func (p *ProgressParser) claudeTools(event map[string]any) []string {
	message, _ := event["message"].(map[string]any)
	var result []string
	for _, raw := range sliceValue(message["content"]) {
		block, _ := raw.(map[string]any)
		if block["type"] != "tool_use" {
			continue
		}
		id, _ := block["id"].(string)
		if id != "" && p.seen[id] {
			continue
		}
		p.seen[id] = true
		name, _ := block["name"].(string)
		if strings.HasPrefix(name, "mcp__claude_ai_Slack__") {
			continue
		}
		input, _ := block["input"].(map[string]any)
		detail := firstString(input, "description", "command", "file_path", "path")
		if detail != "" {
			result = append(result, fmt.Sprintf("[hatch] %s: %s", defaultName(name, "tool"), compact(detail)))
		} else {
			result = append(result, "[hatch] "+defaultName(name, "tool"))
		}
	}
	return result
}

func startedMessage(label string, event map[string]any, idName string) string {
	details := []string{}
	if model, _ := event["model"].(string); model != "" {
		details = append(details, model)
	}
	id, _ := event[idName].(string)
	if id != "" {
		if len(id) > 8 {
			id = id[:8]
		}
		details = append(details, "session "+id)
	}
	if len(details) > 0 {
		return fmt.Sprintf("[hatch] %s started (%s)", label, strings.Join(details, ", "))
	}
	return "[hatch] " + label + " started"
}

func completedMessage(label string, raw any) string {
	switch value := raw.(type) {
	case float64:
		return fmt.Sprintf("[hatch] %s completed in %.1fs", label, value/1000)
	case int:
		return fmt.Sprintf("[hatch] %s completed in %.1fs", label, float64(value)/1000)
	default:
		return "[hatch] " + label + " completed"
	}
}

// completedSeconds formats a duration already reported in seconds, as
// Antigravity reports it.
func completedSeconds(label string, raw any) string {
	if value, ok := raw.(float64); ok {
		return fmt.Sprintf("[hatch] %s completed in %.1fs", label, value)
	}
	return "[hatch] " + label + " completed"
}

func summarizeAntigravityTool(payload map[string]any) string {
	name, _ := payload["tool_name"].(string)
	name = defaultName(name, "tool")
	info, _ := payload["tool_info"].(map[string]any)
	parameters, _ := info["parameters"].(map[string]any)
	if value := firstString(parameters, "CommandLine", "command", "path", "file_path", "filePath", "query", "pattern"); value != "" {
		return fmt.Sprintf("[hatch] Antigravity %s: %s", name, compact(value))
	}
	return "[hatch] Antigravity " + name
}

// summarizeCodexItem describes a codex tool item as it starts; reasoning and
// messages are not tools and get no line.
func summarizeCodexItem(item map[string]any) string {
	switch item["type"] {
	case "command_execution":
		if command, _ := item["command"].(string); command != "" {
			return "[hatch] Codex shell: " + compact(command)
		}
		return "[hatch] Codex shell"
	case "file_change":
		paths := []string{}
		for _, raw := range sliceValue(item["changes"]) {
			change, _ := raw.(map[string]any)
			if path, _ := change["path"].(string); path != "" {
				paths = append(paths, path)
			}
		}
		return "[hatch] Codex edit: " + compact(strings.Join(paths, ", "))
	case "web_search":
		query, _ := item["query"].(string)
		return "[hatch] Codex web search: " + compact(query)
	case "mcp_tool_call":
		server, _ := item["server"].(string)
		tool, _ := item["tool"].(string)
		return fmt.Sprintf("[hatch] Codex %s.%s", defaultName(server, "mcp"), defaultName(tool, "tool"))
	}
	return ""
}

func summarizeCursorTool(call map[string]any) string {
	for name, raw := range call {
		details, _ := raw.(map[string]any)
		args, _ := details["args"].(map[string]any)
		if value := firstString(args, "path", "filePath", "command", "query"); value != "" {
			return fmt.Sprintf("[hatch] Cursor %s: %s", name, compact(value))
		}
		return "[hatch] Cursor " + name
	}
	return "[hatch] Cursor tool"
}

func summarizePiLikeTool(event map[string]any) string {
	name, _ := event["toolName"].(string)
	if name == "" {
		name, _ = event["tool"].(string)
	}
	name = defaultName(name, "tool")
	args, _ := event["args"].(map[string]any)
	if value := firstString(args, "description", "command", "file_path", "filePath", "path", "pattern", "query"); value != "" {
		return fmt.Sprintf("[hatch] %s: %s", name, compact(value))
	}
	return "[hatch] " + name
}

func sliceValue(value any) []any { result, _ := value.([]any); return result }
func firstString(values map[string]any, names ...string) string {
	for _, name := range names {
		if value, ok := values[name].(string); ok && value != "" {
			return value
		}
	}
	return ""
}
func defaultName(value, fallback string) string {
	if value == "" {
		return fallback
	}
	return value
}
func compact(value string) string {
	value = strings.Join(strings.Fields(value), " ")
	if len(value) > 180 {
		return value[:179] + "..."
	}
	return value
}
