package run

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"strings"

	"github.com/cipher982/hatch/internal/provider"
)

// A provider that cannot be told to skip its transcript (Antigravity, Cursor)
// writes this run into its normal store, where Longhouse's Machine Agent
// imports it like any session. Hatch labels the session so Longhouse records
// it as a Hatch run under its caller instead of a session the user started. The
// label is a file Longhouse reads beside the transcript, keyed by the
// provider's own session id:
//
//	<LONGHOUSE_HOME>/provider-session-metadata/<provider>/<session id>.json
//
// It is written on the first stream line that names the session, before the
// provider has written much of its transcript, and again at exit.

type sessionLabel struct {
	Provider                 string `json:"provider"`
	ProviderSessionID        string `json:"provider_session_id"`
	OriginKind               string `json:"origin_kind"`
	LaunchActor              string `json:"launch_actor"`
	LaunchSurface            string `json:"launch_surface"`
	HatchRunID               string `json:"hatch_run_id"`
	ParentLonghouseSessionID string `json:"parent_longhouse_session_id,omitempty"`
}

var (
	safeLabelComponent = regexp.MustCompile(`^[A-Za-z0-9._-]{1,200}$`)
	longhouseUUID      = regexp.MustCompile(`^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$`)
)

// sessionLabelRoot is where Longhouse looks for labels, or "" when Longhouse
// is not installed for this user (no Longhouse home), so there is nothing to
// label for.
func sessionLabelRoot() string {
	home := strings.TrimSpace(os.Getenv("LONGHOUSE_HOME"))
	if home == "" {
		userHome, err := os.UserHomeDir()
		if err != nil || userHome == "" {
			return ""
		}
		home = filepath.Join(userHome, ".longhouse")
	}
	if info, err := os.Stat(home); err != nil || !info.IsDir() {
		return ""
	}
	return filepath.Join(home, "provider-session-metadata")
}

// sessionLabeler writes one run's label once its session id is known.
type sessionLabeler struct {
	root     string
	adapter  string
	runID    string
	parent   string
	written  string
	firstErr error
}

func newSessionLabeler(invocation provider.Invocation, runID string, provenance *Provenance) *sessionLabeler {
	if invocation.TranscriptPersistence != provider.TranscriptProviderStore {
		return nil
	}
	root := sessionLabelRoot()
	if root == "" {
		return nil
	}
	labeler := &sessionLabeler{root: root, adapter: invocation.Adapter, runID: runID}
	// Only a Longhouse session id names a Longhouse parent; an id passed with
	// --caller-session may be anything.
	if provenance != nil && provenance.CallerKind == "longhouse" && longhouseUUID.MatchString(provenance.CallerSessionID) {
		labeler.parent = strings.ToLower(provenance.CallerSessionID)
	}
	return labeler
}

// observeLine writes the label the first time a stream line names the session.
func (l *sessionLabeler) observeLine(line []byte) {
	if l == nil || l.written != "" {
		return
	}
	var event map[string]any
	if json.Unmarshal(line, &event) != nil {
		return
	}
	l.write(provider.NativeSessionID(l.adapter, event))
}

// write records the label for id. Rewriting the same label is harmless, so
// the exit path calls it again in case the live line was missed.
func (l *sessionLabeler) write(id string) {
	if l == nil || id == "" {
		return
	}
	if err := writeSessionLabel(l.root, sessionLabel{
		Provider: l.adapter, ProviderSessionID: id, OriginKind: "hatch_automation",
		LaunchActor: "automation", LaunchSurface: "hatch", HatchRunID: l.runID,
		ParentLonghouseSessionID: l.parent,
	}); err != nil {
		if l.firstErr == nil {
			l.firstErr = err
		}
		return
	}
	l.written = id
}

func writeSessionLabel(root string, label sessionLabel) error {
	if !safeLabelComponent.MatchString(label.Provider) || !safeLabelComponent.MatchString(label.ProviderSessionID) ||
		label.ProviderSessionID == "." || label.ProviderSessionID == ".." {
		return fmt.Errorf("unsafe session label key %q/%q", label.Provider, label.ProviderSessionID)
	}
	dir := filepath.Join(root, label.Provider)
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return err
	}
	data, err := json.Marshal(label)
	if err != nil {
		return err
	}
	temp, err := os.CreateTemp(dir, "."+label.ProviderSessionID+".*.tmp")
	if err != nil {
		return err
	}
	tempPath := temp.Name()
	defer os.Remove(tempPath)
	if _, err := temp.Write(data); err != nil {
		temp.Close()
		return err
	}
	if err := temp.Sync(); err != nil {
		temp.Close()
		return err
	}
	if err := temp.Close(); err != nil {
		return err
	}
	return os.Rename(tempPath, filepath.Join(dir, label.ProviderSessionID+".json"))
}
