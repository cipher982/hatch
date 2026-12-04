# hatch

CLI-only headless runner for complete one-turn Claude, Codex, Cursor, Gemini
(Antigravity), OpenCode Go, and OpenRouter calls.

**Owner**: david010@gmail.com

## Install

```bash
./scripts/build-release.sh   # version comes from VERSION; replaces dist/hatch_*
./scripts/install-local.sh \
  --go-binary ./dist/hatch_$(tr -d '[:space:]' < VERSION)_darwin_arm64/hatch
```

**Pushing does not deploy.** Agent Home only checks that a `hatch` binary
exists; nothing rebuilds it. After any commit that changes behavior, run the
two commands above on every host that runs Hatch, cinder (`ssh cinder`,
darwin_arm64) and cube-ws (linux_amd64), then confirm `hatch --version` shows
the new commit on both. The work is not done until both hosts run it.

The installer is Go-only and never falls back per invocation, and keeps only the
three newest installed builds (current plus two rollbacks). Bump `VERSION` when
the binary's behavior changes. The retired Python 0.1.0 source remains available
from tag `python-v0.1.0-final` for an explicit emergency rollback.

## Entrypoints

CLI surface (also covered in the `hatch` agent skill; the status quo here is
authoritative when they differ):

- `hatch claude <haiku|sonnet|opus|fable|fable-5.2>` → Claude via the official local Claude Code CLI OAuth/subscription path — **personal work only** (`opus` = Opus 5.5, `sonnet` = Sonnet 5.5, `haiku` = Haiku 5.5, pinned as `claude-haiku-5-5`; `opus-5`, `fable-5`, `fable-5.1` are deprecated; `fable`/`fable-5.2` = Claude Fable 5.2)
- `hatch bedrock <opus|sonnet|fable|astra|sol|terra|luna>` → Zeta's AWS Bedrock (`zh-ml-mlengineer`, `us-east-1`) via Pi, except `fable`, which Hatch runs on Oh My Pi; **Zeta/employer work by default**; an explicitly named Bedrock model from David is always honored, from any directory, and the surface word is binding. Claude: `amazon-bedrock/global.anthropic.claude-{opus,sonnet}-5-5` and `claude-fable-5-2` (`fable`), effort `low|medium|high|xhigh|max` (default `medium`), no bare shorthand. OpenAI: `amazon-bedrock/global.openai.gpt-6.2-astra`, `.gpt-6.2-sol`, `.gpt-6.1-terra`, `.gpt-6-luna`; the bare `astra|sol|terra|luna` aliases resolve here, with OpenAI reasoning (default `medium`)
- `hatch codex <astra|sol|terra|luna>` → OpenAI's own Codex CLI (`codex exec`) on David's **ChatGPT subscription login**, never an API key (David no longer uses OpenAI API keys); explicit form only (`astra` = GPT-6.2 Astra; `sol` = GPT-6.2 Sol; `terra` = GPT-6.1 Terra; `luna` = GPT-6 Luna). Retired: `nano`, `mini` (GPT-5.4, which a ChatGPT account cannot use) and `max`. The same OpenAI models run on Bedrock for Zeta work via `hatch bedrock`, on Pi.
- `hatch cursor <grok|kimi-k3|gemini-4-carbon>` → Grok 4.7 High (`grok-4.7-high`), Kimi K3, and Gemini 4 Carbon Medium (`gemini-4-carbon-medium`) via local Cursor Agent CLI, on the Zeta-account Cursor subscription (`drose@zetaglobal.com`) — **Zeta/employer work**. `gemini-4-carbon` has no bare shorthand. **Cursor can hit its monthly usage limit** ("You've reached your monthly usage limit"): that is an account limit, not alias drift or a Hatch bug.
- `hatch gemini <neon|carbon|hydrogen>` (bare `hatch neon`, `hatch carbon`, `hatch hydrogen`) → Gemini 4 Neon, Carbon, and Hydrogen (`gemini-4-{neon,carbon,hydrogen}-medium`) via Google's own Antigravity CLI (`agy`) on the personal Google AI Ultra subscription (**personal work only**; Zeta Gemini work uses `hatch cursor gemini-4-carbon`). Bare `hatch gemini` requires an explicit model; `argon` is deprecated (superseded by `carbon`). Gemini takes no `--reasoning-effort`: Antigravity model ids carry the tier, so Hatch surfaces `medium` and refuses an effort override instead of letting it conflict with the model.
- `hatch opencode-go <deepseek>` → DeepSeek V4.1 Flash (`opencode-go/deepseek-v4.1-flash`) on the personal OpenCode Go flat-rate plan via Pi; this is what bare `hatch deepseek` runs. Key `OPENCODE_API_KEY_HATCH` (personal-shell/dev) through the credential helper; registry `~/git/me/registry/opencode-keys.toml`
- `hatch openrouter <deepseek|glm-5.3-flash>` → OpenRouter models via Pi (explicit only; bare `deepseek` no longer resolves here)
- Raw `-b codex` / `-b cursor` still invoke the underlying CLIs directly as escape hatches (the raw `-b bedrock` Claude Code backend is retired; use `hatch bedrock`)

Default tiers: `opus` (Claude Opus 5.5) for Claude (supersedes `sonnet`/`fable` for most work as of 2026-09-22), `astra` for OpenAI (Bedrock by default); `sol` is the cost-balanced coding choice, `terra` the fast/vision/writing choice, and `luna` high-volume. GPT-6.2 Astra and GPT-6.2 Sol default to `medium` and support `low|medium|high|xhigh|max` (not `none`); GPT-6.1 Terra and GPT-6 Luna also accept `none`. `fable` (Fable 5.2) only when always-on adaptive thinking is wanted. **Anthropic routing is by who pays:** personal repos (Zerg, Longhouse, personal infra) → `hatch opus|sonnet` (Max subscription); Zeta/employer repos → `hatch bedrock opus|sonnet` (AWS SSO). Neither route falls back to the other. **OpenAI routing is by who pays:** Zeta/employer work → `hatch bedrock astra|sol|terra|luna` (bare aliases resolve there); personal work → `hatch codex <alias>` on the ChatGPT subscription (Codex CLI) account. Bedrock hosts both Claude and OpenAI models. **An explicitly named surface always beats this routing:** `hatch bedrock astra` is never silently replaced by `hatch codex astra` (the aliases collide across both surfaces, so the surface word decides the account). **Gemini routing is also by who pays:** personal → `hatch neon|carbon|hydrogen` (Google AI Ultra via the Antigravity CLI, `agy`); Zeta/employer → `hatch cursor gemini-4-carbon` (Cursor subscription).
`deepseek` (OpenCode Go) and `openrouter glm-5.3-flash` are the default non-OpenAI/non-Anthropic choices.

Agent runs target a concise result within ~15 minutes and have a default 30
minute hard timeout. Do not wrap normal `hatch` calls in short outer
shell timeouts.

```bash
hatch codex astra "Review this branch"
hatch claude haiku "Summarize this file"
hatch cursor grok --model cursor-grok-4.5-high "Review with a raw Cursor model ID"
hatch doctor
hatch codex astra --reasoning-effort high "Write unit tests"
hatch codex astra --json "Analyze this" | jq .output
```

## Quick Reference

```bash
go test ./... -count=1                 # Go unit + contract suite
go test -race ./... -count=1           # Concurrency and isolation
go vet ./...                           # Static checks
go test ./... -run Contract -count=1   # V1 traceability + frozen migration ledger
go test ./... -run LegacyParity -count=1
```

## Runtime Notes

Credentials are resolved explicitly before backend launch:
- CLI `--api-key` override wins
- Existing shell env wins next
- Credentialed backends then use the external helper named by
  `HATCH_CREDENTIAL_HELPER` or its private
  `${XDG_CONFIG_HOME:-$HOME/.config}/hatch/credential-helper` pointer; Hatch passes
  a small JSON request on stdin and receives credentials on stdout without
  owning a secret-manager integration

Every run gets David's normal setup: global and repo `AGENTS.md`, his skills,
hooks (the command guard included) and config, as when he launches the CLI
himself. Claude loads all setting sources; Cursor and Antigravity run in the
real `$HOME`; Codex uses `~/.codex` and its ChatGPT login, with
`OPENAI_API_KEY`/`CODEX_API_KEY` removed so it cannot bill the API. A run keeps
separate only: its session files for Codex (`--ephemeral`) and Pi/OMP
(`--no-session` with a per-run agent dir that links the user's config and
holds the run's `models.json`), Pi `--no-extensions` (Hatch loads its own copy
of the DCG extension), and the caller's Longhouse session identity, which is
dropped from the env so the run's Longhouse hooks do not act on the caller's
session. Claude, Antigravity and Cursor runs keep their transcript in the
provider's normal store (`Invocation.TranscriptPersistence = provider_store`),
so Longhouse records them: Claude by choice (since 0.3.15; a run also appears
in Claude Code's own `/resume` list for its directory), Antigravity and Cursor
because they have no switch to skip it. For each, Hatch writes a Longhouse
launch label (`internal/run/session_label.go`):
`<LONGHOUSE_HOME>/provider-session-metadata/<provider>/<session id>.json`, with
`origin_kind=hatch_automation`, the run id and the caller's Longhouse session.
For Claude, Hatch picks the session id itself (`--session-id`,
`Invocation.PresetSessionID`) and writes the label before Claude starts; for
the others, on the first stream line that names the session. It writes it
again at exit. Longhouse then records the run hidden from the timeline, under
its caller, and the `longhouse-child-run-leaks` Sauron job pages if one shows.
Every run is labelled, including ones started from a terminal, and `hatch
doctor`'s Cursor model probe is a normal run too (`cli.cursorRejects`): Hatch
never starts a provider conversation outside the coordinator. A backend that
keeps a store transcript must name its session id on the stream
(`provider.NativeSessionID`); `TestEveryBackendDeclaresTranscriptPersistence`
enforces it.

Follow-ups: `hatch --resume <run-id> "task"` (also `hatch <model> --resume <run-id> ...`) continues any finished Hatch run on any provider by replaying that run's request and answer from the run store into a fresh run (`internal/run/followup.go`). Native provider sessions are not used (surfaced runs are ephemeral by design, so they cannot be resumed). Model, harness, effort and cwd inherit from the prior run. Zeta (bedrock, cursor) and personal runs never cross (`provider.SurfaceAccount`). Every result has a `follow_up` field. Flags a backend would silently ignore are rejected (`checkFlagSupport`).

Machine callers:
- non-interactive agent runs default to JSON output and automation mode
- agent prompts automatically receive a bounded-run contract: stay within scope,
  investigate proportionally, synthesize once evidence is sufficient
- to make tests or subprocesses fail fast instead of loading secrets from the local helper, leave `HATCH_CREDENTIAL_HELPER` unset and point `XDG_CONFIG_HOME` at an empty directory
- surfaced Claude/Codex/Cursor runs stream terse live progress to stderr while preserving only the final answer on stdout/JSON
- every run allocates a durable artifact before provider launch and preserves raw stdout/stderr under `~/.local/state/hatch/runs/`; JSON results carry the run ID, artifact path, capture state, and provider identity when available
- Give agent calls a short `--title` and the actual caller session/request IDs (`--caller-session` / `--caller-request`, or `HATCH_CALLER_SESSION_ID` / `HATCH_CALLER_REQUEST_ID`). Keep the returned run IDs; do not recover ownership by model and timestamp.
- `hatch runs list` is scoped to the caller session or exact launch directory; use `--all` explicitly across projects. `runs read <run-id> --part result` retrieves bounded answers; follow `next_command`. `inspect --files` opts into file inventory. Titles and request previews are not review verdicts.
- Invocation output is a bounded preview with truncation flags; full results and raw streams remain in the artifact. `hatch runs audit --json` verifies stored artifact integrity. See README's recovery section for scope and byte-paging semantics.

## Architecture

```
cmd/hatch → internal/cli → internal/run.Coordinator → provider process
                                  ↓
                          content-addressed RunStore
                                  ↓
                    raw evidence + result + terminal manifest
```

**Active backends:** `antigravity`, `claude`, `cursor`, `codex`, `pi`, `omp` (only for `bedrock fable`)

`zai` / GLM-5.1 is intentionally disabled until the z.ai coding plan/resource
package is active again. Bare `hatch "prompt"` has no default model; use an
explicit surfaced provider.

**Key files:**
| File | Purpose |
|------|---------|
| `cmd/hatch/main.go` | Release entrypoint |
| `internal/cli/` | Parsing, command construction, credentials, run inspection |
| `internal/doctor/doctor.go` | `hatch doctor` checks |
| `internal/run/coordinator.go` | Single execution path and lifecycle ownership |
| `internal/run/store.go` | Ordered durable artifact commits |
| `internal/provider/` | Thin provider interpretation and progress adapters |
| `testdata/contracts/` | Frozen migration ledger and language-neutral process corpus |

## Conventions

- **CLI-only public surface** - agent callers invoke `hatch` as a subprocess; no MCP facade or persistent agent runtime
- **Prefer prompt via stdin when the backend supports it** - raw Claude/Codex paths use stdin; Cursor Agent takes prompt via argv (stdin hangs); Pi takes prompt text via argv
- **Container-aware** - auto-sets HOME=/tmp for read-only filesystems
- **Keep the surfaced CLI small** - the `surfaces` map in `internal/cli/parse.go` lists the human/agent-facing entrypoints; raw backend flags are escape hatches
- **Do not leak internal runtime nouns into the public contract** - `pi` is an implementation detail, not part of the default user/agent mental model
- **Machine callers should not remember flags** - non-interactive agent runs default to JSON output + automation mode
- **Nested Hatch is permitted, but bounded** - a surfaced run may launch a small number of narrowly scoped child `hatch` runs for parallel/independent subwork. Children need deadlines, recursion requires explicit authorization, and the parent synthesizes surviving results instead of waiting indefinitely for a child.

## Gotchas

1. **No implicit default model** - use `hatch codex ...`, `hatch claude ...`, `hatch bedrock ...`, `hatch cursor grok`, or `hatch openrouter ...`; direct z.ai API is disabled for now (use `hatch openrouter glm-5.3-flash`)
2. **All production execution uses the coordinator** - adapters interpret evidence; they do not launch processes, own persistence, or invent retries
3. **Python is retired** - preserve the migration ledger, language-neutral fixtures, and `python-v0.1.0-final` tag; do not restore Python production code
4. **Credential authority stays external** - do not embed Infisical or another secret manager in the Go binary, and never put prompt or credential values in manifest argv
5. **Surfaced `claude` must not use OpenRouter implicitly** - `hatch claude` uses local Claude Code OAuth/subscription and strips `OPENROUTER_API_KEY`; OpenRouter Claude requires an explicit OpenRouter surface if ever re-added
6. **Provider aliases drift** - run `hatch doctor` after Cursor, Pi or Antigravity upgrades. It verifies Cursor aliases, checks the Bedrock, OpenCode Go and OpenRouter aliases against Pi's model list plus the models Hatch declares itself, checks that `codex login status` is a ChatGPT login, and checks the Gemini alias against `agy models`. Kimi K3 routes through Cursor's native `kimi-k3` model ID. A stale AWS SSO session is caught by a pre-launch `aws sts get-caller-identity` and reported with the `aws sso login` command.
7. **Artifact publication is ordered** - `result.json` precedes the terminal manifest. A terminal manifest is the commit point; never rewrite an existing run artifact or infer loss from a collapsed caller transcript.

## Learnings

- (2026-11-05) [routing] Bare `hatch deepseek` moved from OpenRouter to the OpenCode Go plan (surface `opencode-go`). Pi 0.85.1 lacks the model in its catalog, so Hatch declares it in the per-run models.json (base URL `https://opencode.ai/zen/go/v1`; Pi sends the required `x-opencode-session` header). The OpenCode workspace privacy region must be Global or DeepSeek (hosted outside US/EU) is refused with a 400. `/inference/...` endpoints bill the empty pay-as-you-go balance, so never use them for Go. The openrouter `deepseek` alias stays as an explicit fallback with `NoShorthand`.
- (2026-11-05) [pi] OpenCode removed; Pi is the one coding harness for the Bedrock, Codex and OpenRouter surfaces (OMP stays for Gemini because only it has the antigravity provider; Claude stays on Claude Code). Pi's built-in model catalog lags (it lacks `gpt-6.1-sol`/`gpt-6.1-terra` and the DeepSeek 1017 snapshot), so Hatch writes a per-run `models.json` (`internal/provider/pimodels.go`) with the missing models, the OpenRouter provider pins (`compat.openRouterRouting`, sent as-is to OpenRouter) and the luna-xhigh priority tier (`samplingParams.service_tier`). `hatch doctor` accepts a model that is in Pi's list or declared there. The destructive-command guard (DCG, `required` in Agent Home) is a Pi extension (`assets/pi_dcg_guard.mjs`, loaded with `-e`, fail closed) because OpenCode's plugin does not run in Pi; OMP and Cursor still run without it, as before. Provider errors reach Pi's stream as an assistant message with `stopReason: "error"`, which the adapter now surfaces (before, a 401 showed as "Empty output from agent"). Dropped with OpenCode: the stall detector (`stall_detected`), the stderr-log error recovery, the read-only bash allowlist (Pi read-only has no shell), and snapshot/recovery commands on timeout (Pi runs are ephemeral). Historical OpenCode run artifacts remain readable and collectable. Live-verified on Bedrock (astra, sol, terra, luna, sonnet), OpenRouter (deepseek, glm) and the DCG block.

- (2026-11-05) [resume] Native `--resume SESSION_ID` was removed: it only reached Claude, where `--no-session-persistence` made it a no-op, and other providers dropped it silently. Follow-ups are now Hatch-level (`--resume <run-id>`), uniform across providers, discoverable in the main `--help`, and advertised in every result's `follow_up` field.

<!-- Agents: append below. Human compacts weekly. -->

- (2026-09-29) [process cleanup] A run left an orphaned `cargo test`: OpenCode spawned each bash command detached, so killing the run's process group never reached it. The kill now also takes descendants (process-table walk before the kill) and any survivor carrying the run's `HATCH_RUN_ID` (`ps -E` on macOS, `/proc/*/environ` on Linux), on timeout, cancellation and after a normal exit.
- (2026-12-04) [harness] `--harness` removed (now a config error that says why): callers name the surface (who pays) and the model, and Hatch picks the runtime per alias (`ModelSpec.Backend`, `provider.AliasBackend`). Before, agents reached for `--harness omp` whenever Pi's catalog lagged. Pi runs every Bedrock, Codex, OpenCode Go and OpenRouter alias except `bedrock fable`, which runs on Oh My Pi: Pi 0.85.1 and 1.8.0 both get `data retention mode 'default' is not available for this model` from Zeta's Bedrock for Fable 5.2, while OMP 19.4.3 succeeds with the same profile, region and model id. Not the cause, checked: the account's us-east-1 mode is `provider_data_share` (which permits Fable), Pi's request body (with or without the `thinking-binding-controls` beta), and the region Pi calls (us-east-1, us-east-2, us-west-2 all fail). Pi 1.8.0 also hangs in `--print` mode whenever an extension is loaded with `-e`, so do not upgrade cinder's Pi until that is fixed: Hatch's DCG guard is an extension. Hatch declares Bedrock GPT-6.2 and Fable 5.2 in the per-run `models.json` so Pi 0.85.1 can run them. VERSION 0.3.14.
- (2026-12-04) [models] Newest-model audit (David: deprecate anything not newest in its family or on the Pareto frontier). Checked live: Codex subscription and Zeta Bedrock serve GPT-6.2 only as Astra and Sol (no 6.2 Terra or Luna, no 6.3); Bedrock Claude tops out at Opus/Sonnet/Haiku 5.5 and Fable 5.2; `agy` and Cursor serve Gemini 4 (Neon, Carbon, Hydrogen); Cursor's newest Grok is 4.7 and Kimi is K3; OpenRouter's newest DeepSeek Flash is V4.1 1017 and GLM Flash is 5.3 (GLM 5.4, 2026-12-01, is the full model at about 10x the price); the OpenCode Go plan's newest DeepSeek Flash is `deepseek-v4.1-flash`. Every surfaced alias already matched. Pruned Hatch's internal knowledge of older models: the Bedrock GPT-6.1 Sol Pi definition and effort entry, and the hard-coded OpenAI list (GPT-6 Astra, 6.1 Sol, GPT-5.x). An OpenAI model outside the effort table now needs an explicit `--reasoning-effort`. VERSION 0.3.19.
- (2026-12-04) [codex] `hatch codex` moved off Pi and API keys onto OpenAI's Codex CLI with David's ChatGPT subscription login (David: "for openai models use codex with my chatgpt sub, nothing weird like pi/omp"; Bedrock OpenAI stays on Pi). Codex runs `codex exec --json --ephemeral --skip-git-repo-check`, parsed by the `codex` adapter (`thread.started` id, last `agent_message` is the answer, `turn.failed`/`error` fail the run, `item` errors are notices left in stdout). `OPENAI_API_KEY`/`CODEX_API_KEY` are stripped and `--api-key` is refused; an explicit `--output-format text` keeps the plain-text path the generic tests use. All four models and their effort rules were checked live on the subscription; GPT-5.4 is refused there, so `nano`/`mini` are retired. Dropped with Pi's personal OpenAI path: the Luna `xhigh` priority tier. Doctor's `codex.catalog` became `harness.codex` plus `codex.login`. Before this, `hatch codex` failed with a 401 (`invalid_project`) on the old API key. VERSION 0.3.18.
- (2026-12-04) [expert] `hatch expert` removed (David: no longer used, and it needed an OpenAI API key). It now fails as a config error and runs nothing. The coordinator's HTTP execution path (`ExecuteHTTP`) went with it; old expert and HTTP run records stay readable through `hatch runs`. The older `[expert]` learnings below are history.
- (2026-12-04) [effort] Every model's default effort is `medium`, or `high` when it has no medium (David). Claude and Bedrock Claude moved off `low`. Before, DeepSeek, GLM and other Pi models without a Hatch default recorded `unsupported` but ran at the user's Pi `defaultThinkingLevel` (`high`), and an explicit level the model lacked was accepted and rounded up by Pi (`clampThinkingLevel`): DeepSeek `medium` ran at `high`, `none` still thought at `low`. Now `piModelEfforts` (`internal/provider/efforts.go`) lists each surfaced Pi/OMP model's efforts, Hatch writes the full `thinkingLevelMap` (all seven keys, since Pi merges key by key) into the per-run `models.json`, refuses any other effort before launch, and `hatch catalog --json` shows `efforts`/`default_effort`. `TestPiSendsTheDeclaredEffort` runs the installed Pi against a fake provider and checks the wire value for every level. Pi's own catalog lacks `max` for Bedrock Luna, but Bedrock accepts it (live run). The `codex max` (GPT-5.5) alias is retired. VERSION 0.3.17.
- (2026-12-04) [models] `astra` and `sol` move to GPT-6.2 on both accounts: Bedrock `global.openai.gpt-6.2-{astra,sol}` and personal `gpt-6.2-{astra,sol}` (checked live: Zeta Bedrock inference profiles; personal org model list). GPT-6.2 has no Terra or Luna, so those stay on 6.1 and 6. The API refuses `none` for both 6.2 models and accepts `low|medium|high|xhigh|max`. New `hatch bedrock fable` (`global.anthropic.claude-fable-5-2`, explicit only, so bare `fable` stays personal). `hatch expert` defaults to `gpt-6.2-sol`.
- (2026-11-23) [read-only] `--read-only` removed (David). Each backend enforced it differently (Gemini kept web search, Pi lost every tool but file reads), and a review is just a prompt: an agent asked to review reviews.
- (2026-11-23) [skills] Pi and OMP runs no longer pass `--no-skills`, so they load David's skills from `~/.agents/skills`. Without them a `hatch deepseek` run never saw the `web-research` skill and had no way to search the web; with them it uses `search-hub` (Exa) through its shell, the only web search David wants agents to use. VERSION 0.3.11.

- (2026-03-29) [design] Backend builders stay pure; hatch credential policy lives in one preflight resolver using the canonical `infisical-get.py` helper, not ad hoc backend fallbacks.
- (2026-04-09) [auth] Bedrock launches must clear inherited `ANTHROPIC_AUTH_TOKEN`, `ANTHROPIC_API_KEY`, `ANTHROPIC_BASE_URL`; otherwise Claude takes the wrong auth path and fails before reaching AWS.
- (2026-04-09) [ux] Agents don't pick raw backends (`bedrock` vs `codex`); surface `hatch claude` / `hatch codex` and map model-family aliases internally.
- (2026-04-09) [testing] Secret-helper fallback helps real runs but breaks missing-credential tests unless they can disable it explicitly.
- (2026-04-13) [claude] `claude --print --output-format stream-json` now requires `--verbose`; for live progress + clean final stdout, parse the stream and emit progress on stderr instead of buffering with `communicate()`.
- (2026-04-13) [runtime] Surface `hatch claude` / `hatch codex` through OpenCode so Bedrock/OpenAI share one tool/runtime model; keep raw `-b bedrock` / `-b codex` only as backend escape hatches.
- (2026-04-13) [ux] Don't expose raw OpenCode agent names in the public hatch contract.
- (2026-04-28) [runtime] z.ai/GLM-5.1 disabled while the coding plan is inactive; bare `hatch "..."` fails fast instead of falling back to an implicit paid/provider default.
- (2026-04-29) [expert] `hatch expert` defaults to web search on; disable only explicitly for sealed local-context reasoning.
- (2026-04-29) [expert] Long expert calls use background Responses with server-side polling; the public CLI contract stays one blocking call.
- (2026-05-21) [expert] Keep `hatch expert` to low/medium effort. On timeout, preserve the background response id/artifact instead of cancelling at the boundary.
- (2026-05-24) [codex] Headless Codex runs must pass `--dangerously-bypass-approvals-and-sandbox` to prevent deadlocks on interactive tool-approval prompts in non-interactive/redirected subshells.
- (2026-05-27) [opencode] Surfaced Hatch/OpenCode runs must pass `--dangerously-skip-permissions`; keep `--dir` for repo context instead of broadening by omitting cwd.
- (2026-07-07) [routing] `hatch claude` uses the official local Claude Code CLI OAuth/subscription path and fails closed with OpenRouter/API-key/Bedrock env stripped. OpenRouter Claude was an expensive accidental fallback after Bedrock access ended; never implicit again.
- (2026-07-16) [cursor] `cursor-agent -p` is the one-shot hatch path. Prompt via argv (stdin hangs). Use `--trust --force`, binary `cursor-agent` (not `agent`), verify the pinned model with `hatch doctor` (Cursor model IDs can be retired). Auth is Cursor login; optional `CURSOR_API_KEY`.
- (2026-07-17) [timeouts] A surfaced Codex/OpenCode timeout preserves partial JSONL, stderr, isolated session state, session id, and inspect/resume argv under the durable run artifact root; never collapse a long review timeout to empty output.
- (2026-07-21) [timeouts] Agent runs carry a provider-neutral 15-minute behavioral contract with a 30-minute hard backstop. Timeout artifacts record an env-complete manual resume command plus non-secret model/provider/credential-name metadata; never persist credential values or echo reasoning content.
- (2026-07-22) [durability] A collapsed caller transcript is not lost output, and `artifact_path: null` is not a recovery verdict. Preserve every surfaced OpenCode run, propagate provider session identity on all outcomes; result capture, provider-state retention, and Longhouse archival are separate facts.
- (2026-07-22) [rewrite] Go 0.2.0 is the selected production Hatch; every surface uses the same durable coordinator. Python production source is retired; the frozen ledger, fixtures, and tagged release preserve history.
- (2026-07-24) [models] Opus 5 is the default `hatch claude opus` target via the local Claude Code CLI's own `--model opus` alias resolution (no hatch change needed). Supersedes `sonnet`/`fable` for most work; keep `sonnet` for cheap/fast calls and `fable` only for Fable-specific traits.
- (2026-08-04) [claude] Resolve Claude effort from the installed CLI's supported `--effort` values. (Its `low` default was replaced by `medium` on 2026-12-04.)
- (2026-08-12) [routing] OpenRouter deepseek-v4-flash runs pin a provider order (DeepSeek, CoreWeave, Novita, DeepInfra; allow_fallbacks) via a per-run `opencode.json` in the isolated config dir. Default price-based load balancing routinely lands on non-caching endpoints (DigitalOcean, OpenInference) that re-encode the whole growing context per agent step; measured on this account DeepSeek caches 98% while OpenInference caches 0% and runs at ~3 tps.
- (2026-08-12) [contract] The bounded-run contract forbids re-reading the same file or re-running identical searches and requires starting the answer once core files are read. Cancelled/timed-out OpenCode runs with no meaningful text across many tool-only steps and repeated identical tool calls emit a `stall_detected` warning with step/tool/text statistics.
- (2026-08-18) [gemini] `hatch gemini` routes to Oh My Pi with `google-antigravity/gemini-3.7-flash-tiered` by default (aliases: `flash`, `3.7`, `gemini-3.7-flash-tiered`). OMP coordinator isolation preserves user database/auth (`models.db*`, `config.yml`, `models.yml`) via symlinks while keeping session state isolated under the run artifact root.
- (2026-08-28) [routing] OpenRouter `glm-5.3-flash` (`openrouter/z-ai/glm-5.3-flash`) runs via OpenCode with provider order pinned to Modal first, with fallbacks to Z.AI/Novita/Together/Parasail/DeepInfra (`allow_fallbacks: true`), and supports native reasoning effort via `--variant`. Modal's OpenRouter endpoint lacks `tool_choice: auto` parameter support, so strict fallback-disabled routing causes OpenRouter to return 404 No endpoints found on tool-calling agent runs.
- (2026-09-01) [models] Claude Fable 5.1 (`claude-fable-5-1`) swapped in for `fable` and `fable-5.1` aliases; Fable 5 (`claude-fable-5`) deprecated.
- (2026-09-02) [models] Gemini 3.8 Flash Low (`google-antigravity/gemini-3.8-flash-low`) briefly replaced the older flash aliases; retired 2026-10-13 when the sole surfaced `hatch gemini` model moved to Gemini 4 Argon Medium through Cursor.
- (2026-09-10) [models] DeepSeek updated to OpenRouter `deepseek/deepseek-v4.1-flash` (`deepseek-v4.1-flash`), pinned strictly to the DeepSeek provider without fallbacks; DeepSeek Pro (`deepseek-v4-pro`) and `deepseek-v4-flash` deprecated.
- (2026-09-11) [routing] `luna` at `xhigh` requests OpenAI priority processing. The pair is declared in `ModelRegistry.PriorityEfforts`; OpenCode receives it as `provider.openai.models.<model>.options.serviceTier` inside the per-run `OPENCODE_CONFIG_CONTENT` (same mechanism as the OpenRouter provider pins), and Oh My Pi receives `--service-tier priority`. Wire-verified through real Hatch runs: the OpenCode request body carried `service_tier: "priority"` with `reasoning.effort: "xhigh"` against a mock `/v1/responses` endpoint, and a live luna xhigh run succeeded, so the account accepts the tier. Priority bills above standard rates, so it stays opt-in per model/effort rather than a blanket default, and — like the OpenRouter pins — it is not recorded in the run manifest. Pi and the raw `-b codex` escape hatch have no wired equivalent.
- (2026-09-29) [bedrock] `hatch bedrock opus|sonnet` is the Zeta route for Claude 5.5, replacing the raw `-b bedrock` Claude Code backend (Sonnet 4.6, tools disabled; its contract case is now `bedrock_success`). It is an OpenCode/Pi/Omp model id with the `global.` inference-profile prefix (`us.` has no Sonnet 5.5), smoke-tested on all three harnesses. `NoShorthand` in `ModelRegistry` keeps `opus`/`sonnet` bare aliases on the personal `claude` surface. `claude sonnet` is now pinned to `claude-sonnet-5-5` (the CLI alias already resolved to it).
- (2026-09-29) [cleanup] Gemini 3.8 aliases formerly pinned the listed `gemini-3.8-flash`; Hatch's current `hatch gemini` route uses Cursor Gemini 4 Argon Medium. Cursor doctor probes unlisted IDs. `dist/` is rebuilt per release (`VERSION` file), installs keep three builds, and the orphaned Python-era `~/.local/share/hatch/mcp-runtime` (6.2 GB of OpenCode snapshots) was deleted.
- (2026-09-29) [models] `sol` now targets `gpt-6.1-sol` (API-verified on David's key the day of release; $2/$10 per M tokens, near-Astra on coding; https://openai.com/index/introducing-gpt-6-1-sol/). `gpt-6-sol` is dropped from the catalog, OpenCode model definitions and effort table (clean cutover, as with GPT-5.6). The API rejects `reasoning.effort: none` for 6.1 Sol (accepts low|medium|high|xhigh|max), so its OpenCode variants and `knownOpenAIModel` omit `none`. `hatch expert` default model follows to `gpt-6.1-sol`.
- (2026-10-13) [routing] Gemini payer split: `hatch gemini` now runs `google-antigravity/gemini-4-argon` through Oh My Pi on the personal Google AI Ultra subscription, and `hatch cursor gemini-4-argon` (NoShorthand) keeps Zeta Gemini work on the Cursor subscription (cursor-agent login `drose@zetaglobal.com`). Earlier the same day the sole `hatch gemini` route was Cursor-backed, which routed personal calls through the Zeta-account Cursor login.
- (2026-10-29) [models] `terra` is a real current model again: it targets OpenAI `gpt-6.1-terra` (official GPT-6 family: Astra, 6.1 Sol, 6.1 Terra, 6 Luna) instead of being a deprecated `sol` alias, and the OpenAI models now surface on Bedrock (`amazon-bedrock/global.openai.gpt-6-astra|gpt-6.1-sol|gpt-6.1-terra|gpt-6-luna`), which is what the Zeta account actually serves. Bare `astra|sol|terra|luna` resolve to `bedrock`; the personal OpenAI account stays reachable only as explicit `hatch codex <alias>`. Bedrock OpenAI ids keep OpenAI reasoning semantics (medium default, `none` allowed for Terra/Luna) instead of the Claude low default. Help and README now group aliases by the account each surface bills.
- (2026-11-09) [models] Claude Fable 5.2 is the current `fable` target: `fable` and the new explicit `fable-5.2` alias resolve to `claude-fable-5-2` (the id the installed Claude Code 2.1.321 model table maps `fable` to). `fable-5.1` (like `fable-5`) is deprecated and errors with the Claude model choices instead of silently repointing to 5.2. VERSION 0.3.1.

- (2026-11-10) [routing] Gemini moved off Oh My Pi: `hatch gemini` now runs Google's Antigravity CLI (`agy`) as a first-class Hatch backend (`antigravity`, model `gemini-4-argon-medium`) on the personal Google AI Ultra subscription. The OMP route was already broken: OMP's catalog no longer carries `google-antigravity/gemini-4-argon`, so `hatch doctor` failed `gemini.catalog` before the switch. Antigravity's stream-json envelope is `{"event":"init"|"step_update"|"result", "<event>":{...}}`, its `-p` flag takes the prompt as its value (flags after it become prompt text), its model ids carry the reasoning tier (`gemini-4-argon-low|medium|high`) and reject a conflicting `--effort`, and it exits 0 on failure with the error only in the `result` event (`status:"ERROR"`, `error`), so the adapter reads status instead of the exit code. `--read-only` maps to `--mode plan` (no permission bypass, returns a plan rather than editing). Doctor gained a `harness.agy` check and the `agy`-backed `gemini.catalog` check, and the dead OMP catalog check was deleted. VERSION 0.3.2.

- (2026-11-11) [models] Gemini 4 Carbon supersedes Argon on both Gemini routes: `hatch gemini carbon` (`carbon` alias, `gemini-4-carbon-medium` via Antigravity on the personal Google AI Ultra subscription) and `hatch cursor gemini-4-carbon` (`gemini-4-carbon-medium` via the Zeta-account Cursor subscription). Both `agy models` and `cursor-agent models` list carbon low/medium/high. The retired `argon` and `gemini-4-argon` aliases are registered as deprecated, so they error with the current choices instead of silently repointing or being read as prompt text. VERSION 0.3.3.

- (2026-11-11) [dcg] Hatch asks the Agent Home guard runner (`~/.config/dcg/hook-runner`, guard.py in front of dcg) instead of the dcg binary: Claude runs get the runner as a `PreToolUse/Bash` hook, and the embedded Pi relay (`assets/pi_dcg_guard.mjs`, env `HATCH_DCG_RUNNER`) calls it with `--protocol json`. Hatch runs therefore get the same tiers as interactive sessions: hard stop for catastrophic targets, a check-in that lists effects and accepts a `# dcg-ack <code>` retry, and allow for harmless shapes. A required launch fails if either the binary or the runner is missing. Live-verified: `hatch haiku` and `hatch deepseek` both hit the check-in and confirmed. Policy and tiers: `~/git/me/docs/specs/destructive-command-guard.md`. VERSION 0.3.4.
- (2026-11-11) [backends] Raw `-b gemini` removed: it exec'd Google's Gemini CLI (the `@google` npm package, run as `gemini --model ... --yolo -p -`), which is being uninstalled. `hatch gemini` is unchanged and still runs the Antigravity CLI (`agy`); Gemini models via `hatch cursor gemini-4-carbon` stay. The raw text adapter stays because raw `-b codex` and raw Claude use it. Tests that used a fake `gemini` binary as their plain-text provider now use a fake `codex` (`-b codex --api-key fake-test-key`, surface `codex.raw`) and keep the same coverage; the four raw Gemini contract cases became `raw_codex_*` (success, nonzero, malformed, timeout), and the read-only refusal test now uses an unmapped backend name. `GEMINI_API_KEY` stays in the env scrub lists. VERSION 0.3.5.
- (2026-11-11) [dcg] The guard now covers every Hatch harness. This corrects the 2026-11-05 note that OMP and Cursor ran without it. OMP runs load the same `dcg-guard.mjs` relay as Pi: `applyDCG` sets `PiDCGRunner` for `omp`, and OMP still honors an explicit `-e` path under `--no-extensions`. Cursor and Antigravity runs use the user's own guard hooks. The relay logs `DCG_HARNESS=hatch-<adapter>` (hatch-pi or hatch-omp) in `~/.local/state/dcg/decisions.jsonl`. VERSION 0.3.6.
- (2026-11-22) [scope] `hatch review` removed with review-hub (`~/git/me/tools/review-hub`). Hatch runs one-off agent calls; a review is `hatch <surface> <model>` with the diff and the request in the prompt. `hatch review ...` now fails as a config error and runs nothing. VERSION 0.3.9.
