# Hatch

**One bounded agent run. Durable evidence. No new agent platform.**

Hatch is a small, headless CLI for launching a complete one-turn coding-agent
run and retaining enough local evidence to understand what happened after the
terminal session is gone.

It is a personal tool, published in case its particular shape is useful to
someone else. It is not a replacement for the underlying agent CLIs, a hosted
service, an MCP server, or a workflow engine.

```sh
hatch codex sol -C . "Review this branch for correctness risks"
hatch claude opus -C . "Explain the failure and propose the smallest fix"
hatch cursor grok -C . "Find the race condition"
```

## Why it exists

The underlying CLIs are already excellent at running an agent. The awkward part
is using them from automation or another agent: a terminal wrapper can collapse,
a provider can time out, and it becomes unclear whether a useful answer exists
or where its raw output went.

Hatch makes that boundary explicit:

```text
prompt ──► provider CLI ──► durable local run artifact ──► inspect later
                           stdout · stderr · result · manifest · hashes
```

Each invocation receives a run ID and creates its artifact *before* the
provider is launched. That artifact captures raw evidence, the interpreted
result, provider/session facts when available, and timeout or cancellation
details. A terminal manifest is written only after the result is captured.

```sh
hatch runs list                       # this caller session, or exact launch directory
hatch runs list --all --query factory # explicitly search across projects
hatch runs inspect <run-id>           # metadata, not the execution trace
hatch runs read <run-id> --part result # bounded final-answer page
hatch runs audit --json
hatch runs gc                 # report derived provider-runtime bloat
hatch runs gc --apply         # remove it from terminal, unpinned runs
```

Artifacts live under `~/.local/state/hatch/runs/` by default. They are local and
private; Hatch does not run a daemon or upload them anywhere.

### Finding a previous review

Give agent calls a short task title, usually 5–10 words. Pass the calling
harness's actual session and request IDs when available, not a shared label:

```sh
hatch claude fable --title "Review provider factory release readiness" \
  --caller-session "$SESSION_ID" --caller-request "$REQUEST_ID" "Review instructions"
hatch runs list --session "$SESSION_ID"
hatch runs list --under /path/to/repo --since 24h --query factory
hatch runs read <run-id> --part result --offset 8192 --limit 8192
```

`HATCH_CALLER_SESSION_ID` and `HATCH_CALLER_REQUEST_ID` supply the same metadata
for repeated calls. Existing Longhouse session variables are a fallback.
Nested Hatch calls inherit that conversation scope and caller kind
(`HATCH_CALLER_KIND`), and record their immediate parent in
`provenance.parent_run_id`. The top-level `session_id` in invocation JSON is
still the **child provider's** session ID.
Caller IDs allow up to 512 UTF-8 bytes; caller kind allows up to 64.

The manifest records both the caller's launch directory and the child's target
`cwd`; `-C` changes only the target. Without caller identity, `runs list` uses
the exact launch directory. Old artifacts without provenance use their recorded
target directory. `--all`, `--session`, `--under` and `--cwd` select explicit
scopes. Empty results never broaden the search automatically.
Existing symlinks are resolved for launch directories and directory filters.

Listings return up to 20 cards by default. `--before RUN-ID` continues in
chronological order without shifting when newer runs arrive. JSON includes the
applied scope and executable continuation arguments. `--query` searches metadata
and only the first 4 KiB of the request, not the final answer or trace.
Untitled cards have a labelled request preview; it is not an LLM summary.

Invocation output defaults to an 8 KiB answer preview. Truncation flags and
`read_command` identify how to retrieve more; full `result.txt`, `result.json`,
stdout and stderr remain on disk. `--max-output-bytes` accepts 256–32768 bytes,
subject to a 64 KiB encoded invocation-response limit. Error and stderr previews
are bounded separately. A successful process may still conclude that a review
is on hold; execution status is not an approval verdict.
`expert` keeps text output unless `--json` is explicit; non-interactive agent
invocations default to JSON.
Text mode prints answers only on success; partial failed answers remain in the
artifact and are available through `runs read`.

`runs read` pages by original byte offset, not by line. The default is 8192
source bytes, with a maximum of 32768 and a 256 KiB encoded-response ceiling.
UTF-8 boundary adjustments and invalid-byte replacements are reported; the
underlying bytes are unchanged. Follow `next_command` rather than calculating
an offset from decoded text. Parts include `result`, `request`, `stdout`,
`stderr`, `manifest`, `result-json` and `evidence`. `inspect --files` opts into
a paged file inventory. Automatic enumeration stops after 10,000 directory
entries; `walk_truncated: true` marks an incomplete inventory. The artifact
path remains available for targeted filesystem access.
Retrieval needs no model call or provider credentials.

## The small public surface

The preferred form is model-first. Hatch infers the provider from the alias:

```bash
hatch opus "Review this diff"
hatch neon "Review this branch"
hatch carbon "Review this branch"
hatch hydrogen "Review this branch"
hatch astra "Review this branch"
hatch grok "Review this branch"
hatch deepseek "Fix the failing tests"
hatch glm-5.3-flash "Fix the failing tests"
```

The explicit provider forms remain valid when they make a call easier to read:

```bash
hatch claude opus "Review this diff"
hatch bedrock opus "Review this diff"
hatch bedrock fable "Review this diff"
hatch codex astra "Review this branch"
hatch gemini neon "Summarize this code"
hatch cursor gemini-4-carbon "Summarize this code"
hatch opencode-go deepseek "Fix the failing tests"
hatch openrouter deepseek "Fix the failing tests"
hatch openrouter glm-5.3-flash "Fix the failing tests"
```

| Command | What it uses |
| --- | --- |
| `hatch claude <haiku\|sonnet\|opus\|fable\|fable-5.2>` | Local Claude Code CLI login (David's personal subscription) |
| `hatch bedrock <opus\|sonnet\|fable\|astra\|sol\|terra\|luna>` | Claude Opus/Sonnet 5.5, Fable 5.2 and OpenAI GPT-6.x on Zeta's AWS Bedrock account, run by Pi (Fable by Oh My Pi) |
| `hatch codex <astra\|sol\|terra\|luna>` | OpenAI coding models on the personal OpenAI account (ChatGPT/Codex subscription or API key); the Zeta route is `hatch bedrock` |
| `hatch cursor <grok|kimi-k3|gemini-4-carbon>` | Local Cursor Agent CLI login (Zeta-account Cursor subscription) for Grok, Kimi, and Zeta Gemini work |
| `hatch gemini <neon\|carbon\|hydrogen>` | Google Antigravity CLI (`agy`) with `gemini-4-{neon,carbon,hydrogen}-medium` on the personal Google AI Ultra subscription |
| `hatch opencode-go <deepseek>` | Pi with the OpenCode Go plan (`deepseek` = V4.1 Flash; bare `hatch deepseek` runs this) |
| `hatch openrouter <deepseek\|glm-5.3-flash>` | Pi with an OpenRouter model alias (`deepseek` = V4.1 Flash 1017, pinned to the DeepSeek upstream) |
| `hatch expert` | One synchronous OpenAI Responses API consultation |

The model aliases are intentionally small and opinionated. For raw or
backend-specific options, use `hatch --advanced-help`.
`hatch neon`, `hatch carbon`, and `hatch hydrogen` (or `hatch gemini <alias>`)
select the personal Google AI Ultra route via `agy`; bare `hatch gemini`
requires an explicit model, and the retired `argon` alias is rejected. Zeta
Gemini work uses `hatch cursor gemini-4-carbon`, which has no bare shorthand;
pass another raw Cursor model ID with `--model` to choose a different supported
Cursor variant.

`hatch gemini <neon|carbon|hydrogen>` runs Google's own Antigravity CLI (`agy`),
so the agent loop, tools, and model selection are Antigravity's rather than Pi's
or Oh My Pi's.

`opus` targets Claude Opus 5.5 through the local Claude Code CLI; the retired
`opus-5` alias is rejected. `sonnet` targets Claude Sonnet 5.5 the same way.

### Personal versus Zeta Anthropic calls

Anthropic models have two routes, chosen by who pays:

- **Personal work** (Zerg, Longhouse, personal infrastructure): `hatch opus` /
  `hatch claude <alias>`. This uses the local Claude Code login on David's Max
  subscription and strips Bedrock, API-key and OpenRouter environment.
- **Zeta or other employer work**: `hatch bedrock opus` / `hatch bedrock sonnet`.
  This runs `amazon-bedrock/global.anthropic.claude-{opus,sonnet}-5-5` through
  Pi (default) or Oh My Pi on AWS SSO profile `zh-ml-mlengineer`
  (`us-east-1`). Hatch checks `aws sts get-caller-identity` first and prints the
  `aws sso login --profile zh-ml-mlengineer` command when the session expired.

The Bedrock aliases have no bare shorthand, so `hatch opus` can never reach the
employer account by accident. Bedrock never falls back to the subscription, and
the subscription route never falls back to Bedrock.

### Personal versus Zeta Gemini calls

Gemini has two routes, chosen by who pays:

- **Personal work** (Zerg, Longhouse, personal infrastructure): `hatch neon`,
  `hatch carbon`, or `hatch hydrogen` (or `hatch gemini <neon|carbon|hydrogen>`).
  Each runs `gemini-4-<alias>-medium` through Google's Antigravity CLI (`agy`) on
  David's personal Google AI Ultra subscription. Antigravity model ids carry the
  reasoning tier, so Hatch surfaces `medium` and rejects `--reasoning-effort`
  instead of passing an override that would conflict.
- **Zeta or other employer work**: `hatch cursor gemini-4-carbon`. This runs
  Cursor's `gemini-4-carbon-medium` through the local Cursor Agent CLI on the
  Zeta-account Cursor subscription.

The Cursor alias has no bare shorthand, so `hatch neon|carbon|hydrogen` can never
reach the employer account by accident. Neither route falls back to the other.

### Where each model lives, and who pays

Each surface bills a different account:

| Surface | Account | Surfaced models |
| --- | --- | --- |
| `claude` | Personal Claude Max subscription (Claude Code login) | haiku, sonnet, opus, fable, fable-5.2 |
| `bedrock` | Zeta AWS Bedrock, SSO profile `zh-ml-mlengineer` | Claude Opus/Sonnet 5.5, Claude Fable 5.2 (`fable`, explicit only) and OpenAI GPT-6.2 Astra, GPT-6.2 Sol, GPT-6.1 Terra, GPT-6 Luna |
| `codex` | Personal OpenAI account (ChatGPT/Codex subscription, or an OpenAI API key) | astra, sol, terra, luna (plus `nano`, `mini`) |
| `cursor` | Zeta-account Cursor subscription | grok, kimi-k3, gemini-4-carbon |
| `gemini` | Personal Google AI Ultra subscription (Antigravity CLI) | neon, carbon, hydrogen |
| `opencode-go` | OpenCode Go flat-rate plan | deepseek |
| `openrouter` | OpenRouter balance | deepseek, glm-5.3-flash (explicit only) |

Zeta's Bedrock account serves both Anthropic Claude and OpenAI models, so the
bare OpenAI aliases resolve to `hatch bedrock`:

```bash
hatch terra "Review this branch"        # amazon-bedrock/global.openai.gpt-6.1-terra
hatch bedrock terra "Review this branch"  # same route, explicit
hatch codex terra "Review this branch"  # personal OpenAI account instead
```

`astra` targets `gpt-6.2-astra` and `sol` targets `gpt-6.2-sol` on both
Bedrock and the personal account (GPT-6.2 exists only as Astra and Sol; checked
2026-12-04 against the Zeta Bedrock inference profiles and the personal
account's model list); `terra` targets `gpt-6.1-terra`
(fast and efficient: visual reasoning, precise computer use, and writing); and
`luna` targets `gpt-6-luna`. GPT-5.6 Sol, Terra, and Luna are no longer
surfaced. Astra and Sol default to `medium` reasoning and support
`low|medium|high|xhigh|max` (not `none`); Terra and Luna support all documented
efforts, including `none` and `max`.

### Which agent runtime runs the model

Callers name the surface (who pays) and the model; Hatch picks the runtime.
Claude runs on Claude Code, Cursor on `cursor-agent`, Gemini on Antigravity
(`agy`), and every Bedrock, Codex, OpenCode Go and OpenRouter model on Pi,
except `bedrock fable`, which runs on Oh My Pi because Pi's Bedrock requests
for Fable 5.x are refused on Zeta's account. There is no harness flag. Hatch writes a per-run `models.json` for any surfaced
model newer than the installed Pi's catalog, so an old Pi never blocks a
current alias. The run manifest's backend field records the runtime that ran.

Every surfaced agent receives a bounded-run instruction: stay within the task,
investigate proportionally, and return a concise answer rather than silently
turning a one-shot call into an open-ended session. The contract does not ban
nested Hatch calls: when a task authorizes bounded parallel or independent
subwork, an agent may launch a small number of child Hatch runs. Each child
needs a narrow scope and deadline; the parent must continue with partial
results instead of waiting forever, and recursion needs explicit authorization.

Reasoning effort is a Hatch run policy, not inherited provider session state.
Every model with an effort setting defaults to `medium`, or to `high` when it
has no `medium` (DeepSeek V4.1 Flash and GLM 5.3 Flash offer only
`low|high|max`). Each model accepts only the efforts it has and Hatch refuses
the rest before launch: `hatch deepseek --reasoning-effort medium` is a config
error that names `low, high, max`. `hatch catalog --json` lists every model's
`efforts` and `default_effort`. Hatch records the effort, whether it came from
the default or the user, and whether the provider supports it in both the run
manifest and JSON result.

For Pi and Oh My Pi models Hatch writes the full reasoning level map
(`internal/provider/efforts.go`) into the per-run `models.json` and always
passes `--thinking`. Both are needed: Pi rounds a level a model lacks up to the
next one it has, so DeepSeek asked for `medium` would run at `high`, and a run
without `--thinking` takes the user's Pi `defaultThinkingLevel`.
`TestPiSendsTheDeclaredEffort` runs the installed Pi against a fake provider
and checks the effort that goes out for every level. Cursor and Antigravity
have no effort setting and refuse `--reasoning-effort`; Gemini's tier is part
of the Antigravity model id. Unknown OpenAI models require an explicit effort
before Hatch launches them.

`luna` at `xhigh` is the one model/effort pair that opts into OpenAI Fast mode
(`service_tier=priority`), which is billed above standard rates. Every other
run stays on the default tier. Pi receives the tier as a `service_tier` sampling
parameter in the per-run `models.json`, which also carries aggregator routing
pins and models missing from Pi's catalog, and Oh My Pi receives
`--service-tier priority`, so the choice never depends on local provider
configuration. The raw Codex backend has no equivalent and stays on the
standard tier.

Every run sees the same setup as a normal launch of its CLI: the user's
instructions, skills, hooks and config. Raw Codex uses the user's own
`CODEX_HOME`; Hatch passes its key as `CODEX_API_KEY`, which `codex exec` bills
instead of a stored ChatGPT login, and runs it ephemerally.
Pi and Oh My Pi receive per-run `PI_CODING_AGENT_DIR` and
`PI_CODING_AGENT_SESSION_DIR` paths that link the user's config, disable native
session persistence for one-shot runs, and record their JSON event streams in
the Hatch artifact.

`hatch runs gc` is deliberately narrower than evidence retention. It removes
old per-run provider config installations (including those from the retired OpenCode harness) and caches that were never declared
as evidence. It skips nonterminal runs and runs containing a `.hatch-pin` file;
without `--apply` it only measures and reports.

## Quick start

Hatch is a Go binary. Build it from a checkout:

```sh
git clone git@github.com:cipher982/hatch.git
cd hatch
go build -o ./hatch ./cmd/hatch
./hatch --help
```

Hatch deliberately relies on the provider tools and accounts you already use.
Install and authenticate the relevant native CLI first:

- `claude` for the Claude surface
- `cursor-agent` for Cursor
- `pi` for the Bedrock, Codex, OpenCode Go and OpenRouter surfaces, and `omp`
  for `hatch bedrock fable`
- `agy` for the Gemini surface (Google Antigravity CLI)
- an `OPENAI_API_KEY` for Codex and Expert, or an `OPENROUTER_API_KEY` for
  OpenRouter; Cursor login or `CURSOR_API_KEY` for Cursor

Then make a call. When stdout is not a terminal, Hatch automatically emits one
JSON result, making it convenient for scripts and agent callers:

```sh
./hatch codex sol -C "$PWD" --json "Summarize the architecture" | jq .output
```

To make the reasoning choice explicit:

```sh
./hatch codex astra --reasoning-effort high "Review the risky parts of this change"
```

Use the doctor after installing or upgrading Cursor or Pi. It checks the
configured model aliases against the locally available provider catalogs:

```sh
./hatch doctor --json
```

## Credentials and safety

Hatch does not own a secret manager. For credentialed providers it resolves, in
order:

1. an explicit `--api-key`;
2. the corresponding environment variable; or
3. an explicitly configured external credential helper.

The helper is an executable named by `HATCH_CREDENTIAL_HELPER`, or by the
owner-only pointer at `${XDG_CONFIG_HOME:-$HOME/.config}/hatch/credential-helper`.
It receives a tiny JSON request on stdin and returns the secret only to Hatch.
Secret values are passed to the child provider environment and are not written
to manifests, artifacts, logs, or recovery commands. The full protocol is in
[docs/credential-helper-protocol.md](docs/credential-helper-protocol.md).

Provider invocations are intentionally non-interactive and permission-bypassed.
Treat Hatch like any other unattended coding agent: give it a scoped working
directory and a prompt whose tool authority you are willing to grant.

## Following up on a run

Every result carries a run id and a `follow_up` command. To act on what an
investigation found, resume it:

```sh
hatch deepseek "Why does the parking lot spin outward?"               # run id in the result
hatch --resume <run-id> "Now implement and verify the fix"            # same model, same directory
hatch sonnet --resume <run-id> "Implement the fix"                    # different model, same account
```

The new run starts with the earlier task and answer as context, so it behaves
the same on every provider; nothing depends on the provider keeping a session.
Model, reasoning effort and working directory are inherited unless
named. A run on a Zeta surface (Bedrock,
Cursor) cannot be continued on a personal one, or the reverse.

## What Hatch is not

If this is all you need:

```sh
pi --print --model <model> "<prompt>"
```

you probably do not need Hatch. It adds policy, provider aliases, durable local
evidence, and a uniform machine-readable result around that call. Those are
valuable for automated or nested agent runs, but they are not free complexity.

Hatch is also deliberately not:

- a general-purpose agent framework or background job system;
- a persistent runtime, scheduler, or MCP server;
- a promise that every provider keeps native session state: follow-ups replay the earlier request and answer from Hatch's own run store instead; or
- a portable substitute for provider subscriptions, API accounts, or their
  native CLIs.

## Development

```sh
go test ./... -count=1
go test -race ./... -count=1
go vet ./...
go test ./... -run Contract -count=1
```

The implementation is contract-tested around provider process behavior,
durable-artifact ordering, redaction, timeouts, cancellation, and legacy
migration fixtures. The design and its trade-offs are recorded in
[docs/durable-run-contract.md](docs/durable-run-contract.md).

## Status

Hatch is actively dogfooded but remains an opinionated personal workflow tool.
Provider CLIs, models, and aliases drift quickly; run `hatch doctor` after an
upgrade, and expect the project to favor a small dependable surface over broad
provider coverage.
