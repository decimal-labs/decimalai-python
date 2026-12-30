# Releasing decimalai

How a new version of the `decimalai` package reaches PyPI. Releases are cut by maintainers with
push access; this file documents the process so a contributor can see what a change has to survive.

> **PyPI is append-only.** A version number can never be reused, overwritten, or re-uploaded — even after
> you "delete" a release. If you ship a mistake, the only remedy is a *new* version. Treat the publish as
> irreversible.

## How publishing works

Publishing from CI via PyPI Trusted Publishing is the **intended end state**, and
`.github/workflows/publish.yml` already implements it correctly: a published GitHub Release is the
trigger, the workflow exchanges a short-lived OIDC identity against a publisher row naming this repo,
`publish.yml`, and the `pypi` environment — no token anywhere — and PyPI records an attestation
automatically. That path is better than a laptop upload for two reasons that are not matters of taste:
the tag *is* the trigger (so a shipped version can never be untagged), and provenance is free.

**It has one precondition: GitHub Actions must actually run for this repo.** As of 2026-08-24 it
**does** — a full CI run on `5b01c13` executed all ten jobs with real steps — so the OIDC path is the
one to use. Check which regime you are in before you cut anything (see below); this section is a
policy with a switch, not a standing preference, and the switch has been thrown once already in each
direction.

### The precondition, and how it was met

This repository is **public**, and public repositories get Actions minutes that are not billed. That
is what unblocked CI here: while this repo was private, every job died in about two seconds with
`steps=0`, because org billing had lapsed and private repos consume billable minutes. The public
flip cleared it without any billing change — the same reason the OIDC path already worked on
`decimalai-mcp 0.1.3`, `agentversion 0.2.3`, and `skillevaluation 0.7.1`, all of which were public
first.

So the precondition is met, and the OIDC path is available. **Corrected 2026-09-05: it has been
used.** Eight GitHub Releases have been cut from this repository — v0.10.3 (2026-08-17) through
v0.13.2 (2026-09-05) — and `publish.yml` uploads by Trusted Publishing on `release: published`.
PyPI's integrity endpoint answers 200 for the latest release of all four packages, so the
attestations are there. The "watch the first one" caution is spent.

If Actions ever stops starting again — jobs failing in seconds with `steps=0` — check org billing
before changing any workflow file. The give-away is that the reason appears only in the check-run
annotation (`gh api /repos/{owner}/{repo}/check-runs/{id}/annotations`), not in the job log.

### Check which regime you are in — before cutting a release

The failure reason is **not** in `gh run list` (which just says `failure`) and **not** in the job logs
(there are none). It appears only in the check-run *annotations*:

```bash
run=$(gh run list -R decimal-labs/decimalai-python -w CI -L1 --json databaseId -q '.[0].databaseId')
job=$(gh api repos/decimal-labs/decimalai-python/actions/runs/$run/jobs -q '.jobs[0].id')
gh api repos/decimal-labs/decimalai-python/check-runs/$job/annotations -q '.[].message'
```

- Prints *"The job was not started because recent account payments have failed or your spending limit
  needs to be increased"* → **precondition unmet.** Publish locally with `scripts/release.sh`, then
  tag by hand.
- Prints nothing and jobs run real steps → **precondition met.** Run the local live-LLM gate, then cut
  the GitHub Release and let CI upload.

> **Diagnostic worth remembering.** A CI job that fails in a few seconds with **zero steps executed and
> no logs** has not run your tests — `.jobs[].steps` is an empty list, and the log API returns
> `BlobNotFound` because nothing ran to produce any. That is an infrastructure failure, not a test
> failure; the annotations command above is what tells you *which* infrastructure failure. Don't spend
> release attempts debugging a red test that passes in a clean venv on every supported Python.

### What the local path costs

Both costs are real, and both are why this reverts to CI as soon as the precondition is met:

- **No attestation.** A `twine` upload from a laptop cannot produce one — but that is the cost of the
  fallback, not the current state. **Corrected 2026-09-05:** of 38 published `decimalai` files, **18**
  carry provenance: `0.4.0`'s wheel and sdist (2026-06-08) plus every release from `0.10.3` through
  `0.13.2`, all uploaded by `publish.yml` over OIDC. The unattested files are `0.3.0` and
  `0.5.0`–`0.10.2`, the laptop-upload era — `pypi.org/integrity/decimalai/<v>/decimalai-<v>-py3-none-any.whl/provenance`
  answers 404 for those and 200 for the rest. (The PyPI publisher row for this repo is therefore
  configured correctly.)
- **Tagging is best-effort and fails quietly.** `scripts/release.sh` attempts `gh release create` as
  its last step with stderr suppressed, and treats failure as non-fatal because the upload already
  happened. When it fails you get a shipped, untagged version. **Corrected 2026-09-05: the repo now
  has nine tags** — `v0.10.0`, `v0.10.3`, `v0.10.4`, `v0.11.0`, `v0.11.1`, `v0.12.0`, `v0.13.0`,
  `v0.13.1`, `v0.13.2`, i.e. one per release since 0.10.3. The gap below is history, not the current state, and
  it is the reason the verify-the-tag step stays:
  - **0.10.2** — on PyPI (uploaded 2026-08-15), never tagged;
  - **0.10.1** — never tagged *and never uploaded*; it has a CHANGELOG entry and a "Release 0.10.1"
    commit but no artifact on PyPI, so the version was skipped entirely.

  **So after a local publish, verify the tag exists and create it yourself if it doesn't.**

### The gates

The live-LLM gate is local in **both** regimes — CI has no provider keys and no backend, so it can
never make real model calls. Only the *upload* moves.

| Gate | Where | Checks | Blocks the release? |
|---|---|---|---|
| **Live-LLM** | **Local — `scripts/release.sh`** | real model calls through a clean-room wheel | yes — always run before publishing, in either regime |
| **No-model** | CI — `publish.yml` `test` job | unit + contract tests on Python 3.10–3.12 | yes — Actions runs again as of 2026-08-24, so this gate is live. |
| **Conformance board** | CI — `publish.yml` `conformance-graded` job | the hermetic adapter matrix actually GRADED the adapters | yes, since `f606bc1` — `publish` declares `needs: [test, conformance-graded]`. **Corrected 2026-09-05: a red conformance board DOES block a publish now.** ⚠ The job reads the check-run for that commit. Since `a13203b` (2026-09-05) it **waits** on a run that is still `in_progress` — polling every 20 s for up to 20 minutes — so cutting the Release while the conformance matrix is still running no longer skips the publish. Two cases are still fatal: a commit with **no** conformance run at all (fails immediately, and waiting cannot help), and a run still unfinished after the 20-minute deadline — `gh run rerun --failed` recovers the second. |

> **Run the no-model suite yourself anyway — `scripts/release.sh` does not.**
> The script's step 2 only builds the wheel and smoke-tests it (import, `__version__`, CLI); it never
> invokes `pytest`. CI covers this now, but the release script alone does not, and CI's copy skips the
> conformance marker. Do it before publishing:
>
> ```bash
> pytest tests/ -q      # expect: NNNN passed, NN skipped
> ```
>
> Verified 2026-08-16 on Python 3.12: `1414 passed, 23 skipped, 192 deselected in 19.62s`. Note that
> `uv run --extra dev pytest` currently fails to resolve (the `adk` and `crewai-tests` extras pin
> incompatible `opentelemetry-api` ranges), so use an environment that already has the test deps.
> This is one gate CI would give you across 3.10/3.11/3.12 for free — a local run covers only your
> interpreter.

## Prerequisites (for the local live gate)

1. [`uv`](https://docs.astral.sh/uv/) installed (the script uses `uv build` and `uv run`).
2. `gh` installed and authenticated (`gh auth status`) — the script cuts the Release with it.
3. A **running DecimalAI backend** the gate can send traces to. Point `DECIMAL_BACKEND_URL` at it
   (default `http://localhost:8000`).
4. A provider key exported in your environment — `GEMINI_API_KEY` and/or `OPENAI_API_KEY`.
5. The **live-gate harness**, which builds a clean-room wheel and drives it against real models. It is
   maintainer-only tooling and is not part of this repo; point `DECIMAL_RELEASE_GATE_DIR` at your
   checkout of it. Without it, `scripts/release.sh` stops and tells you to either set that variable or
   pass `SKIP_LIVE_LLM_GATE=1` (see below).

   **Point it at the harness repo's ROOT — the directory whose `Makefile` defines
   `release-gate-cleanroom` — not at the `release_gate/` folder inside it** (corrected
   2026-09-05). The script only checks that the path is a directory, so the deeper path passes
   that check and then dies later at the `make` step, which has no target there:

   ```bash
   export DECIMAL_RELEASE_GATE_DIR=/path/to/harness-checkout   # the Makefile lives here
   ```

   Two more things that surprise people about the harness: its cleanroom target sources
   `backend/.env`, which **overrides a `GEMINI_API_KEY` you exported yourself**; and since 2026-09-05
   the script reads the gate's own verdict, not just its exit code — a run that SKIPPED a phase exits
   0 and is labelled `pass-with-skips`, and only a clean `pass` releases. `ALLOW_GATE_SKIPS=1` is the
   deliberate override, and it prints which phase never ran.

## Versioning model

The package version lives in **two places that must match**:

| Number | Lives in |
|---|---|
| `version` | `pyproject.toml` |
| `__version__` | `decimalai/__init__.py` |

Bump **both** to the same SemVer string. You do not have to keep them in sync by eye — the release
script's clean-env smoke test imports the built wheel and asserts `decimalai.__version__` equals the
`pyproject.toml` version, so a mismatch fails the release before anything is published.

The package is pre-1.0 (`0.x`) while the API settles.

## Cutting a release

Only step 7, the publish, differs between the regimes. **Today the precondition is
met**, so: run the gate, then cut the GitHub Release and let `publish.yml` do the upload. The local
`scripts/release.sh` upload path is the fallback for when Actions is down, not the default.

1. **Pick the next version** (SemVer).
2. **Bump it in both places**: `pyproject.toml` `version` and `decimalai/__init__.py` `__version__`.
   `tests/test_audit_improvements.py::TestVersion::test_version_matches_pyproject` asserts the two
   *agree*, so bumping only one is caught. Do not "improve" that test into pinning the literal current
   version — it used to do exactly that, which made every release fail CI until someone remembered to
   edit the line, and it blocked the 0.9.1 cut in exactly that way.
3. *(Optional)* add a `CHANGELOG.md` entry — `## [X.Y.Z] — YYYY-MM-DD`. The script warns if a CHANGELOG
   exists without an entry for the version, but does not require one.
4. **If you touched the README**: make every link an **absolute** `https://github.com/...` URL — relative
   `./` links render broken on PyPI.
5. **Docs sync** (the docs site's source, ships with or right after the release):
   - add an `<Update>` entry to `changelog.mdx` — the page promises SDK release tracking;
   - if the release adds/changes CLI commands, update `sdk/cli.mdx`;
   - if `requires-python` changed, update the floor noted in `quickstart.mdx`, `faq.mdx`, and this
     repo's README;
   - if `decimalai/_frameworks.py` changed since the last release, regenerate the framework tables
     in `sdk/python/frameworks.mdx`: `python3 scripts/check_generated_framework_tables.py --write`
     in decimalai-docs, with this release's checkout beside it. This repo's suite holds that page
     to the registry of the release its `changelog.mdx` names newest (the release's tag, or this
     tree while the release is untagged), so the SDK lands on main without the page, and the
     page waits for the release.
6. **Commit and push** the release commit. The script refuses to release a commit that is not on the
   remote (otherwise `gh` would tag the wrong revision).
7. **Publish**, per the regime you confirmed above:
   - **Actions blocked (the fallback)** — run the release script from the repo root, then verify the
     tag landed:
     ```bash
     ./scripts/release.sh
     ```
   - **Actions healthy (today — use this one)** — use the script for its gates only. It has no
     gate-only flag: run it, let
     the live-LLM gate go green, then answer anything other than `yes` at the
     `Type 'yes' to publish:` prompt, which aborts before the upload (`Aborted — nothing released.`).
     Then cut the Release, which is the trigger:
     ```bash
     gh release create "v$VERSION" --generate-notes   # CI uploads via OIDC and attests
     ```
8. **Sync the platform** once PyPI serves the version (`pypi.org/pypi/decimalai/$VERSION/json`
   answers 200). The platform repo follows this package's latest `vX.Y.Z` tag in two places: the
   dashboard's framework snippets (`frontend/src/lib/generated/frameworks.json`) and the SDK its
   backend tests drive (the `decimalai==X.Y.Z` pin in `backend/pyproject.toml`'s dev extra). Its
   `scripts/lint_doc_invariants.py` fails every platform land and deploy until both match the new
   tag. One script updates both. From the root of a platform checkout, with this repo checked
   out beside it as `../decimalai-python`:
   ```bash
   git -C ../decimalai-python fetch --tags                        # the new tag, if it was cut elsewhere
   python3 scripts/sync_framework_registry.py                     # writes frameworks.json, bumps the pin
   uv pip install --python backend/.venv/bin/python "decimalai==$VERSION"
   make test                                                      # the backend against the new SDK
   ```
   Commit both files and land them. That `make test` is the first run of the backend's SDK tests
   against this release: a removed or renamed public API breaks them here (0.20.0's removal of
   `project=` broke seven). Fix those callers in the same change.
9. **Raise the production check's library version.** A scheduled check of the live service installs a
   pinned `decimalai`, so it goes on testing the old release until someone moves the pin. Set it to
   `$VERSION`, and run the check once.

### What the script does

In order — cheap checks first, so a trivial error never wastes model budget:

1. resolves the version and refuses to proceed if it already exists on PyPI, if `vX.Y.Z` is already
   tagged, or if HEAD is not on the remote;
2. builds the wheel, runs `twine check`, and smoke-tests the built wheel (import, `__version__`, and the
   `decimalai` CLI) in a throwaway environment;
3. runs the **live-LLM release gate** (see prerequisite 5) — a clean-room wheel, installed as a user
   would install it, exercised against **real models**;
4. pauses for a typed `yes`, then **uploads to PyPI with `twine`**, verifies
   `pypi.org/pypi/<name>/<version>/json` returns 200, and finally tags **GitHub Release `vX.Y.Z`** at the
   current commit. A failure to tag is reported but is NOT fatal — the package is already published at
   that point.

The `twine upload` is the irreversible step. `twine` itself refuses if the version already exists, so a
re-run after a partial failure is safe.

**Step 4's tag is the half that silently doesn't stick** (`gh release create` runs with stderr
suppressed). Always confirm it afterwards, and create it by hand if it's missing:

```bash
git fetch --tags origin && git tag -l "v$VERSION"          # expect: v<version>
gh release create "v$VERSION" --generate-notes             # if the tag is absent
```

Creating that Release also fires `publish.yml`. While Actions is billing-blocked the run fails
instantly with zero steps — that is cosmetic here, not a failed publish; the package is already live.
Once Actions works again, the run is a genuine no-op because the version already exists on PyPI.

## Providers the live gate exercises

By default the gate runs **OpenAI and Anthropic**, the two funded keys. The Gemini key is out of
prepaid credit (HTTP 402 since 2026-09-29) and its cells fail rather than skip, so it is left out.
Add it once it is funded:

```bash
RELEASE_GATE_PROVIDERS="openai anthropic google" ./scripts/release.sh
```

Provider-native frameworks are only tested against their own model (`openai_agents` → OpenAI,
`claude_agent_sdk` → Anthropic, `adk` → Gemini); generic frameworks are tested against every provider
in the run. Every release since 0.22.1 ran with `--providers openai anthropic`. One exception: the
binding test's `adk-openai` cell runs ADK on an OpenAI model through LiteLLM, which pins `openai<3`,
so the gate runs it in the openai2 venv (its "openai (openai2)" row) whenever OpenAI is in the run.

## Skipping the live gate

The live-LLM gate needs the harness from prerequisite 5 and at least one provider with quota. Two cases
leave you without it: you don't have the harness, or **every** provider is quota-blocked
(`429 RESOURCE_EXHAUSTED` from Gemini *and* OpenAI — easy to hit on a free tier's 20-requests/day limit).
For those there is an explicit escape hatch:

```bash
SKIP_LIVE_LLM_GATE=1 ./scripts/release.sh
```

> **Never pipe `yes` into this script.** The confirmation prompt is not the only thing reading stdin:
> twine's token prompt reads it too, so `yes | ./scripts/release.sh` answers the token prompt with
> `yes` and the upload 403s. Type the word.

This bypasses **only** the real-model T2 check (step 3). The cheap structural gates — step 1
(version/tag/remote) and step 2 (build, `twine check`, clean-env import + CLI + `__version__` parity) —
**always** run, and the typed-`yes` confirmation still gates the irreversible publish. Use it sparingly:
the SDK then ships without live-provider validation, so reserve it for changes that don't touch
provider/runtime behavior (routing-id plumbing, schema/typing, docs) or for a hotfix that can't wait for
quota to reset. Prefer a real gate run once quota clears. The script prints a loud warning and records
the skip in its output.

## Manual fallback

`scripts/release.sh` is the supported path. If you must upload by hand, you need a PyPI API token in
`~/.pypirc` (`chmod 600`, never commit it):

```ini
[pypi]
  username = __token__
  password = pypi-<your-token-here>
```

```bash
rm -rf dist && uv build
uvx twine check dist/*
uvx twine upload dist/*        # PERMANENT — cannot be undone
# verify (the version endpoint updates fastest; expect 200):
curl -s -o /dev/null -w '%{http_code}\n' https://pypi.org/pypi/decimalai/<version>/json
```

A manual upload skips every gate — run `./scripts/release.sh` instead wherever you can.

## Notes & gotchas

- **Check links logged out.** README badges, `examples/` Colab links and docs-site cards that point
  at `github.com/decimal-labs/decimalai-python` should be verified in a signed-out browser, not your
  own — a link that resolves for you can still be broken for everyone else.
- **PyPI cache lag.** The top-level `https://pypi.org/pypi/decimalai/json` can stay cached on the previous
  version for a minute or two after upload; the version-specific `.../<version>/json` endpoint reflects
  new releases almost immediately. The top-level `releases` map lags much longer — it can omit a version
  that shipped days ago. For an authoritative version list use the simple index:
  `curl -H 'Accept: application/vnd.pypi.simple.v1+json' https://pypi.org/simple/decimalai/`.
- **Checking whether a release got an attestation.** The `provenance` field in the PyPI JSON API is
  **not** a reliable signal — it reads `null` even for files that demonstrably have one. Use the
  integrity endpoint, which returns 200 when an attestation exists and 404 when it does not:
  ```bash
  curl -s -o /dev/null -w '%{http_code}\n' \
    https://pypi.org/integrity/decimalai/<version>/decimalai-<version>-py3-none-any.whl/provenance
  ```
- **Trusted Publisher setup.** Because the project already existed on PyPI before the workflow did, the
  OIDC publisher has to be attached by hand under PyPI → *Manage* → *Publishing* (workflow `publish.yml`,
  environment `pypi`).
