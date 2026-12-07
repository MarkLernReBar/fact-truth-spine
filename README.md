# fact-truth-spine

**Prevent AI research pipelines from promoting prompt-injected HTML, fabricated quotes, stale snapshots, or frozen-fixture tests into accepted facts and live provider claims.**

`fact-truth-spine` runs on Python 3.11+ with zero runtime dependencies. It pairs active-HTML content sanitization and four prompt-injection detectors with exact `normalized_text[start:end]` offset verification, deterministic UUIDv5 receipt spines, append-only fact revisions in memory or SQLite, and SHA-256 credential-bound provider certification.

[![CI](https://github.com/MarkLernReBar/fact-truth-spine/actions/workflows/ci.yml/badge.svg)](https://github.com/MarkLernReBar/fact-truth-spine/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
![Tests: 37 passed](https://img.shields.io/badge/tests-37%20passed-brightgreen)
![Dependencies: stdlib only](https://img.shields.io/badge/deps-stdlib%20only-brightgreen)
[![License: MIT](https://img.shields.io/badge/license-MIT-lightgrey)](LICENSE)

## Why standard approaches break

| Failure mode | What naive setups do | What fact-truth-spine guarantees mechanically |
| --- | --- | --- |
| Prompt injection inside scraped web pages | Pass raw HTML or stripped text straight into model prompts alongside system instructions. | `sanitize_content` strips active tags (`script`, `style`, `iframe`, `object`, `noscript`, `template`, `embed`), enforces byte, depth, and node caps, detects four injection classes (`instruction_override`, `role_impersonation`, `secret_exfiltration`, `tool_override`), rejects injection-only payloads, and wraps mixed content inside `untrusted_content.v1` JSON. |
| Hallucinated or script-hidden citations | Store a URL and a paraphrased quote without proving the exact span survived normalization in the hashed source bytes. | `sanitize_evidence` resolves every cited quote against NFC-normalized lookup text into canonical `<locator>::normalized_text[start:end]` offsets plus SHA-256 `quote_hash`. Any vanished or fabricated quote fails closed with `content_integrity_failed` (`requested_quote_missing_after_sanitization`). |
| Unaudited fact overwrites and silent conflicts | Mutate a single `facts` row in place and treat re-ingested stale snapshots as fresh. | `compile_fact_sheet` emits append-only `AcceptedFactRevision` records linked to validated spans, policy decisions, and source-anchored validity windows. `select_current_fact` resolves revisions plus `FactInvalidation` rows and raises `CurrentFactConflictError` on duplicate current revisions. |
| Non-deterministic logs and retry drift | Assign random UUIDs per retry and drop failed stage traces, making replay audits impossible. | Every stage emits a `ComponentReceipt` whose `receipt_id` is a deterministic UUIDv5 over `(organization_id, campaign_id, run_id, stage_id, component_id, attempt, input_digest)`. `validate_receipt_spine` rejects missing parents, cross-tenant links, cycles, and conflicting replay payloads. |
| Calling mocked adapter tests live quality proof | Ship green unit tests against frozen JSON fixtures and claim live behavioral quality across providers. | `build_provider_certification_scope` binds a complete 126-episode reconciled live matrix to an opaque `sha256:` `credential_configuration_ref` without exposing secret bytes, keeps every `frozen_response` row at `behavioral_quality_certified=False`, and rejects promotion in `validate_provider_certification_scope`. |

## Verify in 30 seconds

Run the offline demo, test suite, linter, and type checker with Python 3.11+ and zero API keys:

```bash
git clone https://github.com/MarkLernReBar/fact-truth-spine.git
cd fact-truth-spine
python3 -m pip install -e ".[dev]"

# Offline proof: HTML active-node stripping, exact normalized spans,
# 4-node UUIDv5 receipt spine in SQLite, vanished-quote refusal, and live certification
PYTHONPATH=src python3 examples/demo.py

# Full test, lint, and type-check gates
PYTHONPATH=src python3 -m pytest -q
ruff check src tests examples
mypy src --ignore-missing-imports
```

Captured output from `PYTHONPATH=src python3 examples/demo.py`:

```text
1. sanitizing HTML with hidden <script> and inline prompt injection
  ok    stripped <script> active node, detected instruction_override, wrapped untrusted JSON
2. verifying exact normalized offset span and compiling AcceptedFactRevision
  ok    resolved canonical span https://example.test/northstar::normalized_text[0:57]
  ok    compiled AcceptedFactRevision (value=240 employees) with 4-node UUIDv5 spine
3. proving fabricated or vanished quote fails closed
  ok    script-hidden/fabricated quote failed closed with content_integrity_failed
4. SHA-256 credential-bound provider certification
  ok    bound 126 live episodes to sha256:7c9ece71a964597b... without leaking credential bytes
  ok    refused promoting frozen anthropic adapter conformance to live behavioral quality

DEMO PASSED: HTML sanitization, exact spans, UUIDv5 spine, fail-closed quotes, cert
```

## Architecture

Untrusted source bytes cross five deterministic verification boundaries before any fact enters the current view or any provider matrix receives certification.

```mermaid
flowchart LR
    Raw["Raw HTML / JSON / Text<br/>+ SHA-256 content_hash"]
    San["sanitize_evidence<br/>strip active HTML, tag 4 injection classes<br/>resolve ::normalized_text[start:end]"]
    Val["validate_candidate_claims<br/>verify hash, locator, quote_hash, subject"]
    Adj["adjudicate_claim<br/>unit, freshness, conflict escalation"]
    Comp["compile_fact_sheet<br/>AcceptedFactRevision + retention bounds"]
    Store["TruthSpineStore<br/>InMemory or SQLite + UUIDv5 receipt spine"]

    Raw --> San
    San -->|"quote vanished"| Fail["content_integrity_failed"]
    San -->|"untrusted_content.v1"| Val --> Adj --> Comp --> Store
```

### Content sanitization and prompt-injection guards

`sanitize_content` verifies the SHA-256 hash of raw UTF-8 bytes before any normalization runs, rejects NUL bytes and disallowed MIME parameters, and enforces `ContentSanitizerLimits` (`max_input_bytes`, `max_output_chars`, `max_depth`, `max_nodes`, `max_json_key_chars`).

- HTML parsing strips `script`, `style`, `iframe`, `object`, `noscript`, `template`, and void `embed` nodes while tracking real nesting depth without counting HTML void tags.
- Strict JSON parsing rejects duplicate keys and non-finite numbers (`NaN`, `Infinity`) and outputs sorted JSON-path lines.
- Four regex classes detect `instruction_override`, `role_impersonation`, `secret_exfiltration`, and `tool_override`. Payloads whose every non-empty line triggers a marker fail closed with `injection_only_content`. Mixed payloads remain wrapped inside `untrusted_content.v1` JSON with location-only `InjectionMarker` coordinates, and `safe_observability()` never includes raw source text or matched phrases.

### Exact offset spans and deterministic UUIDv5 receipts

`sanitize_evidence` resolves every `RequestedEvidenceQuote` against NFC-normalized lookup text into an `AgentEvidenceSpan` with locator `<source_locator>::normalized_text[start:end]` and `quote_hash`. If a quote lived inside a stripped `<script>` block or was fabricated, sanitization fails closed with `content_integrity_failed`.

Each pipeline function (`sanitize_evidence`, `resolve_entity`, `validate_candidate_claims`, `adjudicate_claim`, `compile_fact_sheet`, `guard_gap_action`) returns a `StageResult` pairing its typed output with an immutable `ComponentReceipt`. `receipt_id` is derived deterministically via UUIDv5 from `component_idempotency_key`, and `validate_receipt_spine` enforces parent existence, identical tenant and run scope, parent completion before child start, acyclicity, and payload agreement on replay.

### Append-only facts, source-anchored freshness, and stores

`source_anchored_evidence_window` anchors `observed_at` and `valid_until` to the source's observation timestamp rather than ingestion time, preventing stale snapshots from resetting their freshness clock on re-import. `delivery_field_decision` distinguishes reusable fields (`REUSE`), expired or zero-window fields (`REVERIFY`), and compliance policy fields (`RECHECK_POLICY`, never served from cache).

`TruthSpineStore` defines a persistence-neutral contract with two zero-dependency reference implementations, `InMemoryTruthSpineStore` and `SQLiteTruthSpineStore`. Both enforce idempotent writes, reject conflicting payloads under existing IDs, record append-only `FactInvalidation` rows, and resolve current values through `select_current_fact`.

### Credential-bound provider certification

`build_provider_certification_scope` separates live behavioral certification from frozen adapter conformance:

- `credential_configuration_ref` hashes `(organization_id, id, provider, model, simple_model, encrypted_api_key)` into an opaque `sha256:` reference while redacting the key from `CredentialConfig.__repr__` and output payloads.
- Live behavioral certification requires an exact reconciled episode count (`tenant_count * case_count * repeat_count`, default `2 * 21 * 3 = 126`), completed status, positive request counts, and valid opaque `sha256:` operation references.
- Every `adapter_conformance` entry carries `evidence_kind="frozen_response"` and `behavioral_quality_certified=False`. `validate_provider_certification_scope` raises `ProviderCertificationError` if any frozen entry claims behavioral certification or omits required `excluded_claims`.

### Layout

```text
src/fact_truth_spine/
  py.typed               PEP 561 typed marker
  types.py               enums, SpineContractError, CurrentFactConflictError, failure taxonomy
  sanitizer.py           sanitize_content, active HTML stripper, 4 injection detectors, ExactSpan
  contracts.py           EvidenceDocument, CandidateClaim, AcceptedFactRevision, ComponentReceipt
  compiler_contracts.py  AgentEvidenceSpan, FieldContract, FieldAcceptancePolicy, StageResult
  compiler_services.py   sanitize_evidence, validate_candidate_claims, adjudicate_claim, compile_fact_sheet
  certification.py       credential_configuration_ref, build/validate_provider_certification_scope
  store.py               TruthSpineStore, InMemoryTruthSpineStore, SQLiteTruthSpineStore
examples/
  demo.py                offline proof covering HTML injection, exact spans, UUIDv5 spine, and certification
tests/                   37 tests covering sanitizer, contracts, stores, services, and certification
.github/workflows/ci.yml ruff, mypy, pytest, demo, and wheel build on Python 3.11-3.14
```

<!-- PORTFOLIO_STACK_START -->
## Part of the Proof-Carrying Agents stack

Every repository under [`MarkLernReBar`](https://github.com/MarkLernReBar) replaces an agent guess with a mechanical proof.

| Layer | Repository | Mechanical guarantee |
| --- | --- | --- |
| Perception and decisions | [`decision-spec`](https://github.com/MarkLernReBar/decision-spec) | Selection over generation makes hallucinated citations unrepresentable |
| Perception and decisions | [`fact-truth-spine`](https://github.com/MarkLernReBar/fact-truth-spine) (this repo) | Prompt-injection sanitization, exact offset spans, UUIDv5 receipts, and credential-bound provider certification |
| Perception and decisions | [`evidence-web`](https://github.com/MarkLernReBar/evidence-web) | Per-hop DNS pinning and structural CAPTCHA guards block SSRF and fake empty results |
| Perception and decisions | [`mail-oracle`](https://github.com/MarkLernReBar/mail-oracle) | RFC 1035 DNS topology and a 4-tier colleague lattice replace blind email guessing |
| Perception and decisions | [`measured-osint-skills`](https://github.com/MarkLernReBar/measured-osint-skills) | Holdout-measured OSINT playbooks backed by stdlib identity and write guards |
| Tools, streams, and effects | [`langgraph-tenant-memory`](https://github.com/MarkLernReBar/langgraph-tenant-memory) | Transaction-local `SET LOCAL search_path` pools, zero-fallback tenant routing, and grant-monotonic 4-window memory mounts |
| Tools, streams, and effects | [`mcp-grant-proxy`](https://github.com/MarkLernReBar/mcp-grant-proxy) | Zero raw API keys inside the agent process via single-use HMAC-SHA256 grants |
| Tools, streams, and effects | [`agui-replay-ledger`](https://github.com/MarkLernReBar/agui-replay-ledger) | Crash-safe, tenant-isolated, hash-chained AG-UI stream replay in one SQLite file |
| Tools, streams, and effects | [`django-tenant-outbox`](https://github.com/MarkLernReBar/django-tenant-outbox) | Pre-effect authority checks and two-phase effect-once idempotency prevent double-charges |
| Evals and governance | [`agent-behavior-eval`](https://github.com/MarkLernReBar/agent-behavior-eval) | Paired A/B workspaces, negative controls, and null-replay calibration expose fake eval wins |
| Evals and governance | [`arch-check`](https://github.com/MarkLernReBar/arch-check) | AST import boundaries and repo-verified YAML claims block architecture drift in CI |
| Fleet operations | [`survive-cap`](https://github.com/MarkLernReBar/survive-cap) | Kaplan-Meier survival curves and SHA-256 snapshot seals stop 2.4x queue overbooking |
| Fleet operations | [`bb-change-gate`](https://github.com/MarkLernReBar/bb-change-gate) | Zero-LLM `flock` SHA-256 gate skips unchanged cron ticks at $0 |
<!-- PORTFOLIO_STACK_END -->

## License

MIT. See [LICENSE](LICENSE).
