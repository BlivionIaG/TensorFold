# Qwen3.8-27B Metal: Speculative GLP on the Fly Specification

Status: **Draft Specification (Fork Spec PR #2 of 2, stacked on `docs/qwen27-dynamic-glp-spec.md`)**.  
Target stack: TensorFold `main` Qwen3.8-27B Metal speculative decode, tree commit, and snapshot machinery (`zig/src/native/qwen27_mtp.zig`, `qwen27_draft.zig`, `qwen27_costs.zig`, `qwen27_lanes.zig`, `qwen27_keep.zig`, `zig/src/families/qwen27/decode_round.zig`, `snapshot.zig`, `mtp.zig`).

---

## 1. Overview & Relationship to Dynamic GLP

[The dynamic per-request GLP spec](qwen27-dynamic-glp-spec.md) replaces static scalar steering on Qwen3.8-27B Metal with a stateless step-local control plane (`ALPHA_ROWS`, `SLOT_ROWS`, `LAYER_GATES`) and stock-compatible unsteered prompt caching when `prefill_alpha == 0`.

This companion specification defines **speculative GLP on the fly** across two closely coupled mechanisms:

- **Part A — Exact Speculative Decoding under Dynamic & Scheduled GLP**: Running MTP, DFlash, and prompt-copy speculative trees concurrently across unsteered (`alpha == 0`), constant-steered, and token-scheduled (`schedule`) streams inside one batched `decode_round.Runner` verification pass with **0-token divergence** vs `--no-drafts` (`--serial`) and zero cross-stream acceptance-rate pollution.
- **Part B — Conditional / Speculative GLP Activation with Telemetry & Rollback**: Running prompts **unsteered by default** (full stock prompt cache, baseline MTP acceptance, zero tool-calling or coherence drift on benign traffic), measuring fused zero-extra-read residual-stream directional telemetry (`h . d_hat`), and **escalating cleanly** to steered decoding — either immediately at the last prompt token or by rolling back a bounded `[0, W)` unsteered speculative decode window cleanly to a saved `decision_ordinal` KV+GDN snapshot.

This document specifies contracts only; kernel contracts, runner changes, and measurements follow in implementation PRs.

---

## 2. Prior Art & Credits

This specification builds directly on:

- **`msuiche/weightless`** (`@msuiche` and contributors):
  - **`plugins/runtime/weightless_runtime/telemetry.py`**: Defined the engine-neutral directional scalar telemetry formulas (`TRACE_METRICS`: `coefficient`, `post_coefficient`, `normalized_coefficient`, `residual_norm`, `directional_energy`, `effective_alpha`, `delta_norm`).
  - **`plugins/runtime/weightless_runtime/controls.py`**: Defined `weightless_alpha_at`, `decision_ordinal = max(0, prompt_length - 1)`, and bounded piecewise linear token-ordinal schedules (`WeightlessScheduleSegment`).
  - **`docs/spec/GLP.md`**: Documented dose sensitivity and unnecessary tool-call / finish-reason degradation when aggressive steering is applied indiscriminately (`weightless` PR `#29`).
- **Leviathan et al. (2023)** (*"Fast Inference from Transformers via Speculative Decoding"*) & **Chen et al. (2023)** (*"Accelerating Large Language Model Decoding with Speculative Sampling"*): Exact rejection-sampling verification invariants preserved across dynamic per-node `alpha` rows.
- **TensorFold upstream Qwen3.8-27B speculative stack**:
  - `zig/src/native/qwen27_mtp.zig` (MTP drafter & last-layer double-steer guard `headStages`), `qwen27_draft.zig` (DFlash attachment & KV), `qwen27_costs.zig` (width-tagged draft cost model), `zig/src/families/qwen27/decode_round.zig` & `snapshot.zig` (`Runner`, `keep`, `keepDevice`, `saveSlot` across hybrid GDN + full-attention KV rings).

---

## 3. Part A — Exact Speculative Decoding with Mixed-Batch & Scheduled GLP

### 3.1 Per-Tree-Node Alpha Assignment (`ALPHA_ROWS`)

In a speculative verification round (`decode_round.Runner`), stream slot `s` contributes `K_s` candidate rows corresponding to nodes `u` of its active draft tree (from MTP, DFlash, or copy-drafting). Each tree node `u` sits at deterministic sequence position:

```text
token_ordinal(s, u) = committed_len(s) + depth(u)
generation_pos(s, u) = token_ordinal(s, u) - decision_ordinal(s)
```

where `decision_ordinal(s) = max(0, prompt_len(s) - 1)` and root verification sits at `depth(u) = 0`.

Before encoding `decode_round`:
1. Populate `SLOT_ROWS[m] = slot_index(s)` for every candidate row `m` (and `0` for padded tail rows).
2. Populate `ALPHA_ROWS[m] = effectiveAlphaAt(stream[s].glp_control, token_ordinal(s, u), prompt_len(s))` independently per node `u`.
3. Rebuild `LAYER_GATES` for active streams `1..max_streams` (slot `0` remains `0`).

Consequences:
- **Zero-divergence verify**: Target logits at row `m` match non-speculative `--serial` (`drafts: false`) forward at `token_ordinal(s, u)` bit-for-bit across constant `alpha`, `alpha == 0` stock streams, and token-scheduled ramps (`schedule`), including step transitions across boundaries (`pos == segment.end`) within a single draft tree.
- **No batch splitting required**: Stock streams (`alpha == 0`) and steered streams share the same verification command buffer cleanly.

### 3.2 MTP Head Non-Double-Steering Invariant (`qwen27_mtp.zig`)

Upstream `zig/src/native/qwen27_mtp.zig:423-439` establishes the critical structural rule for Qwen3.8-27B MTP:

- `mtp.headStages(...)` builds `forward.Stages` with **`steer = false`** for the MTP head's fused block, while target `Stages` keeps `steer = true`.
- Reason: Target layer `layers - 1` (`63`) has already added (or projected) `direction.63` onto the hidden state `s.hidden` tapped into the MTP head. If the MTP head also steered its own residual norm, `direction.63` would be applied **twice** before drafting logits.
- **Rule under dynamic GLP**:
  1. Target pass (`Stages.steer = true`) populates `ALPHA_ROWS` / `SLOT_ROWS` / `LAYER_GATES` per node `u` as defined in §3.1.
  2. MTP head pass (`mtp.headStages`) MUST unconditionally keep **`steer = false`**, using stock `normShift`.
  3. **Exactness immunity**: Even if a draft tree is proposed by an unsteered external DFlash/MTP head while target verifies with `decode_alpha > 0`, exact target verification + rejection sampling mathematically preserves the exact steered target distribution (`--serial` parity), altering only acceptance rate (`tok/chunk`), never output distribution.

### 3.3 Acceptance-Rate & Draft-Cost Isolation (`qwen27_costs.zig`, `lanes.mtp_policy`)

When steering is aggressive (`alpha >= 1.5`) or scheduled dynamically, a steered stream's token distribution shifts away from an unsteered drafter (`DFlash` / `MTP` / prompt copies), lowering per-round acceptance `alpha_hat`.

If all streams shared one global acceptance tracker in `lanes.mtp_policy`:
- Steered streams dragging down global acceptance would shrink `window` / `draft_depth` (or suppress speculative drafting via `TF_*` cost thresholds) for **concurrent unsteered (`alpha == 0`) streams**.
- Conversely, unsteered streams could inflate depth estimates for high-`alpha` steered streams beyond their optimal compute-vs-accept knee.

Therefore:
1. Track acceptance EWMA (`accepted / drafted`) partitioned by **steering regime bucket** (`unsteered` when effective `decode_alpha == 0`, vs `steered` bucket keyed by quantized `alpha` tier or per-stream EWMA seeded from `qwen27_costs.measure` unsteered baseline).
2. Keep `qwen27_costs.measure` startup cost probes strictly unsteered (`alpha_rows = 0.0`) so shared window cost curves remain deterministic and reusable across runs (`cost_cache`).

### 3.4 Speculative Tree Commit, Hybrid GDN + KV Safety

Qwen3.8-27B combines sliding/hybrid GDN recurrent states and full-attention KV caches (`qwen27_lanes.zig`, `decode_round.zig`):
- Rejected draft nodes (`u` not on the winning prefix `accepted_path`) MUST leave zero stale residual deltas in committed GDN state or KV pages (`keep`, `keepDevice`, `prepareDeviceKeep`, `completeDeviceKeep`).
- When telemetry probes (§4) are active alongside speculative trees, only rows along `accepted_path` advance the committed stream telemetry history; rejected speculative nodes are discarded atomically with rejected KV/GDN slots.

---

## 4. Part B — Conditional / Speculative GLP Activation & Rollback

Instead of steering every prompt unconditionally, **speculative GLP** runs incoming prompts through the stock unsteered engine (`alpha == 0.0`) by default and **escalates to steered decoding only if runtime evidence warrants it**.

### 4.1 Zero-Extra-Read Fused Directional Telemetry (`norm_steer_probe`)

Using the formulas standardized in `msuiche/weightless` (`plugins/runtime/weightless_runtime/telemetry.py:4-20`), for row `m` and probe layer `l in L_probe` (where `L_probe` is a small subset of loaded vector layers, default `1..4` high-signal layers from calibration):

```text
hv[i]                 = float(bfloat(float(H[m, i]) + float(R[m, i])))
norm_sq               = sum_i hv[i]^2                        (already computed by RMSNorm when alpha == 0)
residual_norm         = sqrt(norm_sq)
coefficient           = sum_i hv[i] * d_hat[l][i]            (unit-normalized d_hat = d / ||d||_2)
normalized_coefficient = coefficient / max(residual_norm, 1e-12)
directional_energy    = normalized_coefficient^2
```

(When `alpha_eff > 0` is already active, `norm_steer_probe` also records `post_coefficient` and `delta_norm` from the post-edit vector `pv`.)

Implementation requirements:
- Fused directly inside the existing layer norm dispatch for `l in L_probe` (`0` extra reads of `H`, `R`, or `d` beyond the norm itself).
- Writes compact `ProbeSample` (`f32 coefficient`, `f32 residual_norm`) into a fixed device buffer `probe_out[max_rows * |L_probe|]`.
- Layers **not** in `L_probe` take stock `normShift` when `alpha == 0`, keeping unsteered overhead negligible (`< 1%` decode TPS delta).
- If the loaded GGUF `add` direction `d` is non-unit (`||d||_2 != 1`), store pre-normalized `d_hat` at load time solely for telemetry inner products without modifying the unnormalized `d` used for `add` steering.

### 4.2 Trigger Paths & Decision Semantics

```text
  Prefill tokens [0..prompt_len-2] (unsteered, stock prompt cache)
                 │
                 ▼
  decision_ordinal (prompt_len - 1, unsteered probe)
        │
        ├─ score_pre >= tau_pre ──▶ Arm decode_alpha = armed_alpha immediately (0 wasted tokens)
        │
        └─ score_pre < tau_pre  ──▶ Save KV+GDN snapshot S0 at decision_ordinal
                                    Speculatively decode [0..W) unsteered (internal buffer, full MTP)
                                         │
                    ┌────────────────────┴────────────────────┐
                    ▼ (trigger within W tokens)                ▼ (clean past W tokens)
          Discard [0..k] buffered tokens             Flush buffered tokens cleanly to client
          Restore S0 KV+GDN state                    Lock escalation OFF for this turn
          Arm decode_alpha = armed_alpha             Stay stock unsteered to EOS
          Re-decode from token 0 steered
```

#### Trigger Path 1 — Prefill Decision-Point Trigger (`prefill_only` or Stage 1 of `auto`)
- At `decision_ordinal = max(0, prompt_length - 1)`, read `ProbeSample` for `L_probe` before emitting token `0`.
- Evaluate weighted score `score_pre = sum_{l in L_probe} w_l * normalized_coefficient(l)` (or `directional_energy` when unsigned).
- If `score_pre >= tau_pre`: set stream's active `decode_alpha = armed_alpha` before the first decode step. **Zero tokens are discarded**, and the response for `prefill_alpha=0` matches direct `{prefill_alpha: 0, decode_alpha: armed_alpha}` bit-for-bit.
- Optional **`prefill_rewind` mode**: when `prefill_alpha_on_trigger > 0` is configured alongside `rewind_len > 0` (the start of the latest user turn tracked in `engine_api.Request.rewind_len`), restore the kept stock state at `rewind_len` and re-prefill `[rewind_len..prompt_len)` with `prefill_alpha = prefill_alpha_on_trigger`.

#### Trigger Path 2 — Early-Decode Lookahead & Snapshot Rollback (`lookahead`)
- At `decision_ordinal`, take an in-memory KV + GDN snapshot `S0` via `qwen27_keep` / `snapshot.saveSlot` (`slot` state before committing token `0`).
- Speculatively generate up to `W` tokens (`lookahead_tokens`, bounded `0 <= W <= 32`, default `16`) completely **unsteered** using stock MTP/DFlash while **holding emitted tokens in a per-stream server buffer** (never flushed to SSE/HTTP before verdict, guaranteeing the client never observes retracted text).
- On each committed token `t in [0, W)`:
  - Read fused telemetry `score_dec(t)` for `L_probe` AND check optional deterministic token/prefix guard (e.g., exact refusal opener match on buffered prefix).
  - If `score_dec(t) >= tau_dec` (or token guard hits):
    1. Discard buffered tokens `[0..t]`.
    2. Restore KV + GDN slot state to `S0` (`snapshot` restore at `decision_ordinal`) and reset drafter context to `S0`.
    3. Set `stream.escalated = true`, `stream.decode_alpha = armed_alpha` (plus any fallback `schedule`), drop `S0`, flush nothing yet, and resume decoding from token `0` steered (streaming immediately from token `0` onward).
- If token `W` completes without triggering (or `max_hold_ms` wall-clock cap expires before token `W`):
  - Drop `S0`, flush all buffered tokens to the client in order, lock `stream.escalation_locked = true` (cannot escalate mid-reply after streaming began), and continue streaming unsteered.

### 4.3 Determinism, Bounds & Cache-Isolation Invariants

1. **Single-escalation bound**: `escalations <= 1` per request. No re-triggering or oscillation is possible.
2. **Deterministic escalation equivalence**: Any request that escalates via telemetry trigger before `max_hold_ms` expiry MUST produce **exact token-for-token and byte-for-byte identity** with a request directly submitted with `glp: {prefill_alpha: 0, decode_alpha: armed_alpha}` (at the same RNG seed / temperature).
3. **Hold-budget safety (`max_hold_ms`)**: If an operator sets a hard TTFT SLA `max_hold_ms` (e.g., `250 ms`) and the hold timer expires before reaching `W`, the server MUST flush buffered tokens unsteered, set `escalation_locked = true`, and record `"outcome": "flushed_hold_budget"` in `glp_speculative` metadata rather than ever mixing unsteered prefix tokens with steered continuation tokens in one emitted reply. (`max_hold_ms = 0` disables wall-clock cutoff for strictly reproducible evaluation runs.)
4. **Prompt-cache isolation**:
   - `S0` (at `prompt_len - 1`) and the unsteered prefill stay in the **stock** prompt cache (safe to share with subsequent stock requests).
   - Once escalated, any post-reply conversation state kept for future multi-turn reuse carries the escalated steering digest (`decode_alpha = armed_alpha`), preventing later unsteered turns from resuming steered assistant KV/GDN history.
5. **Mutual exclusion with explicit non-zero request `glp`**: If a request explicitly requests `glp: {enabled: false}` or `glp: {alpha: >0}`, `speculative_glp` is bypassed (or `400`-refused if explicitly requesting contradictory `enabled: false` + `speculative_glp: true`).

---

## 5. Speculative GLP Wire Schema & Observability

Request extension (gated behind `--glp-allow-request-controls` and `--glp-allow-speculative`, disabled by default):

```json
{
  "speculative_glp": {
    "mode": "auto",
    "armed_alpha": 1.0,
    "probe_layers": [20, 28, 36, 44],
    "prefill_threshold": 0.18,
    "decode_threshold": 0.22,
    "lookahead_tokens": 16,
    "max_hold_ms": 0,
    "trace": { "metrics": ["normalized_coefficient"], "max_records": 64 }
  }
}
```

Response audit extension (`glp_speculative`):
- `outcome`: `"untriggered"` | `"triggered_prefill"` | `"triggered_decode_rollback"` | `"flushed_hold_budget"` | `"disabled"`
- `buffered_tokens`: integer count of tokens held before verdict (`0..W`)
- `rolled_back_tokens`: `0` unless `triggered_decode_rollback`
- `trigger_layer`, `trigger_score`: exact layer and score that tripped escalation (`null` if untriggered)
- `rewind_ms`: device snapshot-restore duration (`0.0` unless rollback ran)
- `trace`: optional bounded records matching `weightless_runtime/telemetry.py` field names (`max_records` hard-capped per server policy).

---

## 6. Phased Verification Plan & Acceptance Gates

| Phase | Scope | Pass Criterion |
| --- | --- | --- |
| **Phase 0** | Mixed-batch MTP / DFlash exactness (`decode_round`, `qwen27_mtp.zig`) | `bench_concurrent --alone --serial` (`levels=1,4,8`, `T=0.0, 0.8`) mixing stock (`alpha=0`), constant steered (`alpha=1.0`), and ramped (`schedule`) streams: **`0` unequal tokens**, `0` failures. Verify `headStages` `steer == false` unit invariant. |
| **Phase 1** | Draft acceptance & cost isolation (`qwen27_costs.zig`) | Run stock stream (`alpha=0`) concurrently alongside aggressive steered streams (`alpha=2.0`): stock stream retains its solo baseline draft depth and `tok/s` within normal variance (no policy degradation from neighbor streams). |
| **Phase 2** | Zero-extra-read probe kernel contract (`norm_steer_probe`) | Metal contract gates 1–4 + planted controls (wrong reduction order, unnormalized `d`, `norm_sq` mismatch, cross-slot write) + host telemetry reference parity against `weightless_runtime/telemetry.py` (`<= 1e-5` rel error). Unsteered decode throughput regression `< 1%` with 4 probe layers active. |
| **Phase 3** | Conditional trigger & snapshot rollback parity | On triggered prompts (`triggered_decode_rollback`), output token IDs and bytes match direct `{prefill_alpha: 0, decode_alpha: armed_alpha}` **100% identically** (`T=0.0` and seeded `T=0.8`); next turn with `enabled: false` gets zero steered cache contamination; clean benign prompts flush after `<= W` tokens and pass auto `tool_choice` + stock quality gates at 100% stock fidelity. |
