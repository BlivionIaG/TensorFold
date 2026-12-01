# Per-request control vectors on Qwen3.8-27B (Metal)

This design note specifies opt-in per-request toggle and strength (`alpha`)
overrides for additive (`add`) GLP control vectors on a single loaded
Qwen3.8-27B Metal checkpoint. It extends the startup-only mechanism documented in
[control-vectors.md](control-vectors.md) so a server can keep a vector armed and
serve unsteered (`alpha == 0`) and steered (`alpha > 0`) requests side by side in
the same batch without restarting or duplicating weights.

Status: implemented and qualified on Qwen3.8-27B Metal (`norm_steer.metal`,
`--glp-allow-request-alpha`, `--glp-alpha-max`, `glp_alpha`, host tests, Metal
kernel contract, and device receipts).

## Scope

One focused behavioral addition to the existing Qwen3.8-27B Metal steering path:

- Keep a validated `add` vector loaded once at startup while allowing per-request
  `glp_alpha` overrides behind an opt-in server flag (`--glp-allow-request-alpha`).
- Guarantee 0-ULP bit-for-bit stock parity when `alpha == 0` and isolate prompt
  and disk cache identities when `alpha > 0`.

Explicitly out of scope for this change:

- Non-additive modes (`project` remains refused as documented in
  [control-vectors.md](control-vectors.md)).
- Per-request layer subsets, prefill/decode phase splits, token-ordinal schedules,
  and third-party request wrapper schemas (`vllm_xargs`).
- Speculative or telemetry-triggered activation.
- Derived direction files or task-specific benchmarks (the engine ships the
  mechanism only).

## Server CLI and startup policy

Matches the opt-in pattern established by `--cfg-gamma` and
`--cfg-allow-request-gamma` in `zig/src/server/drama_cfg.zig`:

- `--glp FILE`: unchanged; loads and validates one `add`-only GGUF/GLP file once
  at startup. All validation rules in [control-vectors.md](control-vectors.md)
  remain in force.
- `--glp-allow-request-alpha`: boolean opt-in flag (`native = true`,
  `advertised = steers`, i.e., macOS Metal only). Off by default; omitting it
  preserves existing server behavior completely.
- `--glp-alpha VALUE`: server default strength.
  - Without `--glp-allow-request-alpha`: must remain finite and `> 0` (unchanged).
  - With `--glp-allow-request-alpha`: finite `>= 0` is accepted, including `0`
    for armed-idle startup (vector resident on device, requests unsteered unless
    they pass `glp_alpha`).
- `--glp-alpha-max VALUE`: finite upper bound (`> 0`) for per-request `alpha`
  when `--glp-allow-request-alpha` is set. If omitted while `--glp-alpha > 0`,
  defaults to `--glp-alpha`; if `--glp-alpha 0` is set, `--glp-alpha-max` must
  be supplied explicitly so no unbounded strength is ever accepted.
- Startup logs continue to report the escaped file path, file SHA-256, tensor
  digest, layer coverage, default `alpha`, and (when enabled) that request
  overrides are allowed within `[0, alpha_max]`.

## HTTP request surface

Applies to `/v1/chat/completions`, `/v1/completions`, and the translated endpoints
that pass engine fields (`anthropic_translate.zig`, `responses_translate.zig`,
alongside `cache_salt`):

- Optional top-level field: `glp_alpha` (`number | null`).
  - Omitted or `null`: uses the server default `alpha`.
  - `0` (canonicalized from `-0.0` to `+0.0`): disables steering for this request.
  - Finite `(0, alpha_max]`: applies that fp32 `alpha` across all layers covered
    by the loaded `--glp` file.
- Fail-closed validation (`HTTP 400`, matching existing request errors):
  - Sent when `--glp` is not loaded or `--glp-allow-request-alpha` is off.
  - Non-numeric, `NaN`, `Inf`, `< 0`, or `> alpha_max`.

## Engine and Metal kernel design

Extends the existing Qwen3.8-27B Metal steering path (`steer.zig`,
`norm_steer_gpu.zig`, `forward.zig`, `norm_steer.metal`) without adding a second
scheduler:

1. **Request propagation**: add `glp_alpha: ?f32 = null` to
   `zig/src/core/engine_request.zig`. Resolve effective canonical fp32 `alpha`
   before dispatching lane rounds (no state retained across finished requests).
2. **Per-row Metal kernel**: replace scalar `constant float& ALPHA [[buffer(9)]]`
   in `zig/kernels/metal/qwen27/norm_steer.metal` (or add a row-indexed variant
   registered alongside it) with `const device float* ALPHA_ROWS [[buffer(9)]]`
   read at index `m`:
   - Keep `#pragma clang fp contract(off)` and
     `const float step = a * d; const float v = step == 0.0f ? hv[i] : (hv[i] + step);`.
   - When `ALPHA_ROWS[m] == +0.0f`, `step == 0.0f`, so `v = hv[i]`, preserving
     `-0.0` and guaranteeing 0-ULP bit-for-bit equality with stock `normShift`.
   - Account for `tail_from` row slicing in `zig/src/families/qwen27/forward.zig`
     so the final norm reads `ALPHA_ROWS + t.t0` matching `t.at(..., h)`.
3. **Stateless per-step buffer rebuild**: build a device buffer containing one
   fp32 `alpha` per active row for the current batch step (prompt chunks,
   decode rows, and draft/verify rows such as DFlash2/MTP), leaving the loaded
   `steer.Plan` immutable so one request never leaks state into another slot.
4. **All-zero fast path**: when every active row in the step has `alpha == 0.0f`,
   call `m.kernels.normShift` directly instead of `norm_steer.encode`, so
   unsteered batches pay zero steering kernel cost.
5. **Unsteered server path**: when `--glp` is omitted, `model.steer == null` and
   neither dispatch nor memory layout changes.

## Prompt cache, disk cache, and execution witness

- **Prompt cache (`cache_salt.zig` / `engine_api.Request`)**:
  - `alpha == 0.0f`: uses the unmodified stock prompt cache key, so unsteered
    requests share cached stock prefixes.
  - `alpha > 0.0f`: mixes domain tag `"qwen27-glp-v1"`, `file_sha256`, and
    `fp32_bits(canonical(alpha))` into the request's cache identity so steered
    and stock (or differently scaled) prompt/KV/GDN states never collide.
- **Disk cache (`zig/src/native/qwen27_disk.zig`)**:
  - Preserves the existing rule that steered runs key by `(file_sha256, alpha)`,
    while `alpha == 0.0f` uses the unsteered identity.
- **Execution witness (`zig/src/native/qwen27_witness.zig`)**:
  - Remains refused whenever `--glp` is loaded (unchanged).

## Attribution

- `weightless` (`@msuiche` and contributors): `docs/spec/GLP.md` at commit
  `b181a07d` defines the container contract TensorFold implements;
  `plugins/runtime/weightless_runtime/controls.py` and
  `plugins/vllm/weightless_steer/control_plane.py` established the bounded
  per-request `alpha` policy and stateless step-local `alpha_rows` buffer pattern.
- `llama.cpp` (`--control-vector`): originated the GGUF `direction.N` convention.

## Qualification checklist (required for upstream code PR)

Before opening an upstream pull request implementing this specification on
`ashhart/TensorFold`, the code PR must follow `CONTRIBUTING.md`,
`docs/pr/SKILL.md`, and `.github/pull_request_template.md`:

1. **Issue and overlap check**: check issue/gate status with
   `atc check ISSUE --json` if applicable, and run `atc overlap --json` after
   the final rebase.
2. **Host tests and hygiene**:
   - New host tests (CLI validation matrix for `--glp-allow-request-alpha` and
     `--glp-alpha-max`, request `glp_alpha` bounds and HTTP 400 errors, and
     cache-key isolation) shown failing before the change and passing after.
   - `zig build test test-golden`, `zig build dev-tools`,
     `zig fmt --check build.zig zig`, `git diff --check`.
   - `tools/zig/lean_check.py` on base and head with `0` new findings.
3. **Metal kernel contract**:
   - Register the per-row `norm_steer` kernel in `docs/kernel-contract.md` /
     `registry.zig` across served widths and row counts, replacing or alongside
     the scalar-alpha kernel.
   - Planted controls covering contracted FMA, `-0.0` corruption when
     `alpha == 0.0`, and cross-row contamination failing red as planted.
   - Run `zig build kernel-contract -Dcpu=apple_m1` and target Metal chips
     (M1-M5), pasting the complete `SUMMARY` line and explicitly listing any
     chips not run.
4. **Device receipts on the same machine, checkpoint, and settings (`main` vs branch)**:
   - Default unsteered path (`--glp` omitted) and armed-idle path (`--glp` with
     `alpha == 0`) equal `main` token-for-token with no regression in decode or
     cold prompt speed (`bench_openai.py`, `bench_cache.py --require-cold`).
   - Mixed concurrent batch (`bench_concurrent.py --alone --serial` mixing
     `glp_alpha = 0` and `glp_alpha > 0` streams) matches solo stock and solo
     steered token hashes identically.
   - With `--drafter` (DFlash2/MTP), `draft: true` matches `draft: false`
     token-for-token across both `alpha == 0` and `alpha > 0`.
