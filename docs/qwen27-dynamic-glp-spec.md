# Qwen3.8-27B Metal: On-the-Fly Per-Request GLP Steering Specification

Status: **Draft Specification (Fork Spec PR #1 of 2)**.  
Target stack: TensorFold `main` Qwen3.8-27B Metal engine (`zig/src/families/qwen27/`, `zig/src/native/qwen27_*.zig`, `zig/kernels/metal/qwen27/`).

---

## 1. Overview & Motivation

TensorFold `main` already ships startup-time additive GLP steering for Qwen3.8-27B on Metal (documented in [control-vectors.md](control-vectors.md)):

- Container & policy reader: `zig/src/core/glp.zig`, `zig/src/core/glp_container.zig`
- Server CLI startup & refusal: `zig/src/server/glp_startup.zig` (`--glp FILE`, `--glp-alpha`, strict `alpha > 0` and `add`-only mode)
- Device plan & Metal kernel: `zig/src/families/qwen27/steer.zig` (`Plan`), `zig/src/families/qwen27/norm_steer_gpu.zig`, `zig/kernels/metal/qwen27/norm_steer.metal`
- Serving integration & disk cache identity: `zig/src/native/qwen27_steer_served.zig`, `zig/src/native/qwen27_served.zig`, `zig/src/native/qwen27_disk.zig`

Today, `--glp` fixes a single global scalar `alpha` across all layers in the loaded file for the lifetime of the server process. Disabling steering, changing `alpha`, or switching between stock and steered behavior requires restarting the server or loading duplicate weights.

This specification defines **on-the-fly per-request GLP control** on one loaded Qwen3.8-27B Metal checkpoint:

1. **Dynamic per-request toggle (`on` / `off`) and strength (`alpha`)** with **0-ULP bit-for-bit stock equivalence** when disabled (`alpha == 0.0`).
2. **Phase-split strength (`prefill_alpha`, `decode_alpha`), layer subsets (`layers`), and token-ordinal piecewise schedules (`schedule`)**, aligned with [`msuiche/weightless`](https://github.com/msuiche/weightless) Milestone 2 (`controls.py` / `control_plane.py`).
3. **Mode completeness**: `add` mode (upstream TensorFold path) and fork-gated `project` mode (`h <- h - alpha * (h . d_hat) * d_hat`, enabled only behind `--glp-allow-project`).
4. **Zero prompt-cache cross-contamination** between stock and prefill-steered requests, while allowing stock prompt prefixes (`prefill_alpha == 0`) to be reused safely for decode-steered replies.

This document specifies contracts only; implementation and kernel-contract qualification follow in subsequent code PRs. (Speculative decoding and conditional telemetry-triggered activation are specified in the stacked companion spec, `docs/qwen27-speculative-glp-spec.md`.)

---

## 2. Prior Art & Credits

This specification synthesizes prior research and open-source implementations:

- **`msuiche/weightless`** — Matt Suiche (`@msuiche`) and contributors (`@Thireus`, `@TysAIs`, `@loanengine99-jpg`, `@mgdowd`, `@robertelee78`, `@othexmr`, and Local Inference Lab):
  - **`docs/spec/GLP.md`**: Defined the GGUF Layer Projection (`glp.*`) metadata extension, strict fail-closed `glp.mode` (`project` | `add`) enforcement, rank-1 / rank-k container contract, and dose calibration with auto `tool_choice` and `finish_reason` gates (`weightless` PR `#29`).
  - **`IDEAS.md` (Item 3 — Milestone 2: Per-request controls)** and **`plugins/runtime/weightless_runtime/controls.py`**: Defined `WeightlessResolvedXArgs`, `WeightlessScheduleSegment`, server-bounded `alpha` policy windows, layer-subset parsing, and `vllm_xargs.weightless.controls` request validation.
  - **`plugins/vllm/weightless_steer/control_plane.py`**: Defined `WeightlessControlPlane` (`alpha_rows`, `slot_rows`, `layer_bank`, reserved slot 0, and step-local buffer rebuilds to prevent slot state leakage).
  - **`lanes/qwen/README.md`**: Documented Qwen3.8-27B post-layer residual reconstruction (`hidden_states + residual`), vector `Qwen3.8-27B-abliterated-cyber-GLP-49-L10-58-a1`, and sharp dose sensitivity (`alpha=1.0` removes refusal while `alpha=2.0` induces benign over-refusal and `alpha=4.0` degrades coherence).
  - **`CHANGELOG.md` (`glp-specv3-steerfix`)**: Documented the hazard where mutating a global scalar `alpha` to `0` on `off` broke subsequent re-arming until process restart — motivating stateless per-step rebuild from immutable loaded vectors.
- **Arditi et al. (2024)**: *"Refusal in Language Models Is Mediated by a Single Direction"* — established inference-time directional ablation and weight orthogonalization.
- **Luo et al. (ICML)** — [`g-luo/generative_latent_prior`](https://github.com/g-luo/generative_latent_prior) (*"Learning a Generative Meta-Model of LLM Activations"*), which introduced Generative Latent Priors (GLP); disambiguated here from `weightless`'s GGUF Layer Projection convention.
- **`llama.cpp`** (`--control-vector`, `cvector-generator`): Original GGUF `direction.<N>` convention adopted by both `weightless` and TensorFold.
- **Related runtime/weight-steering projects acknowledged by `weightless`**: [`heretic`](https://github.com/p-e-w/heretic) (Philipp Emanuel Weidmann), [`phantom-kv`](https://github.com/lordx64/phantom-kv) (Taha Karim / `@lordx64`), [`GCD`](https://github.com/cybersharkvin/gcd-authz) (Vince Ovando / Tantalus), and [`hf2q`](https://github.com/robertelee78/hf2q) (Robert E. Lee / IOActive).
- **TensorFold upstream contributors**: Merged the native Zig/Metal Qwen3.8-27B control-vector container, startup policy, fused `norm_steer.metal` kernel contract, and disk-cache identity (`zig/src/core/glp*.zig`, `zig/src/families/qwen27/steer.zig`, `zig/tests/contract/metal_qwen27_steer.zig`).

---

## 3. Supported GLP Modes & Armed-Idle Startup

### 3.1 `add` Mode (Upstream + Fork)

Given incoming residual pair `(H, R)` for a block output and direction `d = direction.<L>` (`f32[hidden]`):

1. Reconstruct post-layer BF16 residual matching unsteered `norm`:
   `hv[i] = float(bfloat(float(H[row, i]) + float(R[row, i])))`
2. Compute step with FP contraction disabled (`#pragma clang fp contract(off)`):
   `step = alpha_eff * d[i]`
3. Apply zero-preserving add (`v = (step == 0.0f) ? hv[i] : (hv[i] + step)`), then round `pv[i] = float(bfloat(v))` to `HO[row, i]` before RMSNorm and group sums `XS`.

When `alpha_eff == 0.0f`, `step == 0.0f` for every finite `d[i]`, preserving `hv[i]` (including negative zero `-0.0`) bit-for-bit identically to the stock unsteered `norm` kernel.

### 3.2 `project` Mode (Fork-Gated via `--glp-allow-project`)

Upstream TensorFold (`docs/control-vectors.md`) intentionally refuses `glp.mode = "project"`. On the fork, `glp.mode = "project"` MUST remain **refused unless** `--glp-allow-project` is explicitly passed at startup. When both `glp.mode == "project"` and `--glp-allow-project` are present:

1. **Load-time unit-norm & rank gate**:
   - Require `glp.rank == 1` (`glp.spec_version == 1` or `2` with rank 1; rank > 1 remains refused until a multi-direction extension is specified).
   - For every loaded `direction.<L>`, verify all elements are finite and Euclidean norm satisfies `|norm2(d) - 1.0| <= 1e-4` (fail-closed if non-unit, because projection is quadratic in `||d||`).
   - `alpha` is **never** folded into `d` at load time.
2. **Deterministic residual-stream projection (`#pragma clang fp contract(off)`)**:
   - Reconstruct `hv[i] = float(bfloat(float(H[row, i]) + float(R[row, i])))`.
   - If `alpha_eff == 0.0f`, skip projection math and keep `hv[i]` untouched (`0`-ULP stock equivalence, `-0.0` preserved).
   - Otherwise compute the dot product `coeff = sum_{i=0}^{hidden-1} hv[i] * d[i]` in fixed thread-lane order via `simd_sum` + deterministic ordered reduction over the threadgroup (`sq_parts`-style fixed reduction tree over `simdgroup_index_in_threadgroup`, no cross-warp atomic nondeterminism).
   - Apply `v = hv[i] - (alpha_eff * coeff) * d[i]` (separate multiply, no fused FMA across `(alpha_eff * coeff)` and `* d[i]`), round `pv[i] = float(bfloat(v))` to `HO[row, i]`, and feed RMSNorm + group sums `XS`.

### 3.3 Armed-Idle Startup (`--glp-alpha 0`)

On `main`, `--glp-alpha` refuses values `<= 0` (`zig/src/server/glp_startup.zig:53`). To serve a checkpoint with GLP loaded and ready for per-request activation while defaulting all requests without explicit `glp` controls to **stock unsteered**, the server adds:

- `--glp-allow-request-controls` (boolean flag, default `false`): permits requests to supply per-request `glp` controls when `--glp FILE` is loaded.
- When `--glp-allow-request-controls` is set, `--glp-alpha 0` is **accepted** as valid ("armed-idle": vector is validated, hashed, and uploaded to Metal device buffers at startup, but default request strength is `0.0`).
- Without `--glp-allow-request-controls`, `--glp-alpha` keeps `> 0` strictness and any request specifying `glp` controls is refused with HTTP `400`.
- Loaded `qwen27.steer.Plan` buffers (`ids`, `dirs`, `cover`) remain immutable after startup; per-step active alphas are supplied through separate per-step control buffers so toggling `off` (`0`) -> `on` (`> 0`) cannot lose the configured directions or strength (preventing `weightless`'s historical `glp-specv3-steerfix` under-dose regression).

---

## 4. Server CLI Policy, Wire Schema & Fail-Closed Validation

### 4.1 Server Startup Flags

| Flag | Type | Default | Meaning |
| --- | --- | --- | --- |
| `--glp FILE` | path | `null` | Load & validate GGUF v3 control vector (existing flag). |
| `--glp-alpha F` | f64 | `file.alpha_default` | Default server strength (`> 0`, or `>= 0` when `--glp-allow-request-controls` is set). |
| `--glp-allow-request-controls` | bool | `false` | Allow per-request GLP overrides (`on`/`off`, `alpha`, phases, `layers`, `schedule`). |
| `--glp-alpha-min F` | f64 | `0.0` | Minimum allowed per-request `alpha` (server policy floor). |
| `--glp-alpha-max F` | f64 | `4.0` | Maximum allowed per-request `alpha` (server policy ceiling; matches `controls.py`). |
| `--glp-allow-project` | bool | `false` | Fork-only gate allowing `glp.mode = "project"` vectors (upstream keeps `false`). |
| `--glp-compat-vllm-xargs` | bool | `false` | Optional compatibility parser mapping `vllm_xargs.weightless.controls` into native `glp`. |

Policy invariants at startup:
- `--glp-allow-request-controls`, `--glp-alpha-min`, `--glp-alpha-max`, and `--glp-allow-project` are Metal-engine flags on Qwen3.8-27B and fail closed with `--glp` requirements if misused.
- Reject non-finite bounds or `alpha_min < 0` or `alpha_max < alpha_min` or default `--glp-alpha` outside `[alpha_min, alpha_max]` when `--glp-alpha > 0`.

### 4.2 Request Wire Schema (OpenAI & Anthropic Endpoints)

Accepted on `/v1/chat/completions`, `/v1/completions`, `/v1/responses`, and `/v1/messages`:

```json
{
  "glp": {
    "enabled": true,
    "alpha": 1.0,
    "prefill_alpha": 0.0,
    "decode_alpha": 1.0,
    "layers": [10, 11, 12],
    "schedule": [
      { "start": 0, "end": 16, "start_alpha": 0.5, "end_alpha": 1.0 },
      { "start": 16, "end": 128, "alpha": 1.0 }
    ]
  }
}
```

Field semantics (matching `weightless_runtime/controls.py`):
- **Absent `glp`**: request uses server defaults (`enabled = (server_alpha > 0)`, `prefill_alpha = decode_alpha = server_alpha`, `layers = all loaded layers`, `schedule = []`).
- **`enabled: bool`** (optional, default `true` if `glp` object is present with any active field):
  - `enabled: false` sets effective `prefill_alpha = decode_alpha = 0.0`, `schedule = []`. Must NOT be combined with conflicting positive `alpha` / `prefill_alpha` / `decode_alpha` / `schedule` unless absent (fail closed `400` on contradictory fields).
- **`alpha: float`** (optional): sets base request alpha (overrides server default for both prefill and decode unless overridden by `prefill_alpha` / `decode_alpha`). `alpha == 0.0` is valid whenever `alpha_min == 0.0` and acts identically to `enabled: false`.
- **`prefill_alpha: float`**, **`decode_alpha: float`** (optional): independent strengths before vs. at/after `decision_ordinal = max(0, prompt_length - 1)`. Note carefully (per `controls.py` `weightless_alpha_at`): the **last prompt token** (`token_ordinal == prompt_length - 1`) produces the first sampled decode logit and therefore uses `decode_alpha` / schedule position `0`, while tokens `[0, prompt_length - 1)` use `prefill_alpha`.
- **`layers: int[] | string`** (optional): subset of loaded vector layer IDs (integer list or compact range string `"10-58"`).
- **`schedule: Segment[]`** (optional): piecewise token-ordinal intervals `[start, end)` relative to generated offset `generation_position = token_ordinal - (prompt_length - 1)`:
  - Either `{ "start": u32, "end": u32, "alpha": f32 }` (constant over `[start, end)`), OR `{ "start": u32, "end": u32, "start_alpha": f32, "end_alpha": f32 }` (linear ramp; requires `end - start >= 2` when `start_alpha != end_alpha`, evaluated at `frac = (pos - start) / (end - start - 1)`).
  - Tokens outside any segment fall back to `decode_alpha`.

### 4.3 Fail-Closed Refusal Rules (`HTTP 400`)

Every invalid request MUST be rejected before admission:
1. Request specifies `glp` (or `vllm_xargs.weightless` when compat flag enabled) when server started without `--glp`.
2. Request specifies `glp` when `--glp-allow-request-controls` is `false`.
3. Unknown keys inside `glp` or any `schedule[i]`.
4. Non-finite scalar (`NaN`, `Inf`), boolean masquerading as number/int, or alpha outside `[alpha_min, alpha_max]`.
5. `layers` contains duplicates, `<= 0`, `>= layers_total`, exceeds `max_layers`, or names any layer ID **not present** in the loaded GGUF file (prevents silently dropping requested layers).
6. `schedule` has `> 8` segments, `end <= start`, `end > context_window`, overlapping segments, or mixed `alpha` + `start_alpha`/`end_alpha` in one segment.
7. Contradictory `enabled: false` with non-zero alpha/schedule.
8. Unsupported combination with **execution witness** (`--witness`, `zig/src/native/qwen27_witness.zig`): witness already requires no steering (`wanted(o)`), and dynamically controllable servers remain excluded from stock execution witness paths unless steering is explicitly disabled.

### 4.4 `engine_api.Request` Representation

Add an optional field to `engine_api.Request` (`zig/src/core/engine_request.zig`):

```zig
pub const RequestControl = struct {
    pub const Segment = struct {
        start: u32,
        end: u32,
        start_alpha: f32,
        end_alpha: f32,
    };

    enabled: bool = true,
    prefill_alpha: ?f32 = null,
    decode_alpha: ?f32 = null,
    /// Ordered, deduplicated layer IDs subset of loaded vector; null means all loaded layers.
    layers: ?[]const u32 = null,
    schedule: []const Segment = &.{},
};
```

Default `glp: ?api.glp.RequestControl = null` preserves exact backwards compatibility for all engines other than Qwen3.8-27B Metal; engines without dynamic GLP support refuse non-null `req.glp` at admission.

---

## 5. Qwen3.8-27B Metal Control Plane & Kernel ABI

### 5.1 Step-Local Control Plane (`WeightlessControlPlane` Port in Zig)

Mirroring `plugins/vllm/weightless_steer/control_plane.py`, Qwen3.8-27B Metal allocates three small shared Metal buffers sized to the runner's `frame.capacity` (`max_rows`) and `max_streams`:

- **`alpha_rows`**: `f32[max_rows]` — effective `alpha` for every row `m` in the current forward pass (`prefill` or `decode_round`).
- **`slot_rows`**: `u32[max_rows]` — owning stream slot (`1..max_streams`) for row `m`; **`0` is reserved for pad / unassigned rows**.
- **`layer_bank`**: `u8[layers_total * (max_streams + 1)]` (or `f32` `0.0/1.0`) — per-`(layer, slot)` gate (`1` if `layer` is active for slot `s`, `0` otherwise). Slot `0` stays `0` (`alpha_rows[pad] = 0.0f`) so pad rows never pick up any direction.

Every forward pass (`forward.encode` / `decode_round`):
1. Clears `alpha_rows[0..rows]` to `server_default_alpha`, `slot_rows[0..rows]` to `0`, and rebuilds `layer_bank` columns for active streams in the step (zero cross-request stale state on slot reuse).
2. For each scheduled row `m` belonging to stream `s` at sequence ordinal `token_ordinal`:
   `alpha_rows[m] = effectiveAlphaAt(stream[s].glp_control, token_ordinal, stream[s].prompt_len)`
3. At block output `layer`, compute `effective_row_alpha = layer_bank[layer, slot_rows[m]] * alpha_rows[m]` inside the kernel (or pre-materialized per-layer `f32[rows]` slice if `layer_bank` differs across active streams). Using `(layer_bank[layer, slot_rows[m]] != 0) ? alpha_rows[m] : 0.0f` keeps GPU memory tiny (`< 16 KiB` for all 64 layers x 64 streams) with one small buffer binding.

### 5.2 Metal Kernel Signatures

Extend `zig/kernels/metal/qwen27/norm_steer.metal` without breaking the existing static scalar entrypoint (`custom_kernel_q27_norm_steer_...`):

- **`norm_steer_rows` (`add` mode)**:
  Replaces scalar `constant float& ALPHA [[buffer(9)]]` with:
  - `const device float* ALPHA_ROWS [[buffer(9)]]`
  - `const device uint32_t* SLOT_ROWS [[buffer(10)]]`
  - `const device uint8_t* LAYER_GATES [[buffer(11)]]` (pointer already offset to `layer * (max_streams + 1)`)
  In-kernel: `const float a = LAYER_GATES[SLOT_ROWS[m]] ? ALPHA_ROWS[m] : 0.0f;` followed by exact existing `step = a * d`, `v = step == 0.0f ? hv[i] : (hv[i] + step)`.
- **`norm_project_rows` (`project` mode, fork-only)**:
  Identical buffer ABI (`[[buffer(0..11)]]`).
  When `a == 0.0f`, skips dot-product accumulation and writes `HO[base + i] = bfloat(hv[i])`, maintaining **0-ULP bit-for-bit equality** with stock `norm` (including `-0.0` preservation).
  When `a != 0.0f`, accumulates `dot_part = hv[i] * dv[i]` across `i = 0..E-1` (`#pragma clang fp contract(off)`), reduces via `simd_sum` + ordered `TPG / 32` shared scratch `dot_parts` (matching `sq_parts`), computes `v = hv[i] - (a * dot_total) * dv[i]`, rounds to BF16, and runs RMSNorm + `XS`.

### 5.3 Dispatch Fast-Path & Single-Kernel Invariant

- At layer `layer`: if **no active stream in the batch enables `layer` with `alpha_rows[m] != 0.0f`** (host-side scan over at most `rows <= max_rows` booleans/floats before encoding), `forward.zig` dispatches stock `m.kernels.normShift(...)` directly — **zero dispatch overhead** when steering is off or skipped for that layer.
- When at least one row in the batch steers `layer`, `forward.zig` issues **one dispatch** (`norm_steer_rows` or `norm_project_rows`) covering all `rows` in the batch: unsteered rows (`a == 0.0f`) execute inside the same dispatch with **0-ULP stock equivalence**.

---

## 6. Prompt Cache, Disk Persistence & Observability

### 6.1 Domain-Separated Prompt & Disk Cache Identity

With static startup steering (`zig/src/native/qwen27_disk.zig:156-162`), `withSteering(base, &file_sha256, alpha)` isolates steered disk states unconditionally. Under dynamic per-request GLP:

1. **In-memory prompt cache (`lanes` / `qwen27_keep.zig` / `qwen27_resume.zig`) and disk cache (`qwen27_disk.zig`)** MUST key states by the **actual prefill steering state**:
   - **Unsteered prefill** (`prefill_alpha == 0.0f` OR active `layers` empty): use the **stock unsteered cache key** (`steering_tag = null`). A request with `prefill_alpha: 0, decode_alpha: 1.0` hits stock unsteered prefix states (zero cold-start penalty) and saves reusable stock prompt states up to `prompt_length - 1`.
   - **Steered prefill** (`prefill_alpha != 0.0f` AND active `layers` non-empty): mix `("qwen-metal-glp-v2", mode, file_sha256, canonical(prefill_alpha), sorted(active_layers))` into the request's `cache_salt` / lookup tag (`cache_salt.zig` pattern) so prefill-steered states **never** collide with stock states or with differently configured steered prefills.
2. **Decode-phase reply continuation states** (multi-turn assistant reply prefixes generated under `decode_alpha != 0` or a non-empty `schedule`):
   - Multi-turn KV/GDN prefixes spanning generated assistant turns carry the canonical steering digest (`mode, file_sha256, prefill_alpha, decode_alpha, layers, schedule_hash`) so a subsequent unsteered turn (`enabled: false`) cannot resume from a KV cache shaped by steered decoding, while system-prompt / `rewind_len` checkpoints prior to assistant turns remain reusable when `prefill_alpha == 0`.
3. **Never write `-0.0` ambiguity into cache keys**: canonicalize `alpha == 0.0f` bit pattern to `+0.0f` before hashing.

### 6.2 Logging & Response Headers / Metadata

- Startup logs (matching `docs/control-vectors.md`): report escaped vector path, byte SHA-256, content SHA-256, mode (`add` vs `project`), layer coverage, and whether dynamic request controls (`[alpha_min, alpha_max]`) are enabled.
- Per-request log & optional response extension field (`glp_applied`): `enabled`, `mode`, `file_sha256`, `prefill_alpha`, `decode_alpha`, active `layer_count`, `schedule_segments` — ensuring every reply is auditable without leaking server-only file paths.

---

## 7. Verification Plan & Qualification Gates

1. **Host Unit Tests**:
   - CLI refusal matrix (`--glp-alpha 0` rejected without `--glp-allow-request-controls`, accepted with it; `--glp-allow-project` gating).
   - Request schema validation (`controls.py` edge-case parity: negative/NaN/Inf alpha, unknown layer IDs, missing layer from loaded vector, `end <= start`, overlapping segments, conflicting `enabled: false`).
   - Cache-key domain separation (`prefill_alpha=0` matches stock; `prefill_alpha=0.5` != stock; `add` != `project`; `layers` difference isolates; decode-steered reply state isolated from stock).
2. **Metal Kernel Contract (`zig/tests/contract/metal_qwen27_steer.zig`)**:
   - Gates 1–4 (`shapes`, `repeat`, `nonfinite`, `sums`) + launch limits (`M1`–`M5`) on both `norm_steer_rows` and `norm_project_rows` across mixed `alpha_rows` (`[0.0, 1.0, 0.25, 0.0]`) and `layer_gates` (`[1, 0, 1, 0]`).
   - Planted controls: contracted FMA, unrounded residual, `-0.0` corruption at `alpha == 0.0`, slot cross-leakage from slot 1 to slot 0/2, wrong dot-reduction order in `project`, and non-unit-norm direction load refusal.
3. **Live Mixed-Batch Concurrency Parity (Qwen3.8-27B on M5 Ultra)**:
   - Concurrent batch mixing stream A (`glp: {enabled: false}`) and stream B (`glp: {enabled: true, alpha: 1.0}`) against solo stock and solo steered baselines (`--parallel 8`, `T=0.0` greedy and seeded `T=0.8`): **0 token diffs**, **0 byte diffs**.
4. **Dose Calibration Gate (per `weightless` `docs/spec/GLP.md` `#29`)**:
   - Any vector / default `alpha` published with this feature MUST report refusal-suite score alongside auto `tool_choice` schema/execution checks and plain `finish_reason=length` regression rates at both `alpha=0` (stock parity) and `alpha=calibrated`.
