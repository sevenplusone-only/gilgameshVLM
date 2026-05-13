# gilgameshVLM

KV260 throughput-oriented SmolVLM2 split-kernel project.

## What This Repository Is

`gilgameshVLM` is a standalone FPGA competition project built around SmolVLM2 on KV260. It is no longer described as a direct continuation of the old monolithic HLS repository. The focus here is practical throughput work for:

- `prefill`
- `decode throughput`
- split-kernel resource and scheduling experiments

The codebase keeps both of these paths on purpose:

- `monolithic decoder`
  - used as a golden/reference implementation
- `split kernels`
  - used as the main line for resource shaping and throughput tuning

The main source tree names are intentionally preserved:

- `smolvlm2_kv260/`
- `llama.cpp/`

This avoids breaking existing TCL scripts, include paths, and HLS build entrypoints.

## Current Kernel Status

### Split-kernel direction

The current split decoder work centers on four kernels:

- `smolvlm2_residual_norm_*`
- `smolvlm2_w4a8_gemm_*`
- `smolvlm2_elemwise_core`
- `smolvlm2_attention_core`

The compact variants are being used to study the real BRAM/LUT cost of AXI adapter bundling on KV260.

### `w4a8_gemm_compact_core`

`w4a8_gemm_compact_core` was introduced to reduce AXI adapter BRAM by merging weight and meta paths into compact interfaces.

Important note:

- `w4a8_gemm_compact_core` no longer preserves the original decoder-side `act_ping/act_pong` input interface.
- It now uses a single activation input path at the GEMM kernel boundary.
- This means the compact GEMM itself is not where activation ping-pong lives anymore.

Also important:

- the internal GEMM compute path still keeps the packed `ActVec` local URAM buffering
- the throughput-sensitive reuse mechanism for future competition tuning should live at the decoder/runtime scheduling layer
- in other words, high throughput should come from `ActVec` local buffering plus upper-layer tile scheduling and residual ping-pong, not from expecting the compact GEMM kernel itself to provide ping-pong input semantics

### `residual_norm_compact_core`

`residual_norm_compact_core` is currently the main place where BRAM/LUT/throughput balance is being explored.

Observed pattern so far:

- too many `m_axi` bundles:
  - BRAM grows quickly because each surviving AXI adapter is expensive on KV260
- too few `m_axi` bundles:
  - BRAM drops, but LUT can jump sharply due to arbitration/control logic

This kernel is therefore the main tuning point for finding a throughput-friendly middle ground rather than blindly minimizing bundle count.

## Current Resource Conclusions

### Compact GEMM

The compact GEMM work has already shown a meaningful BRAM reduction compared with the old split GEMM shape, but AXI adapter tax is still a real cost.

Practical takeaway:

- the compact GEMM direction is worth keeping
- but adapter cost still dominates enough that system-level scheduling matters as much as local buffer layout

### Compact residual

Residual compact experiments have shown a visible tradeoff:

- fewer bundles reduce BRAM
- more aggressive bundling can increase LUT substantially

So the working goal is no longer "minimum bundle count at all costs". The real goal is:

- enough interface structure to preserve throughput
- low enough adapter replication to fit KV260

## Runtime and Throughput Direction

The repository is oriented toward throughput experiments, especially for competition-style measurement.

Current priorities are:

- keep `prefill` throughput strong
- preserve room for `decode` throughput window experiments
- keep `act_ping/act_pong` scheduling available at the decoder/runtime level
- avoid over-compressing interfaces in a way that destroys overlap potential

The XRT runner path in `smolvlm2_kv260/llamacpp_fpga/` remains part of the project because it is the practical place to test:

- prefill tiling
- decode window execution
- kernel launch ordering
- future ping-pong and overlap scheduling

## Project Layout

The main directories expected in the standalone project are:

- `smolvlm2_kv260/`
  - HLS kernels, testbenches, scripts, cfg, and XRT runner code
- `llama.cpp/`
  - software-side integration currently needed by this project

Useful subpaths include:

- `smolvlm2_kv260/src/`
- `smolvlm2_kv260/tb/`
- `smolvlm2_kv260/scripts/`
- `smolvlm2_kv260/cfg/`
- `smolvlm2_kv260/llamacpp_fpga/`

## Recommended Validation Paths

Short validation paths:

- native tests
  - `w4a8_gemm_tb`
  - `residual_norm_tb`
  - split wrapper/native compare tests
- HLS simulation
  - per-kernel `csim`
- HLS synthesis
  - per-kernel `csynth`

The first manual checks after migrating this repository should be:

1. native `w4a8_gemm_tb`
2. native `residual_norm_tb`
3. selected `hls_csim_*`
4. selected `hls_synth_*`

## Exporting As A New GitHub Project

This repository is intended to be published as a fresh GitHub project named `gilgameshVLM`, without preserving the current repository history.

Recommended Windows PowerShell workflow:

```powershell
cd C:\Users\Lenovo
robocopy C:\Users\Lenovo\smolvlm2-kv260-hls C:\Users\Lenovo\gilgameshVLM /E /XD .git build rn_proj smolvlm2_kv260\scripts\attn_csim_proj smolvlm2_kv260\scripts\elem_csim_proj smolvlm2_kv260\scripts\gemm_csim_proj smolvlm2_kv260\scripts\gemm_proj smolvlm2_kv260\scripts\rn_csim_proj smolvlm2_kv260\scripts\rn_proj smolvlm2_kv260\scripts\split_csim_proj smolvlm2_kv260\scripts\smolvlm2_decoder smolvlm2_kv260\scripts\smolvlm2_decoder_core smolvlm2_kv260\scripts\smolvlm2_decoder_core_proj smolvlm2_kv260\scripts\smolvlm2_lmhead /XF vitis_hls.log vitis_hls_decoder.log vitis_hls_decoder_core.log
cd C:\Users\Lenovo\gilgameshVLM
git init
git status
git add .
git commit -m "Initial import of gilgameshVLM"
git branch -M main
git remote add origin https://github.com/<your-user>/gilgameshVLM.git
git push -u origin main
```

Notes:

- `robocopy` may return a non-zero code even when the copy is usable
- always trust the final `git status` more than the raw `robocopy` exit code
- before pushing, confirm that generated HLS/Vivado outputs are not staged

## What Should Not Be Pushed

Do not publish generated build artifacts such as:

- `build/`
- `rn_proj/`
- `smolvlm2_kv260/scripts/*_proj/`
- `smolvlm2_kv260/scripts/*_csim_proj/`
- `smolvlm2_kv260/scripts/*.xo`
- `smolvlm2_kv260/scripts/*.xclbin`
- `smolvlm2_kv260/scripts/*.log`
- `vitis_hls*.log`

The `.gitignore` in this repository is set up to exclude those paths for the standalone export.
