<!-- openrabbit:review-template v1 -->
# Review rules for RESMP-DEV/ktransformers

## What matters

- KTransformers is a research project for efficient LLM inference and fine-tuning through CPU-GPU heterogeneous computing; the two user-facing capabilities, Inference and SFT, are organized from the `kt-kernel/` source tree.
- The inference path is CPU-optimized kernel work: AMX/AVX acceleration for INT4/INT8 quantized inference, NUMA-aware MoE expert management, and GPU-side GPTQ support.
- The SFT path is the LlamaFactory integration for MoE fine-tuning with INT8/INT4 quantization and CPU-GPU hybrid expert placement.
- The original integrated framework is archived under `archive/` for reference.

## Blocking

- A change that breaks the clean Python API that SGLang and other frameworks integrate with.
- A change that removes the `kt-kernel/` source tree the two user-facing capabilities are organized from.
- A change that claims new model support without a matching tutorial under `doc/`.

## Accepted

- The archived `archive/` framework is reference only; do not flag its drift from the kt-kernel tree.
- Performance claims are tied to the listed hardware, for example DeepSeek-R1-0528 FP8 on 8xL20 GPU + Xeon Gold 6454S; do not generalize them.
- SFT speedups (6-12x versus ZeRO-Offload) and memory figures describe the benchmarked setups only.

## Severity calibration

- **critical:** Data loss, a credential or private data leaking, a guard bypassed.
- **high:** A contract the repository depends on is broken.
- **medium:** A real gap that does not break the contract: a missing test, a missing co-change.
- **low:** Clarity and maintainability with no behavioral defect.

## Verification

- No test command is named in the README; the inference package installs with `cd kt-kernel` and `pip install .`.
- The SFT path installs with `python -m pip install "ktransformers[sft]==0.7.0"` and `sglang-kt==0.7.0` per the cookbook.
