# GGUF LoRA training

## Selected trainer

`llama-tq` is the selected GGUF-native LoRA trainer. It trains directly on quantized GGUF checkpoints without converting the base model to full precision, and writes standard `.lora.gguf` adapters that can be loaded with `--lora`.

It was chosen because it supports the installed Cascade checkpoint's `nemotron_h_moe` architecture, including attention, MoE experts, and Mamba layers, with CPU and Vulkan backends and Flash Attention backward support.

## Why Retrograd was replaced

Retrograd was initially selected and pinned at `028c178a5f1352df48caddea9fe9366c669c0f2c`, but actual Cascade validation did not pass:

- CPU preflight rejected its default F16 AdamW updates.
- The CPU smoke test reported 42 missing gradient rules, including `CLAMP` and quantized MoE `MUL_MAT_ID`; the tiny dataset also failed its 256-token minimum.
- Vulkan inspection aborted on a Flash Attention gradient-window assertion.

Disabling Flash Attention was rejected as a non-starter. No OOM was observed in the Retrograd smoke test, but the missing backward operations made it unsuitable for this checkpoint.

## Submodule

`vendor/llama-tq` is pinned to commit `3d8afce8678c296dfed7d10664517a6739a790f6` (`v2026.12.22`). Initialize it with:

```bash
git submodule update --init --recursive
```

The tested Linux Vulkan release was built from this same commit.

## Hardware validation

The WikiTron host is a Ryzen AI MAX+ 395 with a Radeon 8060S. The installed Cascade GGUF is IQ4_NL_L. Each smoke test used a tiny chat dataset, one 256-token training window, eight CPU threads, and Flash Attention enabled.

| Test | Result | Wall time | Peak RSS |
| --- | --- | ---: | ---: |
| CPU, attention LoRA rank 4, `-ngl 0` | passed | 46.0 s | 18.8 GB |
| Vulkan, attention LoRA rank 4, `-ngl 99` | passed | 26.0 s | 18.6 GB |
| Vulkan, attention + MoE LoRA rank 2, `--grad-checkpoint` | passed | 69.2 s | 13.7 GB |

Peak RSS includes memory-mapped model pages and is not a VRAM measurement. The MoE test saved 70 LoRA pairs. A separate CPU adapter load/generation test produced output successfully; the interactive CLI was stopped after generation.

These are compatibility smoke tests, not quality or long-context benchmarks. A full epoch and larger training runs remain to be validated. The upstream status document lists AMD Vulkan as untested as of 2026-12-14; the results above are from this host.

## Example

```bash
llama-finetune \
  -m /path/to/Cascade-IQ4_NL_L.gguf -f train.jsonl -o task \
  --lora-train-target 'attn_(q|k|v|output)\.weight|ffn_(gate|down|up)_exps\.weight' \
  --lora-train-rank 16 --lora-train-alpha 32 \
  -opt adamw -lr 1e-4 --epochs 2 --reasoning off \
  -ngl 99 -c 512 -b 512 -ub 512
```

Use `-ngl 0` for CPU-only training. Adjust context, batch size, and gradient checkpointing to the available memory; do not modify the base model file.

## Other candidates considered

- `nullspace-lora`: requires dense BF16 rather than quantized GGUF training.
- Standard QLoRA pipelines: require a Transformers-compatible checkpoint and bitsandbytes rather than direct GGUF training.
- `xyntetik-runner`: direct 4-bit GGUF LoRA training, but no AMD Vulkan path in the inspected version.
- `ferrotensor`: Rust/wgpu trainer with Vulkan support, but uses Hugging Face model directories and lacked training evidence on this checkpoint.

## Dataset and validation

See [Training and validation design](training-validation.md) for the regression set, configurable dataset sizes, two-model generation, and final validation workflow.
