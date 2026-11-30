# First weight test (desktop, 2026-11-30)

Model: Qwen3.5-0.8B Q8_0 (`unsloth/Qwen3.5-0.8B-GGUF` @ `6ab46149`, 811,843,840 B, sha256 checked against setup.py's pin),
stored outside the repo in `~/models/qwen35-0.8b/`. Dense model, every weight in VRAM.

```bash
export LD_LIBRARY_PATH=$PWD/.tools/intel-llvm/install/lib:/opt/rocm/lib
build/free/xestrata-engine --native ~/models/qwen35-0.8b/Qwen3.5-0.8B-Q8_0.gguf \
  --tokens "9707,11,1879,0" --max-new 16 --max-context 512
```

Result: exit 0 on the RX 9070 XT (HIP, free build). Load 1.4 s, prompt 4 tokens 247.8 tok/s, 15 generated at 289.9 tok/s.
Output token IDs: `198,285,413,524,638,1385,284,8078,25,198,309,460,198,285,638,1385`.

Unverified: the output was not detokenized (the engine has no tokenizer; setup's Python server has one), so text quality
was not checked, only that the GPU path loads and decodes. No MoE model, no low-RAM mode, no laptop run yet.
