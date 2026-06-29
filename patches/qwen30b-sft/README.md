# Qwen 30B SFT Runtime Patch Notes

This branch contains the parent NeMo-RL runtime edits used with the local
`submit_sft_qwen3_30b.sh` run, without committing the launch script or local
credentials.

The parent repo records Megatron-LM at:

```text
9e2810417315a7ee93b41d4e234454abd3c16af5
```

The local runtime also had Megatron-LM changes that were not available from a
remote submodule branch. Apply this patch inside
`3rdparty/Megatron-LM-workspace/Megatron-LM` after initializing submodules:

```bash
git apply ../../../patches/qwen30b-sft/megatron-lm-from-9e281041-to-runtime.patch
```

This patch includes the local MoE loss normalization delta and the allocator
cache release before Megatron grad sync.
