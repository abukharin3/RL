from torch.distributed.tensor.parallel import ColwiseParallel, RowwiseParallel
from torch.distributed.tensor.placement_types import Replicate, Shard


# Gemma3 4B has only 4 KV heads. The default Gemma3 TP plan shards k_proj/v_proj,
# which breaks HF Gemma3 attention at TP8. Keep attention replicated and shard the
# large MLP plus vocab-facing layers instead.
gemma3_mlp_only_tp_plan = {
    "model.language_model.embed_tokens": RowwiseParallel(
        input_layouts=Replicate(),
        use_local_output=True,
    ),
    "model.language_model.layers.*.mlp.gate_proj": ColwiseParallel(),
    "model.language_model.layers.*.mlp.up_proj": ColwiseParallel(),
    "model.language_model.layers.*.mlp.down_proj": RowwiseParallel(
        input_layouts=Shard(-1),
        output_layouts=Replicate(),
        use_local_output=True,
    ),
    "lm_head": ColwiseParallel(output_layouts=Shard(-1), use_local_output=False),
}


gemma3_text_mlp_only_tp_plan = {
    "model.embed_tokens": RowwiseParallel(
        input_layouts=Replicate(),
        use_local_output=True,
    ),
    "model.layers.*.mlp.gate_proj": ColwiseParallel(),
    "model.layers.*.mlp.up_proj": ColwiseParallel(),
    "model.layers.*.mlp.down_proj": RowwiseParallel(
        input_layouts=Shard(-1),
        output_layouts=Replicate(),
        use_local_output=True,
    ),
    "lm_head": ColwiseParallel(output_layouts=Shard(-1), use_local_output=False),
}
