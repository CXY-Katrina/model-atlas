Document-Kind: model-knowledge
Authoring: agent-generated, source-grounded
Model: Hy4-flash-FP8
Source-Revisions: vLLM 926b9ba5d15215e54fb0f928b00008a3b7f8159d; HF 8ae0de2741c06143d5f6132f980c52cc46abf287; Ascend 4140ea23b729adf2a11b535f9e913c9700088469
Content-Status: draft

Checkpoint [config](https://huggingface.co/tencent/Hy4-flash-FP8/blob/8ae0de2741c06143d5f6132f980c52cc46abf287/config.json) · [weights index](https://huggingface.co/tencent/Hy4-flash-FP8/blob/8ae0de2741c06143d5f6132f980c52cc46abf287/model.safetensors.index.json)；148个分片。权重名称与分片已核对索引；逻辑shape由固定config与代码推导，未逐tensor读取header。

DeepGEMM依赖由vLLM同SHA的[cmake](https://github.com/vllm-project/vllm/blob/926b9ba5d15215e54fb0f928b00008a3b7f8159d/cmake/external_projects/deepgemm.cmake)固定为e9ba7349966c8fb96d89a2d3475d36d7b62feb7c；其SM90 paged MQA实现证明每头ReLU后乘权重，量化尺度折叠由Flash indexpool_ops证明。

## overview/embedding
后端：NVIDIA；数学分解，不声称独立物化

源码：[def forward](https://github.com/vllm-project/vllm/blob/926b9ba5d15215e54fb0f928b00008a3b7f8159d/vllm/models/hy_v4_flash/nvidia/model.py#L109)

I/O：token_ids [T] → X [T,3072]

权重：model.embed_tokens.weight → model-00095-of-00148.safetensors

公式/符号：参见formulas.md和symbols.md同ID。

## overview/vision-input
后端：NVIDIA；数学分解，不声称独立物化

源码：[class HYV4FlashVLForConditionalGeneration](https://github.com/vllm-project/vllm/blob/926b9ba5d15215e54fb0f928b00008a3b7f8159d/vllm/models/hy_v4_flash/common/vl_model.py#L60)

I/O：视觉特征 →3072维→替换视觉占位符

权重：vit.perceive.proj.0.bias → model-00143-of-00148.safetensors

vit.perceive.proj.0.weight → model-00102-of-00148.safetensors

vit.perceive.proj.2.bias → model-00143-of-00148.safetensors

公式/符号：参见formulas.md和symbols.md同ID。

## overview/stack
后端：NVIDIA；数学分解，不声称独立物化

源码：[for index in range(self.start_layer](https://github.com/vllm-project/vllm/blob/926b9ba5d15215e54fb0f928b00008a3b7f8159d/vllm/models/hy_v4_flash/nvidia/model.py#L157)

I/O：hidden → 12 DSA + 30 SWA → hidden

权重：model.layers.0.input_layernorm.weight → model-00143-of-00148.safetensors

model.layers.1.engram_layer.key_projs.0.bias → model-00143-of-00148.safetensors

model.layers.1.engram_layer.key_projs.0.weight → model-00122-of-00148.safetensors

model.layers.1.engram_layer.key_projs.1.bias → model-00143-of-00148.safetensors

公式/符号：参见formulas.md和symbols.md同ID。

## overview/head
后端：NVIDIA；数学分解，不声称独立物化

源码：[def compute_logits](https://github.com/vllm-project/vllm/blob/926b9ba5d15215e54fb0f928b00008a3b7f8159d/vllm/models/hy_v4/nvidia/model.py#L742)

I/O：[T,4,3072] → [T,3072] → [N_logits,120832]

权重：model.norm.weight → model-00071-of-00148.safetensors

lm_head.weight → model-00065-of-00148.safetensors

公式/符号：参见formulas.md和symbols.md同ID。

## layer/pre
后端：NVIDIA；数学分解，不声称独立物化

源码：[class HYV4HCPreLayer](https://github.com/vllm-project/vllm/blob/926b9ba5d15215e54fb0f928b00008a3b7f8159d/vllm/models/hy_v4/nvidia/hc.py#L34)

I/O：[T,4,3072] → [T,3072]

权重：model.layers.0.hc_attn_layer.hc_pre.hc_base → model-00143-of-00148.safetensors

model.layers.0.hc_attn_layer.hc_pre.hc_fn → model-00143-of-00148.safetensors

model.layers.0.hc_attn_layer.hc_pre.hc_scale → model-00143-of-00148.safetensors

公式/符号：参见formulas.md和symbols.md同ID。

## layer/attn
后端：NVIDIA；数学分解，不声称独立物化

源码：[has_post_proj_norm](https://github.com/vllm-project/vllm/blob/926b9ba5d15215e54fb0f928b00008a3b7f8159d/vllm/models/hy_v4_flash/nvidia/attention.py#L148)

I/O：[T,3072] → [T,3072]

权重：model.layers.0.self_attn.post_proj_norm.weight → model-00143-of-00148.safetensors

公式/符号：参见formulas.md和symbols.md同ID。

## layer/post
后端：NVIDIA；数学分解，不声称独立物化

源码：[class HYV4HCPostLayer](https://github.com/vllm-project/vllm/blob/926b9ba5d15215e54fb0f928b00008a3b7f8159d/vllm/models/hy_v4/nvidia/hc.py#L160)

I/O：y[T,3072] + H[T,4,3072] → H′

权重：无独立可训练权重；运行时元数据或组合关系。

公式/符号：参见formulas.md和symbols.md同ID。

## layer/mlp-pre
后端：NVIDIA；数学分解，不声称独立物化

源码：[class HYV4HCPreLayer](https://github.com/vllm-project/vllm/blob/926b9ba5d15215e54fb0f928b00008a3b7f8159d/vllm/models/hy_v4/nvidia/hc.py#L34)

I/O：H′[T,4,3072] → û[T,3072] + d[T,4]

权重：model.layers.0.hc_mlp_layer.hc_pre.hc_base → model-00143-of-00148.safetensors

model.layers.0.hc_mlp_layer.hc_pre.hc_fn → model-00071-of-00148.safetensors

model.layers.0.hc_mlp_layer.hc_pre.hc_scale → model-00143-of-00148.safetensors

公式/符号：参见formulas.md和symbols.md同ID。

## layer/mlp
后端：NVIDIA；数学分解，不声称独立物化

源码：[class HYV4FlashMoE](https://github.com/vllm-project/vllm/blob/926b9ba5d15215e54fb0f928b00008a3b7f8159d/vllm/models/hy_v4_flash/nvidia/moe.py#L84)

I/O：[T,3072] → [T,3072]

权重：model.layers.0.mlp.down_proj.weight → model-00102-of-00148.safetensors

model.layers.0.mlp.gate_proj.weight → model-00141-of-00148.safetensors

model.layers.0.mlp.post_fc2_norm.weight → model-00143-of-00148.safetensors

公式/符号：参见formulas.md和symbols.md同ID。

## layer/mlp-post
后端：NVIDIA；数学分解，不声称独立物化

源码：[class HYV4HCPostLayer](https://github.com/vllm-project/vllm/blob/926b9ba5d15215e54fb0f928b00008a3b7f8159d/vllm/models/hy_v4/nvidia/hc.py#L160)

I/O：v[T,3072] + H′ → H″[T,4,3072]

权重：无独立可训练权重；运行时元数据或组合关系。

公式/符号：参见formulas.md和symbols.md同ID。

## dsa/qkv
后端：NVIDIA；数学分解，不声称独立物化

源码：[self.fused_qkv_a_proj](https://github.com/vllm-project/vllm/blob/926b9ba5d15215e54fb0f928b00008a3b7f8159d/vllm/models/hy_v4_flash/nvidia/attention.py#L114)

I/O：X→q_c1024 + c512 + kᴿ64；Q→32×256

权重：model.layers.0.self_attn.q_a_proj.weight → model-00121-of-00148.safetensors

model.layers.0.self_attn.kv_a_proj_with_mqa.weight → model-00096-of-00148.safetensors

model.layers.0.self_attn.q_a_layernorm.weight → model-00143-of-00148.safetensors

model.layers.0.self_attn.kv_a_layernorm.weight → model-00143-of-00148.safetensors

model.layers.0.self_attn.q_b_proj.weight → model-00102-of-00148.safetensors

公式/符号：参见formulas.md和symbols.md同ID。

## dsa/pool
后端：NVIDIA；数学分解，不声称独立物化

源码：[def _pool_lanes](https://github.com/vllm-project/vllm/blob/926b9ba5d15215e54fb0f928b00008a3b7f8159d/vllm/models/hy_v4_flash/nvidia/indexpool_ops.py#L176)

I/O：X→128维token key→4-token组key→FP8池化缓存

权重：model.layers.0.self_attn.compressed_indexer.token_key_projection.weight → model-00143-of-00148.safetensors

model.layers.0.self_attn.compressed_indexer.token_key_norm.weight → model-00143-of-00148.safetensors

model.layers.0.self_attn.compressed_indexer.key_value_projection.weight → model-00124-of-00148.safetensors

model.layers.0.self_attn.compressed_indexer.key_gate_projection.weight → model-00124-of-00148.safetensors

model.layers.0.self_attn.compressed_indexer.intra_group_ape → model-00143-of-00148.safetensors

model.layers.0.self_attn.compressed_indexer.key_norm.weight → model-00143-of-00148.safetensors

公式/符号：参见formulas.md和symbols.md同ID。

## dsa/selection
后端：NVIDIA；数学分解，不声称独立物化

源码：[quant_q, weights = quantize_query(](https://github.com/vllm-project/vllm/blob/926b9ba5d15215e54fb0f928b00008a3b7f8159d/vllm/models/hy_v4_flash/nvidia/compressed_indexer.py#L160) [return fmaxf(shifted_accum](https://github.com/vllm-project/DeepGEMM/blob/e9ba7349966c8fb96d89a2d3475d36d7b62feb7c/deep_gemm/include/deep_gemm/impls/sm90_fp8_paged_mqa_logits.cuh#L330) [WEIGHT_SCALE=heads**-0.5](https://github.com/vllm-project/vllm/blob/926b9ba5d15215e54fb0f928b00008a3b7f8159d/vllm/models/hy_v4_flash/nvidia/indexpool_ops.py#L353)

I/O：q_c + X + 池化key →511历史组+当前尾组

权重：model.layers.0.self_attn.compressed_indexer.query_projection.weight → model-00096-of-00148.safetensors

model.layers.0.self_attn.compressed_indexer.head_weight_projection.weight → model-00143-of-00148.safetensors

公式/符号：参见formulas.md和symbols.md同ID。

## dsa/mla
后端：NVIDIA；数学分解，不声称独立物化

源码：[def forward](https://github.com/vllm-project/vllm/blob/926b9ba5d15215e54fb0f928b00008a3b7f8159d/vllm/models/hy_v4_flash/nvidia/attention.py#L205) [self.kv_b_proj](https://github.com/vllm-project/vllm/blob/926b9ba5d15215e54fb0f928b00008a3b7f8159d/vllm/models/hy_v4_flash/nvidia/attention.py#L131) [self._indexer_and_attn(](https://github.com/vllm-project/vllm/blob/926b9ba5d15215e54fb0f928b00008a3b7f8159d/vllm/models/hy_v4_flash/nvidia/attention.py#L236)

I/O：Q + 主cache(c512,kᴿ64) + I_t → O→gate→o_proj→norm

权重：model.layers.0.self_attn.kv_b_proj.weight → model-00116-of-00148.safetensors

model.layers.0.self_attn.linear_gate.weight → model-00102-of-00148.safetensors

model.layers.0.self_attn.o_proj.weight → model-00102-of-00148.safetensors

model.layers.0.self_attn.learnable_sink_param → model-00124-of-00148.safetensors

model.layers.0.self_attn.post_proj_norm.weight → model-00143-of-00148.safetensors

公式/符号：参见formulas.md和symbols.md同ID。

## swa/window
后端：NVIDIA；数学分解，不声称独立物化

源码：[def _window_indices_kernel](https://github.com/vllm-project/vllm/blob/926b9ba5d15215e54fb0f928b00008a3b7f8159d/vllm/models/hy_v4_flash/nvidia/swa.py#L57)

I/O：position t → [max(0,t−511),t]

权重：无独立可训练权重；运行时元数据或组合关系。

公式/符号：参见formulas.md和symbols.md同ID。

## swa/swa-attn
后端：NVIDIA；数学分解，不声称独立物化

源码：[self.num_heads](https://github.com/vllm-project/vllm/blob/926b9ba5d15215e54fb0f928b00008a3b7f8159d/vllm/models/hy_v4_flash/nvidia/attention.py#L55)

I/O：q_a1024 → [T,64,256]；KV512+64

权重：model.layers.2.self_attn.q_b_proj.weight → model-00141-of-00148.safetensors

model.layers.2.self_attn.q_b_proj.weight_scale_inv → model-00141-of-00148.safetensors

model.layers.2.self_attn.kv_b_proj.weight → model-00088-of-00148.safetensors

公式/符号：参见formulas.md和symbols.md同ID。

## swa/swa-out
后端：NVIDIA；数学分解，不声称独立物化

源码：[self.post_proj_norm](https://github.com/vllm-project/vllm/blob/926b9ba5d15215e54fb0f928b00008a3b7f8159d/vllm/models/hy_v4_flash/nvidia/attention.py#L199)

I/O：64×256 → 3072 → post_proj_norm

权重：model.layers.2.self_attn.linear_gate.weight → model-00088-of-00148.safetensors

model.layers.2.self_attn.linear_gate.weight_scale_inv → model-00088-of-00148.safetensors

model.layers.2.self_attn.o_proj.weight → model-00088-of-00148.safetensors

model.layers.2.self_attn.o_proj.weight_scale_inv → model-00088-of-00148.safetensors

model.layers.2.self_attn.post_proj_norm.weight → model-00143-of-00148.safetensors

公式/符号：参见formulas.md和symbols.md同ID。

## moe/input
后端：NVIDIA；数学分解，不声称独立物化

源码：[class HYV4MoEFused](https://github.com/vllm-project/vllm/blob/926b9ba5d15215e54fb0f928b00008a3b7f8159d/vllm/models/hy_v4/nvidia/moe.py#L69)

I/O：X[T,3072]→router / routed down / shared

权重：无独立可训练权重；运行时元数据或组合关系。

公式/符号：参见formulas.md和symbols.md同ID。

## moe/router
后端：NVIDIA；数学分解，不声称独立物化

源码：[class HYV4MoEFused](https://github.com/vllm-project/vllm/blob/926b9ba5d15215e54fb0f928b00008a3b7f8159d/vllm/models/hy_v4/nvidia/moe.py#L69)

I/O：X [T,3072] → logits [T,512] → ids/weights [T,16]

权重：model.layers.1.mlp.gate.e_score_correction_bias → model-00124-of-00148.safetensors

model.layers.1.mlp.gate.weight → model-00056-of-00148.safetensors

公式/符号：参见formulas.md和symbols.md同ID。

## moe/latent
后端：NVIDIA；数学分解，不声称独立物化

源码：[class HYV4FlashMoE](https://github.com/vllm-project/vllm/blob/926b9ba5d15215e54fb0f928b00008a3b7f8159d/vllm/models/hy_v4_flash/nvidia/moe.py#L84)

I/O：X3072 → z1536

权重：model.layers.1.mlp.routed_expert_down_proj.weight → model-00122-of-00148.safetensors

公式/符号：参见formulas.md和symbols.md同ID。

## moe/expert
后端：NVIDIA；数学分解，不声称独立物化

源码：[class HYV4MoEFused](https://github.com/vllm-project/vllm/blob/926b9ba5d15215e54fb0f928b00008a3b7f8159d/vllm/models/hy_v4/nvidia/moe.py#L69)

I/O：z1536 + ids/weights → 加权专家输出1536

权重：model.layers.1.mlp.experts.down_proj → model-00100-of-00148.safetensors

model.layers.1.mlp.experts.down_proj_scale_inv → model-00100-of-00148.safetensors

model.layers.1.mlp.experts.gate_up_proj → model-00023-of-00148.safetensors

公式/符号：参见formulas.md和symbols.md同ID。

## moe/up
后端：NVIDIA；数学分解，不声称独立物化

源码：[class HYV4FlashMoE](https://github.com/vllm-project/vllm/blob/926b9ba5d15215e54fb0f928b00008a3b7f8159d/vllm/models/hy_v4_flash/nvidia/moe.py#L84)

I/O：U1536 → Yᵣ3072

权重：model.layers.1.mlp.routed_expert_up_proj.weight → model-00144-of-00148.safetensors

公式/符号：参见formulas.md和symbols.md同ID。

## moe/shared
后端：NVIDIA；数学分解，不声称独立物化

源码：[class LatentUpProjection](https://github.com/vllm-project/vllm/blob/926b9ba5d15215e54fb0f928b00008a3b7f8159d/vllm/models/hy_v4_flash/nvidia/moe.py#L34)

I/O：原始X3072 → 中间1536 → Yₛ3072

权重：model.layers.1.mlp.shared_experts.down_proj.weight → model-00144-of-00148.safetensors

model.layers.1.mlp.shared_experts.gate_proj.weight → model-00144-of-00148.safetensors

model.layers.1.mlp.shared_experts.up_proj.weight → model-00144-of-00148.safetensors

公式/符号：参见formulas.md和symbols.md同ID。

## moe/combine
后端：NVIDIA；数学分解，不声称独立物化

源码：[def _post_norm](https://github.com/vllm-project/vllm/blob/926b9ba5d15215e54fb0f928b00008a3b7f8159d/vllm/models/hy_v4_flash/nvidia/moe.py#L28)

I/O：Yᵣ3072 + Yₛ3072 → Y3072

权重：model.layers.1.mlp.combine_output_norm.weight → model-00143-of-00148.safetensors

公式/符号：参见formulas.md和symbols.md同ID。

## engram/hash
后端：NVIDIA；数学分解，不声称独立物化

源码：[class FlashNgramHashState](https://github.com/vllm-project/vllm/blob/926b9ba5d15215e54fb0f928b00008a3b7f8159d/vllm/models/hy_v4_flash/common/engram.py#L110)

I/O：raw input ids + 前2个token → 2/3-gram桶

权重：无独立可训练权重；运行时元数据或组合关系。

公式/符号：参见formulas.md和symbols.md同ID。

## engram/lookup
后端：NVIDIA；数学分解，不声称独立物化

源码：[def forward(self, hidden, hashes)](https://github.com/vllm-project/vllm/blob/926b9ba5d15215e54fb0f928b00008a3b7f8159d/vllm/models/hy_v4_flash/common/engram.py#L431)

I/O：16×768=12288 → key/value投影3072

权重：model.layers.1.engram_layer.key_projs.0.bias → model-00143-of-00148.safetensors

model.layers.1.engram_layer.key_projs.0.weight → model-00122-of-00148.safetensors

model.layers.1.engram_layer.value_proj.bias → model-00143-of-00148.safetensors

model.layers.1.engram_layer.value_proj.weight → model-00122-of-00148.safetensors

model.layers.1.engram_layer.lookup_per_head_norms.0.weight → model-00124-of-00148.safetensors

公式/符号：参见formulas.md和symbols.md同ID。

## engram/update
后端：NVIDIA；数学分解，不声称独立物化

源码：[def _gated_update_kernel](https://github.com/vllm-project/vllm/blob/926b9ba5d15215e54fb0f928b00008a3b7f8159d/vllm/models/hy_v4_flash/common/engram_ops.py#L107)

I/O：hidden [T,4,3072] + keys/value → hidden

权重：model.layers.1.engram_layer.unified_per_hc_scales.0 → model-00143-of-00148.safetensors

model.layers.1.engram_layer.unified_per_hc_scales.1 → model-00143-of-00148.safetensors

model.layers.1.engram_layer.unified_per_hc_scales.2 → model-00124-of-00148.safetensors

model.layers.1.engram_layer.unified_pre_gamma → model-00056-of-00148.safetensors

model.layers.1.engram_layer.norm_query.0.weight → model-00143-of-00148.safetensors

model.layers.1.engram_layer.norm_key.0.weight → model-00143-of-00148.safetensors

公式/符号：参见formulas.md和symbols.md同ID。

## vision/patch
后端：NVIDIA；数学分解，不声称独立物化

源码：[class HYV4VisionPatchEmbed](https://github.com/vllm-project/vllm/blob/926b9ba5d15215e54fb0f928b00008a3b7f8159d/vllm/models/hy_v4/common/vision.py#L138)

I/O：RGB → resize/patch16 → hidden1152

权重：vit.embeddings.patch_embedding.bias → model-00143-of-00148.safetensors

vit.embeddings.patch_embedding.weight → model-00143-of-00148.safetensors

vit.embeddings.position_embedding.weight → model-00059-of-00148.safetensors

公式/符号：参见formulas.md和symbols.md同ID。

## vision/vit
后端：NVIDIA；数学分解，不声称独立物化

源码：[class HYV4VisionAttention](https://github.com/vllm-project/vllm/blob/926b9ba5d15215e54fb0f928b00008a3b7f8159d/vllm/models/hy_v4/common/vision.py#L39)

I/O：1152维 →16头视觉注意力/MLP →1152维

权重：vit.layers.0.input_layernorm.bias → model-00143-of-00148.safetensors

vit.layers.0.input_layernorm.weight → model-00143-of-00148.safetensors

vit.layers.0.mlp.dense_4h_to_h.bias → model-00143-of-00148.safetensors

公式/符号：参见formulas.md和symbols.md同ID。

## vision/projector
后端：NVIDIA；数学分解，不声称独立物化

源码：[class HYV4VisionPatchMerger](https://github.com/vllm-project/vllm/blob/926b9ba5d15215e54fb0f928b00008a3b7f8159d/vllm/models/hy_v4/common/vision.py#L193) [class HYV4FlashVLForConditionalGeneration](https://github.com/vllm-project/vllm/blob/926b9ba5d15215e54fb0f928b00008a3b7f8159d/vllm/models/hy_v4_flash/common/vl_model.py#L60)

I/O：视觉特征 → merge2×2 / adapter →3072维

权重：vit.perceive.norm.weight → model-00071-of-00148.safetensors

vit.perceive.proj.0.bias → model-00143-of-00148.safetensors

vit.perceive.proj.0.weight → model-00102-of-00148.safetensors

vit.perceive.proj.2.bias → model-00143-of-00148.safetensors

公式/符号：参见formulas.md和symbols.md同ID。

## dfly/fusion
后端：NVIDIA；数学分解，不声称独立物化

源码：[class HYV4DFlyFusion](https://github.com/vllm-project/vllm/blob/926b9ba5d15215e54fb0f928b00008a3b7f8159d/vllm/models/hy_v4/nvidia/dfly.py#L86) [embeddings[:: self.query_width]](https://github.com/vllm-project/vllm/blob/926b9ba5d15215e54fb0f928b00008a3b7f8159d/vllm/models/hy_v4/common/dfly_speculator.py#L86)

I/O：anchor embedding A[B,3072] + Htarget[B,3072] → fused anchor

权重：model.dfly_layers.mtp_fusion.eh_proj.weight → model-00148-of-00148.safetensors

model.dfly_layers.mtp_fusion.enorm.weight → model-00148-of-00148.safetensors

model.dfly_layers.mtp_fusion.gate → model-00148-of-00148.safetensors

公式/符号：参见formulas.md和symbols.md同ID。

## dfly/draft
后端：NVIDIA；数学分解，不声称独立物化

源码：[kv_targets = target_kv_layer_names](https://github.com/vllm-project/vllm/blob/926b9ba5d15215e54fb0f928b00008a3b7f8159d/vllm/models/hy_v4/nvidia/dfly.py#L244) [derive_draft_hf_config](https://github.com/vllm-project/vllm/blob/926b9ba5d15215e54fb0f928b00008a3b7f8159d/vllm/models/hy_v4_flash/dfly_config.py#L23)

I/O：[B×6,3072] + 目标KV/索引 → draft hidden

权重：model.dfly_layers.0.self_attn.kv_a_layernorm.weight → model-00148-of-00148.safetensors

model.dfly_layers.0.self_attn.kv_a_proj_with_mqa.weight → model-00148-of-00148.safetensors

model.dfly_layers.0.self_attn.kv_b_proj.weight → model-00148-of-00148.safetensors

model.dfly_layers.final_norm.weight → model-00148-of-00148.safetensors

公式/符号：参见formulas.md和symbols.md同ID。

## dfly/correction
后端：NVIDIA；数学分解，不声称独立物化

源码：[class HYV4DFlyHiddenCorrection](https://github.com/vllm-project/vllm/blob/926b9ba5d15215e54fb0f928b00008a3b7f8159d/vllm/models/hy_v4/nvidia/dfly.py#L111) [for step in range(self.query_width - 1)](https://github.com/vllm-project/vllm/blob/926b9ba5d15215e54fb0f928b00008a3b7f8159d/vllm/models/hy_v4/common/dfly_speculator.py#L93)

I/O：draft slot hidden + previous sampled draft id → 下个候选

权重：model.dfly_layers.hidden_correction.down_proj.weight → model-00148-of-00148.safetensors

model.dfly_layers.hidden_correction.embed_norm.weight → model-00148-of-00148.safetensors

model.dfly_layers.hidden_correction.gate_proj.weight → model-00148-of-00148.safetensors

公式/符号：参见formulas.md和symbols.md同ID。

## dfly/verify
后端：固定教程／引擎概念边界

源码：[DFly: standard target verification](https://github.com/vllm-project/vllm/blob/926b9ba5d15215e54fb0f928b00008a3b7f8159d/docs/features/speculative_decoding/dfly.md#L47)

I/O：草稿候选 → target verifier → 接受前缀 / bonus token

权重：无独立可训练权重；运行时元数据或组合关系。

公式/符号：参见formulas.md和symbols.md同ID。

## dfly/ascend
后端：固定教程／引擎概念边界

源码：[The deployment scripts use](https://github.com/vllm-project/vllm-ascend/blob/4140ea23b729adf2a11b535f9e913c9700088469/docs/source/tutorials/models/HY4-Flash.md#L21)

I/O：FP8 checkpoint / FP8 KV / BF16 compute / EP

权重：无独立可训练权重；运行时元数据或组合关系。

公式/符号：参见formulas.md和symbols.md同ID。

## layer/dense（原生画布）
[Flash norm边界](https://github.com/vllm-project/vllm/blob/926b9ba5d15215e54fb0f928b00008a3b7f8159d/vllm/models/hy_v4_flash/nvidia/moe.py#L58) · [Dense SwiGLU实现](https://github.com/vllm-project/vllm/blob/926b9ba5d15215e54fb0f928b00008a3b7f8159d/vllm/models/hy_v4/nvidia/moe.py#L23)

权重：model.layers.0.mlp.down_proj.weight → model-00102-of-00148.safetensors

model.layers.0.mlp.gate_proj.weight → model-00141-of-00148.safetensors

model.layers.0.mlp.post_fc2_norm.weight → model-00143-of-00148.safetensors

model.layers.0.mlp.up_proj.weight → model-00141-of-00148.safetensors

shape来自固定config；维度均为全模型逻辑shape。


## overview/hc-head
[HYV4HCHeadLayer.forward](https://github.com/vllm-project/vllm/blob/926b9ba5d15215e54fb0f928b00008a3b7f8159d/vllm/models/hy_v4/nvidia/hc.py#L342)

[HYV4FlashModel.forward: final hidden](https://github.com/vllm-project/vllm/blob/926b9ba5d15215e54fb0f928b00008a3b7f8159d/vllm/models/hy_v4_flash/nvidia/model.py#L180)

权重：model.hc_head.hc_head_base → model-00143-of-00148.safetensors

model.hc_head.hc_head_fn → model-00071-of-00148.safetensors

model.hc_head.hc_head_scale → model-00071-of-00148.safetensors

model.norm.weight → model-00071-of-00148.safetensors

逻辑shape由固定config与代码核验，未逐tensor读取header。


## overview/logits
[HYV4ForCausalLM.compute_logits](https://github.com/vllm-project/vllm/blob/926b9ba5d15215e54fb0f928b00008a3b7f8159d/vllm/models/hy_v4/nvidia/model.py#L742)



权重：lm_head.weight → model-00065-of-00148.safetensors

逻辑shape由固定config与代码核验，未逐tensor读取header。


## swa/swa-qkv
[HYV4FlashAttention.forward: projection / norm / RoPE](https://github.com/vllm-project/vllm/blob/926b9ba5d15215e54fb0f928b00008a3b7f8159d/vllm/models/hy_v4_flash/nvidia/attention.py#L205)

[HYV4FlashAttention: DSA/SWA head selection](https://github.com/vllm-project/vllm/blob/926b9ba5d15215e54fb0f928b00008a3b7f8159d/vllm/models/hy_v4_flash/nvidia/attention.py#L55)

权重：model.layers.2.self_attn.kv_a_layernorm.weight → model-00143-of-00148.safetensors

model.layers.2.self_attn.kv_a_proj_with_mqa.weight → model-00055-of-00148.safetensors

model.layers.2.self_attn.q_a_layernorm.weight → model-00071-of-00148.safetensors

model.layers.2.self_attn.q_a_proj.weight → model-00121-of-00148.safetensors

model.layers.2.self_attn.q_b_proj.weight → model-00141-of-00148.safetensors

model.layers.2.self_attn.q_b_proj.weight_scale_inv → model-00141-of-00148.safetensors

逻辑shape由固定config与代码核验，未逐tensor读取header。
