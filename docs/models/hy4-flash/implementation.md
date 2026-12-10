Document-Kind: model-knowledge
Authoring: agent-generated, source-grounded
Model: Hy4-flash-FP8
Source-Revisions: vLLM 926b9ba5d15215e54fb0f928b00008a3b7f8159d; HF 8ae0de2741c06143d5f6132f980c52cc46abf287; Ascend 4140ea23b729adf2a11b535f9e913c9700088469
Content-Status: draft

## overview
### embedding
[def forward](https://github.com/vllm-project/vllm/blob/926b9ba5d15215e54fb0f928b00008a3b7f8159d/vllm/models/hy_v4_flash/nvidia/model.py#L109)

词嵌入进入主干；视觉向量由多模态包装层合并，不把视觉模型误当作纯文本checkpoint。



### vision-input
[class HYV4FlashVLForConditionalGeneration](https://github.com/vllm-project/vllm/blob/926b9ba5d15215e54fb0f928b00008a3b7f8159d/vllm/models/hy_v4_flash/common/vl_model.py#L60)

视觉处理器、27层ViT与merger形成视觉嵌入，与文本embedding在进入语言主干前合流；无图像时仅走文本。详见视觉模块。



### stack
[for index in range(self.start_layer](https://github.com/vllm-project/vllm/blob/926b9ba5d15215e54fb0f928b00008a3b7f8159d/vllm/models/hy_v4_flash/nvidia/model.py#L157)

主干循环内部：仅在0-based L1/11/21/31的attention前插入Engram；不是全局先执行一次Engram。L0为Dense，其余41层latent MoE；12 DSA /30 SWA。



### head
[def compute_logits](https://github.com/vllm-project/vllm/blob/926b9ba5d15215e54fb0f928b00008a3b7f8159d/vllm/models/hy_v4/nvidia/model.py#L742)

四流归约之后做final RMSNorm；forward返回hidden，runtime另调compute_logits。



## layer
### pre
[class HYV4HCPreLayer](https://github.com/vllm-project/vllm/blob/926b9ba5d15215e54fb0f928b00008a3b7f8159d/vllm/models/hy_v4/nvidia/hc.py#L34)

iHC pre从四条残差流加权归约并产生post门；其内部RMS和子块input_layernorm不是同一次归一化。



### attn
[has_post_proj_norm](https://github.com/vllm-project/vllm/blob/926b9ba5d15215e54fb0f928b00008a3b7f8159d/vllm/models/hy_v4_flash/nvidia/attention.py#L148)

两种注意力共享压缩MLA；DSA32头，SWA64头。sandwich_norm=true且dsa_skip_attn_post_norm=false，输出投影后都有RMSNorm。



### post
[class HYV4HCPostLayer](https://github.com/vllm-project/vllm/blob/926b9ba5d15215e54fb0f928b00008a3b7f8159d/vllm/models/hy_v4/nvidia/hc.py#L160)

hc_post无可训练投影；先完成attention残差更新，再为MLP归约和归一化。



### mlp-pre
[class HYV4HCPreLayer](https://github.com/vllm-project/vllm/blob/926b9ba5d15215e54fb0f928b00008a3b7f8159d/vllm/models/hy_v4/nvidia/hc.py#L34)

iHC pre从四条残差流加权归约并产生post门；其内部RMS和子块input_layernorm不是同一次归一化。



### mlp
[class HYV4FlashMoE](https://github.com/vllm-project/vllm/blob/926b9ba5d15215e54fb0f928b00008a3b7f8159d/vllm/models/hy_v4_flash/nvidia/moe.py#L84)

L0 Dense中间宽13824；MoE另有1536维路由latent。MLP输出norm之后再hc_post，不能把norm画到残差加法之后。



### mlp-post
[class HYV4HCPostLayer](https://github.com/vllm-project/vllm/blob/926b9ba5d15215e54fb0f928b00008a3b7f8159d/vllm/models/hy_v4/nvidia/hc.py#L160)

将MLP输出写回四条流，得到下一decoder的输入。融合边界可能把本层post与下一层pre/RMSNorm一起运行，图中分解不等于独立kernel。



## dsa
### qkv
[self.fused_qkv_a_proj](https://github.com/vllm-project/vllm/blob/926b9ba5d15215e54fb0f928b00008a3b7f8159d/vllm/models/hy_v4_flash/nvidia/attention.py#L114)

一次fused_qkv_a_proj的两个packed段是q_a(1024)与kv_a(512+64)，数学上再拆成三部分。q_a和512维latent分别RMSNorm；q_b恢复Q的192+64维，只有64维位置段做MRoPE。主MLA缓存存归一化latent c与旋转后的kᴿ，不存每头展开的全部K/V。



### pool
[def _pool_lanes](https://github.com/vllm-project/vllm/blob/926b9ba5d15215e54fb0f928b00008a3b7f8159d/vllm/models/hy_v4_flash/nvidia/indexpool_ops.py#L176)

token_key先RMSNorm；value/gate投影加intra-group APE，以组内softmax逐通道加权，pooled key再norm、RoPE/Hadamard与FP8。不是取4个token的最大值。



### selection
[quant_q, weights = quantize_query(](https://github.com/vllm-project/vllm/blob/926b9ba5d15215e54fb0f928b00008a3b7f8159d/vllm/models/hy_v4_flash/nvidia/compressed_indexer.py#L160)

group_topk=512，但代码历史预算是512−1=511；选中历史组展开4个位置，当前未完成组单独附加并受causal约束。skip_fine_select=true，不能宣称还有一次逐token fine Top-K。

[return fmaxf(shifted_accum](https://github.com/vllm-project/DeepGEMM/blob/e9ba7349966c8fb96d89a2d3475d36d7b62feb7c/deep_gemm/include/deep_gemm/impls/sm90_fp8_paged_mqa_logits.cuh#L330) · [WEIGHT_SCALE=heads**-0.5](https://github.com/vllm-project/vllm/blob/926b9ba5d15215e54fb0f928b00008a3b7f8159d/vllm/models/hy_v4_flash/nvidia/indexpool_ops.py#L353)

### mla
[def forward](https://github.com/vllm-project/vllm/blob/926b9ba5d15215e54fb0f928b00008a3b7f8159d/vllm/models/hy_v4_flash/nvidia/attention.py#L205)

候选内主注意力重新打分；可吸收K上投影到Q并先聚合latent再做V上投影，不要求恢复全部历史K/V。sink只入分母，逐元素gate在o_proj之前。

[self.kv_b_proj](https://github.com/vllm-project/vllm/blob/926b9ba5d15215e54fb0f928b00008a3b7f8159d/vllm/models/hy_v4_flash/nvidia/attention.py#L131) · [self._indexer_and_attn(](https://github.com/vllm-project/vllm/blob/926b9ba5d15215e54fb0f928b00008a3b7f8159d/vllm/models/hy_v4_flash/nvidia/attention.py#L236)

## swa
### window
[def _window_indices_kernel](https://github.com/vllm-project/vllm/blob/926b9ba5d15215e54fb0f928b00008a3b7f8159d/vllm/models/hy_v4_flash/nvidia/swa.py#L57)

窗口包含当前token，共最多512个。直接根据metadata生成索引，不运行压缩Indexer，不做全历史组打分。



### swa-attn
[self.num_heads](https://github.com/vllm-project/vllm/blob/926b9ba5d15215e54fb0f928b00008a3b7f8159d/vllm/models/hy_v4_flash/nvidia/attention.py#L55)

64是SWA主查询头数，不能沿用DSA的32。位置旋转θ=10000，与DSA的1e7分开。



### swa-out
[self.post_proj_norm](https://github.com/vllm-project/vllm/blob/926b9ba5d15215e54fb0f928b00008a3b7f8159d/vllm/models/hy_v4_flash/nvidia/attention.py#L199)

paged后端只访问有效滑动页，不应在图中声称重新gather所有已淘汰历史。sink和逐元素门控仍生效。



## moe
### input
[class HYV4MoEFused](https://github.com/vllm-project/vllm/blob/926b9ba5d15215e54fb0f928b00008a3b7f8159d/vllm/models/hy_v4/nvidia/moe.py#L69)

同一个归一化输入分发给三条依赖：router计算选谁，routed down生成专家输入，shared直接吃原始3072维输入。router的输出不是hidden。



### router
[class HYV4MoEFused](https://github.com/vllm-project/vllm/blob/926b9ba5d15215e54fb0f928b00008a3b7f8159d/vllm/models/hy_v4/nvidia/moe.py#L69)

按sigmoid分数加expert_bias选专家；混合权重用未加bias的分数归一化后乘3.998。不是旧HY4的256选8与2.827。



### latent
[class HYV4FlashMoE](https://github.com/vllm-project/vllm/blob/926b9ba5d15215e54fb0f928b00008a3b7f8159d/vllm/models/hy_v4_flash/nvidia/moe.py#L84)

所有路由专家共享一个3072→1536投影，减少专家计算与通信所需hidden宽度。它与MLA缓存latent是两套独立参数。



### expert
[class HYV4MoEFused](https://github.com/vllm-project/vllm/blob/926b9ba5d15215e54fb0f928b00008a3b7f8159d/vllm/models/hy_v4/nvidia/moe.py#L69)

gate仅截上界10，up截±10；先截激活再SiLU相乘。专家gate不同于路由gate。



### up
[class HYV4FlashMoE](https://github.com/vllm-project/vllm/blob/926b9ba5d15215e54fb0f928b00008a3b7f8159d/vllm/models/hy_v4_flash/nvidia/moe.py#L84)

先在latent空间加权聚合，再通过共享up映射回主hidden空间；在线性条件下等价于逐专家up后再相加。



### shared
[class LatentUpProjection](https://github.com/vllm-project/vllm/blob/926b9ba5d15215e54fb0f928b00008a3b7f8159d/vllm/models/hy_v4_flash/nvidia/moe.py#L34)

一个shared专家始终参与，每token都计算，输入原始X不经过routed down；使用普通SwiGLU，不做routed专家的clamp。



### combine
[def _post_norm](https://github.com/vllm-project/vllm/blob/926b9ba5d15215e54fb0f928b00008a3b7f8159d/vllm/models/hy_v4_flash/nvidia/moe.py#L28)

合并两支后做一次RMSNorm，再交给MLP hc_post。符合条件时LatentUpProjection把shared作为GEMM累加输入，并与TP all-reduce/norm融合；不保证有独立Add kernel。



## engram
### hash
[class FlashNgramHashState](https://github.com/vllm-project/vllm/blob/926b9ba5d15215e54fb0f928b00008a3b7f8159d/vllm/models/hy_v4_flash/common/engram.py#L110)

配置max_ngram=3，查表有2类n-gram、每类8头，每头768维。1-based层号2/12/22/32映射0-based1/11/21/31；不能直接画在L2/12/22/32。



### lookup
[def forward(self, hidden, hashes)](https://github.com/vllm-project/vllm/blob/926b9ba5d15215e54fb0f928b00008a3b7f8159d/vllm/models/hy_v4_flash/common/engram.py#L431)

Embedding按hash地址读取；不是主词表embedding。lookup_table用于token映射，不能与大embedding权重混淆；推理可采用不同分片/卸载策略。



### update
[def _gated_update_kernel](https://github.com/vllm-project/vllm/blob/926b9ba5d15215e54fb0f928b00008a3b7f8159d/vllm/models/hy_v4_flash/common/engram_ops.py#L107)

Q来自每条现有hidden流，K来自记忆投影；归一化点积做带符号平方根再sigmoid。更新还带hc_scale，不能简写成普通cross-attention。



## vision
### patch
[class HYV4VisionPatchEmbed](https://github.com/vllm-project/vllm/blob/926b9ba5d15215e54fb0f928b00008a3b7f8159d/vllm/models/hy_v4/common/vision.py#L138)

视觉预处理由HYV4多模态处理器负责；图像分辨率是策略上限，不能把任意输入都写成固定token数。视频包含帧处理。



### vit
[class HYV4VisionAttention](https://github.com/vllm-project/vllm/blob/926b9ba5d15215e54fb0f928b00008a3b7f8159d/vllm/models/hy_v4/common/vision.py#L39)

使用共享HYV4视觉实现，不能套用文本MLA的512维缓存或Top-16专家。视觉MLP中间宽4304；含2D位置处理。



### projector
[class HYV4VisionPatchMerger](https://github.com/vllm-project/vllm/blob/926b9ba5d15215e54fb0f928b00008a3b7f8159d/vllm/models/hy_v4/common/vision.py#L193)

MRoPE与image/video特殊token标记控制多模态位置；处理器按图像网格决定视觉token数。adapter为rmsnorm_mlp_adapter。

[class HYV4FlashVLForConditionalGeneration](https://github.com/vllm-project/vllm/blob/926b9ba5d15215e54fb0f928b00008a3b7f8159d/vllm/models/hy_v4_flash/common/vl_model.py#L60)

## dfly
### fusion
[class HYV4DFlyFusion](https://github.com/vllm-project/vllm/blob/926b9ba5d15215e54fb0f928b00008a3b7f8159d/vllm/models/hy_v4/nvidia/dfly.py#L86)

slot0先归一化anchor词嵌入与目标模型最后接受token的hidden，拼接后eh_proj，再用可学习逐通道gate残差更新anchor。其他query槽用mask token嵌入。

[embeddings[:: self.query_width]](https://github.com/vllm-project/vllm/blob/926b9ba5d15215e54fb0f928b00008a3b7f8159d/vllm/models/hy_v4/common/dfly_speculator.py#L86)

### draft
[kv_targets = target_kv_layer_names](https://github.com/vllm-project/vllm/blob/926b9ba5d15215e54fb0f928b00008a3b7f8159d/vllm/models/hy_v4/nvidia/dfly.py#L244)

草稿采用5个普通decoder层（不是主干iHC/Engram/MoE复制），从目标DSA层25/29/33/37/41复用历史KV与索引，并加入当前草稿位置的因果候选。草稿配置禁用Engram与routed latent，EP也关闭；最终norm后交给hidden correction。

[derive_draft_hf_config](https://github.com/vllm-project/vllm/blob/926b9ba5d15215e54fb0f928b00008a3b7f8159d/vllm/models/hy_v4_flash/dfly_config.py#L23)

### correction
[class HYV4DFlyHiddenCorrection](https://github.com/vllm-project/vllm/blob/926b9ba5d15215e54fb0f928b00008a3b7f8159d/vllm/models/hy_v4/nvidia/dfly.py#L111)

5个槽的hidden并行获得，但候选采样逐槽进行：把上一token的embedding与本槽hidden归一化拼接，通过SwiGLU correction残差更新，再用目标共享LM头采样。不是5次重新运行42层主干。

[for step in range(self.query_width - 1)](https://github.com/vllm-project/vllm/blob/926b9ba5d15215e54fb0f928b00008a3b7f8159d/vllm/models/hy_v4/common/dfly_speculator.py#L93)

### verify
[DFly: standard target verification](https://github.com/vllm-project/vllm/blob/926b9ba5d15215e54fb0f928b00008a3b7f8159d/docs/features/speculative_decoding/dfly.md#L47)

候选仍由目标模型验证，拒绝后的候选不能当成已生成输出。本图以模型边界介绍DFly，不展开引擎的接受采样算法。Ascend教程5-token配置是部署策略，不等于CUDA kernel已在NPU运行。



### ascend
[The deployment scripts use](https://github.com/vllm-project/vllm-ascend/blob/4140ea23b729adf2a11b535f9e913c9700088469/docs/source/tutorials/models/HY4-Flash.md#L21)

固定Ascend教程声明仅验证950DT，A2/A3未验证；使用Runner V2、async、Engram offload配置。镜像标签可变，不宣称本页执行过部署与性能测试。



## layer/dense
[class HYV4FlashFeedForward](https://github.com/vllm-project/vllm/blob/926b9ba5d15215e54fb0f928b00008a3b7f8159d/vllm/models/hy_v4_flash/nvidia/moe.py#L58)

[class HYV4FeedForward](https://github.com/vllm-project/vllm/blob/926b9ba5d15215e54fb0f928b00008a3b7f8159d/vllm/models/hy_v4/nvidia/moe.py#L23)

L0使用普通Dense SwiGLU，不做Top-K路由，也不经过1536维routed latent投影。gate/up在运行时打包为一个27648维投影，SiLU门控后down回3072，再做一次sandwich RMSNorm；随后才由MLP hc_post写回四流。Dense不使用routed专家的clamp。


## overview/hc-head
[HYV4HCHeadLayer.forward](https://github.com/vllm-project/vllm/blob/926b9ba5d15215e54fb0f928b00008a3b7f8159d/vllm/models/hy_v4/nvidia/hc.py#L342)

[HYV4FlashModel.forward: final hidden](https://github.com/vllm-project/vllm/blob/926b9ba5d15215e54fb0f928b00008a3b7f8159d/vllm/models/hy_v4_flash/nvidia/model.py#L180)

42层Decoder之后，只做四流归约与final RMSNorm，输出目标hidden。它同时供LM head和可选DFly使用；此节点尚未产生logits。最后一层hc_post、归约与norm可能由融合边界kernel完成，图中为数学分解。


## overview/logits
[HYV4ForCausalLM.compute_logits](https://github.com/vllm-project/vllm/blob/926b9ba5d15215e54fb0f928b00008a3b7f8159d/vllm/models/hy_v4/nvidia/model.py#L742)



引擎选择需要输出logits的hidden行，再调用compute_logits与logits_processor。这里把3072维hidden投影到词表；DFly输入不经过这条logits分支。所选checkpoint未开启soft_logits_capping，公式展示普通词表线性投影。


## swa/swa-qkv
[HYV4FlashAttention.forward: projection / norm / RoPE](https://github.com/vllm-project/vllm/blob/926b9ba5d15215e54fb0f928b00008a3b7f8159d/vllm/models/hy_v4_flash/nvidia/attention.py#L205)

[HYV4FlashAttention: DSA/SWA head selection](https://github.com/vllm-project/vllm/blob/926b9ba5d15215e54fb0f928b00008a3b7f8159d/vllm/models/hy_v4_flash/nvidia/attention.py#L55)

SWA同样先做1600维融合投影、Q/latent各自RMSNorm、Q上投影及64维MRoPE。此层主query为64头、θ=10000。QKV路径准备归一化latent512和位置段64；实际cache写入/读取由MLA调用管理，不是fused_qkv_a_proj GEMM本身的副作用。图中cache箭头表达数据依赖，不增加独立写入kernel，也不运行IndexPool。


SWA缓存执行边界：[HYV4MLAAttention._indexer_and_attn: backend boundary](https://github.com/vllm-project/vllm/blob/926b9ba5d15215e54fb0f928b00008a3b7f8159d/vllm/models/hy_v4/nvidia/attention.py#L790)。投影图的缓存箭头表示逻辑数据流；实际cache写入/读取由MLA调用管理，不声称GEMM同时完成所有步骤。
