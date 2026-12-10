Document-Kind: model-knowledge
Authoring: agent-generated, source-grounded
Model: Hy4-flash-FP8
Source-Revisions: vLLM 926b9ba5d15215e54fb0f928b00008a3b7f8159d; HF 8ae0de2741c06143d5f6132f980c52cc46abf287; Ascend 4140ea23b729adf2a11b535f9e913c9700088469
Content-Status: draft

## overview — 模型总览
42层混合注意力语言主干，视觉与条件记忆支路，以及可选DFly草稿。

### embedding — Token embedding
token_ids [T] → X [T,3072]

词嵌入进入主干；视觉向量由多模态包装层合并，不把视觉模型误当作纯文本checkpoint。

### vision-input — 图像 / 视频嵌入支路
视觉特征 →3072维→替换视觉占位符

视觉处理器、27层ViT与merger形成视觉嵌入，与文本embedding在进入语言主干前合流；无图像时仅走文本。详见视觉模块。

### stack — Decoder ×42（指定层内插入Engram）
hidden → 12 DSA + 30 SWA → hidden

主干循环内部：仅在0-based L1/11/21/31的attention前插入Engram；不是全局先执行一次Engram。L0为Dense，其余41层latent MoE；12 DSA /30 SWA。

### head — iHC head → final norm → logits
[T,4,3072] → [T,3072] → [N_logits,120832]

四流归约之后做final RMSNorm；forward返回hidden，runtime另调compute_logits。

## layer — Decoder / iHC
每个子块前归约四流，子块输出后重新写回；Flash增加sandwich norm。

### pre — hc_pre + RMSNorm
[T,4,3072] → [T,3072]

iHC pre从四条残差流加权归约并产生post门；其内部RMS和子块input_layernorm不是同一次归一化。

### attn — DSA 或 SWA → output norm
[T,3072] → [T,3072]

两种注意力共享压缩MLA；DSA32头，SWA64头。sandwich_norm=true且dsa_skip_attn_post_norm=false，输出投影后都有RMSNorm。

### post — Attention hc_post
y[T,3072] + H[T,4,3072] → H′

hc_post无可训练投影；先完成attention残差更新，再为MLP归约和归一化。

### mlp-pre — MLP hc_pre + RMSNorm
H′[T,4,3072] → û[T,3072] + d[T,4]

iHC pre从四条残差流加权归约并产生post门；其内部RMS和子块input_layernorm不是同一次归一化。

### mlp — Dense / latent MoE → output norm
[T,3072] → [T,3072]

L0 Dense中间宽13824；MoE另有1536维路由latent。MLP输出norm之后再hc_post，不能把norm画到残差加法之后。

### mlp-post — MLP hc_post
v[T,3072] + H′ → H″[T,4,3072]

将MLP输出写回四条流，得到下一decoder的输入。融合边界可能把本层post与下一层pre/RMSNorm一起运行，图中分解不等于独立kernel。

## dsa — DSA / IndexPool
12个DSA层使用4-token gated pooling，选择历史组并展开，而非旧HY4逐token细选。

### qkv — QKV 投影 / 旋转 / 主缓存
X→q_c1024 + c512 + kᴿ64；Q→32×256

一次fused_qkv_a_proj的两个packed段是q_a(1024)与kv_a(512+64)，数学上再拆成三部分。q_a和512维latent分别RMSNorm；q_b恢复Q的192+64维，只有64维位置段做MRoPE。主MLA缓存存归一化latent c与旋转后的kᴿ，不存每头展开的全部K/V。

### pool — 4-token gated pooling
X→128维token key→4-token组key→FP8池化缓存

token_key先RMSNorm；value/gate投影加intra-group APE，以组内softmax逐通道加权，pooled key再norm、RoPE/Hadamard与FP8。不是取4个token的最大值。

### selection — Indexer query / 打分 / 选组展开
q_c + X + 池化key →511历史组+当前尾组

group_topk=512，但代码历史预算是512−1=511；选中历史组展开4个位置，当前未完成组单独附加并受causal约束。skip_fine_select=true，不能宣称还有一次逐token fine Top-K。

### mla — Sparse MLA 吸收计算 / sink / 输出
Q + 主cache(c512,kᴿ64) + I_t → O→gate→o_proj→norm

候选内主注意力重新打分；可吸收K上投影到Q并先聚合latent再做V上投影，不要求恢复全部历史K/V。sink只入分母，逐元素gate在o_proj之前。

## swa — SWA 滑窗注意力
30层只看最近512个可见位置，仍使用latent512+位置64缓存。

### window — 窗口位置索引
position t → [max(0,t−511),t]

窗口包含当前token，共最多512个。直接根据metadata生成索引，不运行压缩Indexer，不做全历史组打分。

### swa-attn — 64头滑窗 MLA
q_a1024 → [T,64,256]；KV512+64

64是SWA主查询头数，不能沿用DSA的32。位置旋转θ=10000，与DSA的1e7分开。

### swa-out — gate → o_proj → norm
64×256 → 3072 → post_proj_norm

paged后端只访问有效滑动页，不应在图中声称重新gather所有已淘汰历史。sink和逐元素门控仍生效。

## moe — Latent MoE
Flash是512选16，routed分支先降到1536维；shared仍在3072维输入上计算。

### input — MoE 输入分叉
X[T,3072]→router / routed down / shared

同一个归一化输入分发给三条依赖：router计算选谁，routed down生成专家输入，shared直接吃原始3072维输入。router的输出不是hidden。

### router — FP32 router / Top-16
X [T,3072] → logits [T,512] → ids/weights [T,16]

按sigmoid分数加expert_bias选专家；混合权重用未加bias的分数归一化后乘3.998。不是旧HY4的256选8与2.827。

### latent — Routed down 投影
X3072 → z1536

所有路由专家共享一个3072→1536投影，减少专家计算与通信所需hidden宽度。它与MLA缓存latent是两套独立参数。

### expert — Clamped SwiGLU
z1536 + ids/weights → 加权专家输出1536

gate仅截上界10，up截±10；先截激活再SiLU相乘。专家gate不同于路由gate。

### up — Routed up 投影
U1536 → Yᵣ3072

先在latent空间加权聚合，再通过共享up映射回主hidden空间；在线性条件下等价于逐专家up后再相加。

### shared — Shared FFN
原始X3072 → 中间1536 → Yₛ3072

一个shared专家始终参与，每token都计算，输入原始X不经过routed down；使用普通SwiGLU，不做routed专家的clamp。

### combine — Routed + shared → sandwich norm
Yᵣ3072 + Yₛ3072 → Y3072

合并两支后做一次RMSNorm，再交给MLP hc_post。符合条件时LatentUpProjection把shared作为GEMM累加输入，并与TP all-reduce/norm融合；不保证有独立Add kernel。

## engram — Engram 条件记忆
原始token的2/3-gram哈希查表，在指定Decoder之前更新iHC流。

### hash — token lookback → n-gram hashes
raw input ids + 前2个token → 2/3-gram桶

配置max_ngram=3，查表有2类n-gram、每类8头，每头768维。1-based层号2/12/22/32映射0-based1/11/21/31；不能直接画在L2/12/22/32。

### lookup — 查表 + per-head norm + 投影
16×768=12288 → key/value投影3072

Embedding按hash地址读取；不是主词表embedding。lookup_table用于token映射，不能与大embedding权重混淆；推理可采用不同分片/卸载策略。

### update — 逐流相似度门控与更新
hidden [T,4,3072] + keys/value → hidden

Q来自每条现有hidden流，K来自记忆投影；归一化点积做带符号平方根再sigmoid。更新还带hc_scale，不能简写成普通cross-attention。

## vision — 视觉与多模态入口
所选权重是ForConditionalGeneration，需展示视觉路径与文本合流。

### patch — Patch16 + 插值位置嵌入
RGB → resize/patch16 → hidden1152

视觉预处理由HYV4多模态处理器负责；图像分辨率是策略上限，不能把任意输入都写成固定token数。视频包含帧处理。

### vit — ViT ×27
1152维 →16头视觉注意力/MLP →1152维

使用共享HYV4视觉实现，不能套用文本MLA的512维缓存或Top-16专家。视觉MLP中间宽4304；含2D位置处理。

### projector — RMSNorm → 2×2 merger → 文本合流
视觉特征 → merge2×2 / adapter →3072维

MRoPE与image/video特殊token标记控制多模态位置；处理器按图像网格决定视觉token数。adapter为rmsnorm_mlp_adapter。

## dfly — DFly 草稿 / Ascend 说明
checkpoint含5层DFly，不是旧模型的1层MTP；主干num_nextn_predict_layers=0不表示无草稿。

### fusion — Anchor 与目标hidden融合
anchor embedding A[B,3072] + Htarget[B,3072] → fused anchor

slot0先归一化anchor词嵌入与目标模型最后接受token的hidden，拼接后eh_proj，再用可学习逐通道gate残差更新anchor。其他query槽用mask token嵌入。

### draft — 5层草稿 / 目标KV与索引复用
[B×6,3072] + 目标KV/索引 → draft hidden

草稿采用5个普通decoder层（不是主干iHC/Engram/MoE复制），从目标DSA层25/29/33/37/41复用历史KV与索引，并加入当前草稿位置的因果候选。草稿配置禁用Engram与routed latent，EP也关闭；最终norm后交给hidden correction。

### correction — 逐槽 hidden correction → 共享LM头
draft slot hidden + previous sampled draft id → 下个候选

5个槽的hidden并行获得，但候选采样逐槽进行：把上一token的embedding与本槽hidden归一化拼接，通过SwiGLU correction残差更新，再用目标共享LM头采样。不是5次重新运行42层主干。

### verify — 目标模型验证（引擎边界）
草稿候选 → target verifier → 接受前缀 / bonus token

候选仍由目标模型验证，拒绝后的候选不能当成已生成输出。本图以模型边界介绍DFly，不展开引擎的接受采样算法。Ascend教程5-token配置是部署策略，不等于CUDA kernel已在NPU运行。

### ascend — 950DT部署语义
FP8 checkpoint / FP8 KV / BF16 compute / EP

固定Ascend教程声明仅验证950DT，A2/A3未验证；使用Runner V2、async、Engram offload配置。镜像标签可变，不宣称本页执行过部署与性能测试。

## 原生画布 / L0 Dense
X[T,3072] → gate/up各13824 → Y[T,3072]

L0使用普通Dense SwiGLU，不做Top-K路由，也不经过1536维routed latent投影。gate/up在运行时打包为一个27648维投影，SiLU门控后down回3072，再做一次sandwich RMSNorm；随后才由MLP hc_post写回四流。Dense不使用routed专家的clamp。


## overview/hc-head
H[T,4,3072] → Z_target[T,3072]（LM头之前）

42层Decoder之后，只做四流归约与final RMSNorm，输出目标hidden。它同时供LM head和可选DFly使用；此节点尚未产生logits。最后一层hc_post、归约与norm可能由融合边界kernel完成，图中为数学分解。


## overview/logits
Z_selected[N_logits,3072] → logits[N_logits,120832]

引擎选择需要输出logits的hidden行，再调用compute_logits与logits_processor。这里把3072维hidden投影到词表；DFly输入不经过这条logits分支。所选checkpoint未开启soft_logits_capping，公式展示普通词表线性投影。


## swa/swa-qkv
X[T,3072] → Q[T,64,256]；cache保存c512+kᴿ64

SWA同样先做1600维融合投影、Q/latent各自RMSNorm、Q上投影及64维MRoPE。此层主query为64头、θ=10000。QKV路径准备归一化latent512和位置段64；实际cache写入/读取由MLA调用管理，不是fused_qkv_a_proj GEMM本身的副作用。图中cache箭头表达数据依赖，不增加独立写入kernel，也不运行IndexPool。
