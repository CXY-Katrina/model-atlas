Document-Kind: model-knowledge
Authoring: agent-generated, source-grounded
Model: Hy4-flash-FP8
Source-Revisions: vLLM 926b9ba5d15215e54fb0f928b00008a3b7f8159d; HF 8ae0de2741c06143d5f6132f980c52cc46abf287; Ascend 4140ea23b729adf2a11b535f9e913c9700088469
Content-Status: draft

统一按行向量计算：X[T,3072]，权重W[out,in]，Linear(X)=XWᵀ；图中shape为全模型逻辑维度，TP本地维度需除以并行度。

T：本次处理的query token数，不是历史长度；L：某请求当前可见历史token数；t/j：同一请求中的query/key逻辑位置（0-based）。

X：子块输入[T,3072]；H：iHC残差[T,4,3072]；i=1…4为残差流，l=0…41为decoder层号。

σ：逐元素sigmoid；⊙：同形逐元素乘；concat与竖线|：沿特征轴拼接；Wᵀ：权重转置；省略token批轴时等式按每个token成立。

RMSNorm(x;γ,ε)=γ⊙x/√(mean_d(x_d²)+ε)；沿最后特征轴，γ为对应模块的可学习向量。主干ε=1e−5，Engram gated-update使用FP32机器epsilon。

softmax_r(a_r)=exp(a_r)/Σ_u exp(a_u)，归一化仅沿下标所指轴；ReLU(z)=max(z,0)；clip(z,a,b)逐元素截断；所有公式是数学分解，FP8/BF16舍入以kernel为准。

## overview/embedding
$$X=\operatorname{Embed}(\mathrm{ids})$$

T：本次token数

3072：hidden_size

vocab=120832

## overview/vision-input
$$X[\mathrm{visual\ slots}]\leftarrow X_{vision}$$

X_vision：[N_visual,3072]；visual slots：处理器生成的图像/视频占位位置。

## overview/stack
$$\begin{aligned}\tilde H_l&=\begin{cases}\operatorname{Engram}_l(H_l),&l\in\{1,11,21,31\}\\H_l,&\text{otherwise}\end{cases}\\H_{l+1}&=\operatorname{Decoder}_l(\tilde H_l)\end{aligned}$$

H_l/tilde H_l：[T,4,3072]，进入当前层和Engram更新后的四条流。

l为0-based；DSA层0/1/5/9/13/17/21/25/29/33/37/41，其余30层SWA。

## overview/head
$$\mathrm{logits}=\operatorname{LMHead}(\operatorname{RMSNorm}(\operatorname{hc\_head}(H)))$$

N_logits：实际选择输出logits的token数

FP32 head计算不等于所有权重FP32

## layer/pre
$$\begin{aligned}m&=\operatorname{Linear}(\operatorname{RMS}_{\gamma=1}(\operatorname{flat}(H)))\\a_i&=\sigma(s_0m_i+u_i)+10^{-6}\\b_i&=2\sigma(s_1m_{4+i}+u_{4+i})+10^{-6}\\x&=\sum_{i=1}^4a_iH_i,\quad\hat x=\operatorname{RMSNorm}(x)\end{aligned}$$

flat(H)：将4×3072展平为12288；无权重RMS归一化后线性产生m[T,8]。

s_0/s_1：hc_scale[2]；u：hc_base[8]；a_i是pre门，b_i是post门，都不是softmax概率。

x、hat x：[T,3072]；hat表示归一化后的输入；i为残差流编号。

## layer/attn
$$y=\operatorname{RMSNorm}(\operatorname{Attention}(\hat x))$$

ε=1e−5

output norm可融合TP all-reduce

## layer/post
$$H_i'=H_i+b_i y$$

y：attention输出投影及其sandwich norm之后的单流输出。

b_i：attention hc_pre生成的post门，对3072个特征广播；H′仍是[T,4,3072]。

## layer/mlp-pre
$$u=\sum_i c_iH_i',\quad\hat u=\operatorname{RMSNorm}(u)$$

c_i/d_i：MLP分支独立hc_pre产生的pre/post门；计算与attention pre相同，但权重独立。

u/hat u：MLP归约输入与归一化输入[T,3072]。

## layer/mlp
$$v=\operatorname{RMSNorm}(\operatorname{MLP}(\hat u))$$

v：[T,3072]；MLP包含L0 Dense或其他层的routed+shared MoE，sandwich RMSNorm仅做一次。

Dense中间宽13824；MoE中间宽1536；这里的norm在iHC残差加法之前。

## layer/mlp-post
$$H_i''=H_i'+d_i v$$

d_i：MLP pre输出的post门；H″是本层最终四流输出。

## dsa/qkv
$$\begin{aligned}[q_a\mid c_a\mid k^R_0]&=XW_a^T\\q_c&=\operatorname{RMSNorm}(q_a),\quad c=\operatorname{RMSNorm}(c_a)\\{}[q_h^N\mid q^R_{0,h}]&=\operatorname{reshape}_h(q_cW_q^T)\\q_h^R&=R_t(q^R_{0,h}),\quad k^R=R_t(k_0^R)\\\mathrm{cache}[j]&\leftarrow[c_j\mid k_j^R]\end{aligned}$$

W_a：[1600,3072]；q_a/q_c：[T,1024]；c_a/c：[T,512]；k_0ᴿ/kᴿ：[T,64]。

W_q=q_b_proj：[32×256,1024]；h=1…32主注意力头；q_hᴺ192维不旋转，q_hᴿ64维旋转。

R_t：按当前token位置做MRoPE，三个位置轴分段12/10/10（总32个旋转频率对），θ_DSA=1e7。

j：写入token的逻辑位置；主cache实际分页，slot_mapping决定写槽、block_table决定逻辑页到物理页，不是重新gather历史K/V。

## dsa/pool
$$\begin{aligned}u_j&=\operatorname{RMSNorm}(X_jW_{tk}^T)\\{}[v_{g,r}\mid a_{g,r}]&=u_{4g+r}W_p^T\\\pi_{g,r,d}&=\operatorname{softmax}_{r}(a_{g,r,d}+A_{r,d})\\p_{g,d}&=\sum_{r=0}^3\pi_{g,r,d}v_{g,r,d}\\k_g^I&=\operatorname{FP8}(\operatorname{Had}(R_g(\operatorname{RMSNorm}(p_g))))\end{aligned}$$

g：4-token逻辑组；r=0…3：组内成员；d=1…128：索引特征通道。

W_tk token_key_projection：[128,3072]；u_j128维；W_p：[256,128]，key_projection融合value与gate两个128维输出。

A=intra_group_ape：[4,128]；π逐通道沿4个成员softmax，p_g128维；这里v是Indexer的池化value，不是主注意力V。

k_gᴵ：池化后norm、64维RoPE与Hadamard变换的128维索引key，量化尺度与FP8值共同保存。

完整历史组写k_cache；不完整组用tail_cache保留原始token key并在后续补齐，不能把未完成尾组当完整池化历史组。

## dsa/selection
$$\begin{aligned}q_h^I&=\operatorname{Had}(R_t(\operatorname{reshape}_h(q_cW_I^T)))\\\alpha_h&=(XW_\alpha^T)_h/\sqrt{16\cdot128}\\s_{t,g}&=\sum_{h=1}^{16}\alpha_{t,h}\operatorname{ReLU}(\langle q_{t,h}^I,k_g^I\rangle)\\\mathcal G_t&=\operatorname{TopK}_{511}(s_{t,g};\ g<\lfloor t/4\rfloor)\\\mathcal I_t&=\{4g+r:g\in\mathcal G_t,0\le r<4\}\cup\{4\lfloor t/4\rfloor,\ldots,t\}\end{aligned}$$

W_I query_projection：[16×128,1024]，query来自归一化q_c；W_α head_weight_projection：[16,3072]，α来自原始子块输入X。

h=1…16：Indexer头，和DSA32个主头不同；每个query只生成一份I_t给所有主注意力头使用。

α是带符号的线性头权重，未做sigmoid或softmax；每头点积先ReLU，再乘α并沿索引头求和。FP8反量化尺度实际折进kernel权重。

g<t/4：仅已完成历史组参与Top-K；短历史按可用组数，越界填−1。tail当前组独立加入并按token causal边界裁掉未来。

group_topk=512包含tail保留位，所以历史预算511；展开后有效候选≤2048，int32 buffer含−1 padding；skip_fine_select=true，无逐token fine Top-K。

## dsa/mla
$$\begin{aligned}K_{j,h}^N&=c_jW_{K,h}^T,\quad V_{j,h}=c_jW_{V,h}^T\\\tilde q_h&=q_h^NW_{K,h}\\S_{h,j}&=(\tilde q_hc_j^T+q_h^R(k_j^R)^T)/\sqrt{256}+M_{t,j}\\P_{h,j}&=\frac{e^{S_{h,j}}}{\sum_{k\in\mathcal I_t}e^{S_{h,k}}+e^{b_h}}\\z_h&=\sum_{j\in\mathcal I_t}P_{h,j}c_j,\quad O_h=z_hW_{V,h}^T\\Y&=\operatorname{RMSNorm}((\operatorname{concat}_h O_h\odot\sigma(XW_g^T))W_o^T)\end{aligned}$$

W_K,h：[192,512]；W_V,h：[256,512]，来自kv_b_proj每头的K/V切片；逻辑Kᴺ192维与V256维不必为全部历史显式恢复。

q_hᴺ[1,192]乘W_K,h[192,512]得到tilde q_h[1,512]；先与缓存c_j做点积，等价于先恢复Kᴺ再点积。

P：[32,候选位置数]；z_h512维是对latent加权求和，最后乘W_V,hᵀ得O_h256维；投影与加权求和可交换。

M_t,j：有效token为0，causal未来、无效−1及padding为−∞；Top-K选中组不替代主注意力mask。

b_h：每主头一个learnable sink，只加softmax分母，无对应V；真实token概率和通常<1，连同sink概率才为1。

W_g：[8192,3072]逐元素gate；concat_h O_h：[T,8192]；W_o：[3072,8192]；输出Y[T,3072]。

以上为吸收式数学等价分解；实际MLAAttention按prefill/decode和后端选择kernel，并按block_table/sequence lengths寻址；未宣称创建全历史K/V或独立S/P张量。

## swa/window
$$\mathcal I_t=\{j:\max(0,t-511)\le j\le t\}$$

sliding_window=512

window_size=[511,0]

不足窗口保留有效前缀

t/j：当前query/key逻辑位置；I_t：可见窗口集合。窗口元数据按请求隔离，不跨请求混用索引。

## swa/swa-attn
$$\begin{aligned}S_{h,j}&=(q_h^N(K_{j,h}^N)^T+q_h^R(k_j^R)^T)/\sqrt{256}+M_{t,j}\\P_{h,j}&=e^{S_{h,j}}/(\sum_{k\in\mathcal I_t}e^{S_{h,k}}+e^{b_h})\\O_h&=\sum_{j\in\mathcal I_t}P_{h,j}V_{j,h}\end{aligned}$$

h=1…64主头；q_hᴺ/K_j,hᴺ192维，q_hᴿ/k_jᴿ64维，V_j,h256维；Q上投影来自q_c1024。

I_t为window节点定义的最近≤512位置；M为causal/invalid mask；b_h为只入分母的sink。

W_K,h/W_V,h与DSA同样是512维latent的K/V上投影，吸收等价式见DSA MLA节点；θ_SWA=10000。

O_h：[T,256]；所有64头输出拼接为[T,16384]，尚未o_proj。

## swa/swa-out
$$Z=\operatorname{RMSNorm}(((O\odot\sigma(g))W_o^T))$$

g：从3072维输入投影到16384

W_o：[3072,16384]

O=concat_h O_h：[T,16384]；g=XW_gᵀ同形；σ为逐元素sigmoid；Z为最终[T,3072]单流输出。

## moe/input
$$X\longrightarrow\{\operatorname{Router},\operatorname{Down},\operatorname{Shared}\}$$

X为本MoE子块入口[T,3072]，来自MLP hc_pre与RMSNorm。

## moe/router
$$\begin{aligned}r&=XW_r^T,\quad p=\sigma(r)\\\mathcal E&=\operatorname{TopK}_{16}(p+b)\\w_e&=3.998\,p_e/\sum_{j\in\mathcal E}p_j\end{aligned}$$

W_r：[512,3072]，router以FP32计算；r/p/b每token512维，b是expert correction bias，仅影响入选。

E是16个入选专家的索引集合；e/j均指专家编号，不是token位置；w_e取未加bias的p_e归一化，Σw=3.998。

## moe/latent
$$z=XW_{down}^T$$

W_down=routed_expert_down_proj：[1536,3072]；z：[T,1536]，仅routed专家分支使用。

## moe/expert
$$\begin{aligned}E_e(z)&=[\operatorname{SiLU}(\min(zW_{1,e}^T,10))\odot\operatorname{clip}(zW_{3,e}^T,-10,10)]W_{2,e}^T\\U&=\sum_{e\in\mathcal E}w_eE_e(z)\end{aligned}$$

W_1,e/W_3,e：[1536,1536]分别为专家gate/up；W_2,e：[1536,1536]为专家down，和共享routed down不是同一个。

E_e(z)：第e专家输出[T,1536]；U：按router权重聚合后的latent[T,1536]；仅执行被选的16/512个routed专家。

gate仅clamp上界10，up截±10；SiLU(a)=aσ(a)。图示为数学分解，实际融合MoE内部完成路由/专家/合并。

## moe/up
$$Y_r=UW_{up}^T$$

W_up=routed_expert_up_proj：[3072,1536]；Y_r：[T,3072]。

## moe/shared
$$Y_s=[\operatorname{SiLU}(XW_{s,g}^T)\odot(XW_{s,u}^T)]W_{s,d}^T$$

W_s,g/W_s,u：[1536,3072]；W_s,d：[3072,1536]；Y_s：[T,3072]。

shared不参与Top-16选择，也不再次乘3.998。

## moe/combine
$$Y=\operatorname{RMSNorm}(Y_r+Y_s)$$

Y为MoE完整输出[T,3072]；Y_r/Y_s分别为路由/共享分支。

## engram/hash
$$h_{n,a}=\operatorname{Hash}_{n,a}(x_{t-n+1:t})$$

n=2/3

a=0…7

pad=120002

跨chunk上下文由lookback维护

## engram/lookup
$$[K_1\mid\cdots\mid K_4\mid V]=\operatorname{Norm}_{768}(\operatorname{Lookup}(h))W_{mem}^T+b_{mem}$$

h：[T,16]的hash桶地址；每头查768维，拼接记忆向量[T,12288]，沿每个768维head独立RMSNorm。

W_mem：[5×3072,12288]，实际为4份key_projs和1份value_proj；b_mem：[5×3072]，checkpoint有bias。

K_i：[T,3072]，对应第i条iHC流；V：[T,3072]为共同value更新信号，与主注意力V不同。

## engram/update
$$\begin{aligned}\hat q_i&=\operatorname{RMSNorm}(H_i;\gamma^q_i,\epsilon_f),\quad\hat k_i=\operatorname{RMSNorm}(K_i;\gamma^k_i,\epsilon_f)\\d_i&=\langle\hat q_i,\hat k_i\rangle/\sqrt{3072}\\a_i&=\sigma(\operatorname{sign}(d_i)\sqrt{\max(|d_i|,10^{-6})})\\v_d&=\gamma_d^{pre} V_d/\sqrt{\operatorname{mean}(V^2)+\epsilon_f}\\H'_{i,d}&=\begin{cases}H_{i,d}+(a_i+s_{i,d})v_d,&\exists h\ge0\\H_{i,d},&\text{all hashes}<0\end{cases}\end{aligned}$$

i=1…4：残差流；d=1…3072：特征通道；d_i是相似度标量，不是通道下标d。

γ_i^q/γ_i^k：[3072]分别为query/key RMSNorm可学习权重；ε_f为float32机器epsilon。

s_i,d=hc_scale_weight：[4,3072]逐流逐通道；γ_d^pre=unified_pre_gamma：[3072]，不能写成每流一个标量scale。

a_i为每流一个sigmoid门，对所有通道广播；value信号v[T,3072]再与门及逐通道scale相乘。

只有当前token任意hash地址有效（≥0）才更新；实际kernel在BF16张量边界舍入，公式省略舍入。

## vision/patch
$$X_{patch}=\operatorname{Conv2D}_{16,\ stride16}(\mathrm{patches})+\operatorname{Interp}(E_{pos},\mathrm{grid})$$

patches：处理器按图像/视频网格展开的RGB 16×16块；patch卷积从3通道映射到1152维。

E_pos：learned二维位置表（保留第0项，实际插值其余项）；grid=(temporal,height,width)为处理后patch网格；Interp按实际空间大小插值。

T_visual：由网格决定的patch数量，无固定单图token数；temporal_patch_size=1。

## vision/vit
$$X' = \operatorname{ViT}_{27}(X_{patch})$$

X_patch/X′：[N_patch,1152]；ViT_27：27个视觉Transformer块；16头，每头72维；MLP中间宽4304，GELU激活。

二维RoPE θ=10000，处理的是视觉空间位置；与文本MRoPE和文本MLA不是同一条计算路径。

## vision/projector
$$\begin{aligned}A&=\operatorname{Conv}_{1\times1}(\operatorname{GELU}(\operatorname{Conv}_{2\times2,\ stride2}(\operatorname{RMSNorm}(X'))))\\X[\mathrm{visual\ slots}]&\leftarrow\operatorname{FormatGrid}(A)\end{aligned}$$

X′：ViT输出1152维；merger先沿1152维RMSNorm；2×2 stride2卷积中间宽4608=1152×4；1×1卷积输出3072。

A：空间下采样后的3072维视觉网格；FormatGrid按代码插入newline/可选额外标记并处理视频帧，token数以处理器/配置为准。

X：[T,3072]文本embedding；visual slots为图像/视频占位位置。视频temporal_patch=1、compression flags=false，不能把单图数量直接套给视频。

## dfly/fusion
$$A'=A+g\odot([\operatorname{RMSNorm}(A)\mid\operatorname{RMSNorm}(H_{target})]W_f^T)$$

B：活跃请求数；A/H_target：[B,3072]；W_f=eh_proj：[3072,6144]；g：[3072]逐通道学习门，不是额外sigmoid。

slot0为anchor，block_size=6时其后有5个草稿槽；query_width由运行时num_speculative_tokens+1决定。

## dfly/draft
$$D=\operatorname{RMSNorm}(\operatorname{Draft}_{5}(\mathrm{query};\mathrm{KV}_{target},\mathcal I_{target}))$$

D：[B,Q,3072]草稿hidden；Q=num_speculative_tokens+1，展示的5-token例子Q=6。

目标层号均0-based；每草稿层对应一目标层；主干num_nextn_predict_layers=0不意味着没有DFly。

target_index_topk=2048；buffer补上本地/草稿候选后按128对齐；逻辑索引复用不等于复制整套权重或每次拷贝全部KV。

## dfly/correction
$$\begin{aligned}C_s&=[\operatorname{RMSNorm}(D_s)\mid\operatorname{RMSNorm}(\operatorname{Embed}(x_{s-1}))]\\\tilde D_s&=D_s+[\operatorname{SiLU}(C_sW_{cg}^T)\odot C_sW_{cu}^T]W_{cd}^T\\x_s&\sim\operatorname{Sampler}(\operatorname{LMHead}(\tilde D_s))\end{aligned}$$

s=1…5：草稿槽；x_0为anchor token，x_s是新候选token id；D_s：[B,3072]。

C_s：[B,6144]；correction中间宽3072；W_cg/W_cu：[3072,6144]，W_cd：[3072,3072]。

共享目标embedding与LM head；Sampler表示运行时采样策略，不声明固定贪心或温度。

## dfly/verify
$$\mathrm{accepted\ prefix}=\operatorname{TargetVerify}(x_1,\ldots,x_5)$$

TargetVerify：引擎验证接口的概念边界，不是checkpoint独立算子或权重；未声明接受率或性能。

## dfly/ascend
$$\mathrm{FP8\ weights}\;\longrightarrow\;\mathrm{BF16\ compute},\quad \mathrm{FP8\ KV}$$

这些是固定Ascend教程示例的部署设置，不是CUDA代码推导或本页面性能实测。

EP：expert parallelism；Runner V2：vLLM第二代模型运行器；PD：Prefill/Decode分离。

单机/Prefill开prefix cache；PD Decode关闭；Decode开启5-token DFly与async，Engram支持offload；仅950DT验证，A2/A3未验证。

## layer/dense
$$\begin{aligned}[g\mid u]&=XW_{gu}^{T}\\a&=\operatorname{SiLU}(g)\odot u\\Y&=\operatorname{RMSNorm}(aW_d^T)\end{aligned}$$

X：[T,3072]，来自MLP hc_pre及输入RMSNorm。

W_gu：[27648,3072]，打包gate_proj与up_proj；g/u各[T,13824]。

SiLU(g)=g⊙σ(g)；a：[T,13824]；W_d=down_proj：[3072,13824]。

Y：[T,3072]，包含post_fc2_norm；随后执行MLP hc_post，不能在残差加法之后才做本节点的norm。


## overview/hc-head
$$\begin{aligned}m&=\operatorname{RMS}_{\gamma=1}(\operatorname{flat}(H))W_h^T\\a_i&=\sigma(s\,m_i+b_i)+10^{-6}\\z&=\sum_{i=1}^4a_iH_i\\Z_{target}&=\operatorname{RMSNorm}(z;\gamma_o,10^{-5})\end{aligned}$$

H：[T,4,3072]，最后一层MLP hc_post后的四流；flat(H)：[T,12288]。

W_h=hc_head_fn：[4,12288]；m：[T,4]。门控前的无权重RMS沿12288维，epsilon=1e−5。

s=hc_head_scale：[1]，b=hc_head_base：[4]；a_i为每token每流的sigmoid门，并加hc_eps=1e−6，四个门不要求和为1。

H_i：[T,3072]；z与Z_target：[T,3072]；γ_o=model.norm.weight：[3072]。

Z_target是LM头之前的目标hidden。图中箭头从它分到LM head与DFly，不从logits分支取输入。实际门控FP32/张量舍入以固定实现为准。


## overview/logits
$$\mathrm{logits}=Z_{selected}W_{lm}^{T}$$

Z_selected：[N_logits,3072]，从目标hidden中由运行时选定的行。

N_logits：本次实际请求logits的token数，不保证等于所有T行。

W_lm=lm_head.weight：[120832,3072]；输出轴为token行与词表。

目标hidden可复用给DFly；DFly共享LM头来采样自身候选，不表示把主模型logits当作hidden。


## swa/swa-qkv
$$\begin{aligned}[q_a\mid c_a\mid k^R_0]&=XW_a^T\\q_c&=\operatorname{RMSNorm}(q_a),\quad c=\operatorname{RMSNorm}(c_a)\\{}[q_h^N\mid q^R_{0,h}]&=\operatorname{reshape}_h(q_cW_q^T)\\q_h^R&=R_t(q^R_{0,h}),\quad k^R=R_t(k_0^R)\\\mathrm{cache}[j]&\leftarrow[c_j\mid k_j^R]\end{aligned}$$

X：[T,3072]；W_a：[1600,3072]；打包段q_a1024与kv_a(512+64)，数学上再拆成三部分。

q_a/q_c：[T,1024]；c_a/c：[T,512]；k₀ᴿ/kᴿ：[T,64]；两个RMSNorm的epsilon=1e−5。

W_q=q_b_proj：[64×256,1024]；h=1…64；q_hᴺ192维、q_hᴿ64维。

R_t：按当前token位置的MRoPE，频率分段12/10/10（32对，对应64旋转维）；本层θ_SWA=10000。

主缓存写入[c_j | k_jᴿ]。slot_mapping控制写槽，block_table控制读页，seq_lens与窗口索引控制有效范围；不是恢复全部历史K/V。
