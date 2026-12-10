// Reading steps for the fixed HY4-Flash DFly implementation.
export const dflySteps:Record<string,{label:string;formula:string}[]>={
 "dfly/fusion":[
  {label:"归一化 anchor 与目标 hidden，拼成一份输入。",formula:String.raw`C=[\operatorname{RMSNorm}(A)\mid\operatorname{RMSNorm}(H_{target})]`},
  {label:"投回 hidden 宽度，用学习门控制补充量。",formula:String.raw`A'=A+g\odot(CW_f^T)`}
 ],
 "dfly/draft":[
  {label:"用融合 anchor 加 mask 槽，准备一次草稿查询。",formula:String.raw`U=[A',E_{mask},\ldots,E_{mask}],\quad Q=1+N_{draft}`},
  {label:"5 层草稿网络复用指定目标层的历史 KV 与索引。",formula:String.raw`\bar D=\operatorname{Draft}_{5}(U;\mathrm{KV}_{target},\mathcal I_{target})`},
  {label:"归一化输出；每个草稿槽得到一份待修正 hidden。",formula:String.raw`D=\operatorname{RMSNorm}(\bar D)`}
 ],
 "dfly/verify":[
  {label:"把候选交给目标模型验证；这一步属于推理引擎。",formula:String.raw`\mathrm{accepted\ prefix}=\operatorname{TargetVerify}(x_1,\ldots,x_{N_{draft}})`}
 ],
 "dfly/ascend":[
  {label:"权重与计算精度：教程的部署设置，不是模型层公式。",formula:String.raw`\mathrm{FP8\ weights}\;\longrightarrow\;\mathrm{BF16\ compute}`},
  {label:"KV 缓存用 FP8，草稿数量设为 5。",formula:String.raw`\mathrm{KV\ dtype}=\mathrm{FP8},\quad N_{draft}=5`}
 ]
};
export const dflyTerms:Record<string,[string,string][]>= {
 "dfly/fusion":[["anchor / x₀","本轮起点：当前已确定的最后一个 token，放在槽0；不是每个槽各有一个 anchor。"],["A / H_target","anchor 的词嵌入 / 目标模型最后接受 token 的 hidden；均为 [B,3072]。"],["C / W_f","拼接向量 [B,6144] / eh_proj 权重 [3072,6144]。"],["g / A′","3072维可学习逐通道门（不再 sigmoid）/ 融合后的 anchor。"],["B","当前活跃请求数。"]],
 "dfly/draft":[["N_draft / Q","候选数 / 查询槽数；5 个候选对应 1 个 anchor＋5 个 mask 槽。"],["KV_target / I_target","复用对应目标层的历史缓存 / 候选位置索引。"],["Draft₅ / D","5 层草稿网络 / 输出 [B,Q,3072]；尚未采样成 token。"]],
 "dfly/correction":[["s / xₛ₋₁","当前槽编号 / 上一个已采样候选；第一槽使用 anchor token x₀。"],["Dₛ / Cₛ","本槽 hidden [B,3072] / 与前一 token 嵌入的拼接 [B,6144]。"],["W_cg / W_cu / W_cd","SwiGLU gate、up、down 权重；中间宽度为 3072。"],["D̃ₛ / xₛ","修正后 hidden / 经共享 LM head 和采样器得到的候选。"]],
 "dfly/verify":[["x₁…x_N","草稿候选，尚不是最终输出。"],["TargetVerify","目标模型与引擎的验证边界；不表示固定贪心或某一种接受算法。"],["accepted prefix","从首个候选开始被接受的连续前缀；拒绝后的候选不能直接输出。"],["bonus token","验证路径还可提供后续 token，具体由引擎采样规则决定。"]],
 "dfly/ascend":[["FP8 / BF16","低精度权重与 KV 存储 / 计算精度，按固定教程设置。"],["EP / PD","专家并行 / Prefill 与 Decode 分离。"],["prefix cache","教程单机与 Prefill 开启，PD Decode 关闭。"],["运行环境","固定教程仅验证 950DT；Decode 配置 DFly 5 候选与 async，Engram 可 offload。"]]
};
export const dflyNotes:Record<string,Record<number,string>>={
 "dfly/draft":{1:"层号从0计：草稿0→目标25，1→29，2→33，3→37，4→41。复用各层历史 KV/索引，并加入当前草稿位置的因果候选。"},
 "dfly/correction":{0:"xₛ₋₁ 表示前一个 token：第1槽取 anchor x₀；第2槽起，取前一槽刚采样的候选。例如候选为“北京、吃”，则第2槽输入“北京”，第3槽输入“吃”的词嵌入，分别与本槽 hidden 拼接。",2:"草稿槽 hidden 由同一次前向计算获得，但候选按 s=1…N_draft 依次修正与采样；xₛ 会作为下一槽的输入。"},
 "dfly/verify":{0:"① 复用历史 KV，候选块经过目标42层，计算各位置的下一 token 分数。② 引擎按采样规则接受连续前缀，接到 anchor 后。③ 首次拒绝后丢弃余下草稿并采样替代 token；全接受可追加 bonus token。"},
 "dfly/ascend":{1:"以上为固定 Ascend 教程配置，不表示本页已在 NPU 上验证精度或性能。"}
};
