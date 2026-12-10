import katex from "katex";
import { dflySteps, dflyTerms, dflyNotes } from "./dfly-formulas";
import type { FlashOp } from "./canvas";
import summaries from "./formula-summaries.json";
const stepNotes:Record<string,string[]>={
 "dsa/qkv":["一次投影得到查询中间量、KV latent、位置 key。","分别归一化，保持维度不变。","从查询中间量生成 32 个头的内容段与位置段。","仅旋转 64 维位置段，加入位置关系。","每 token 保存 512+64 维；实际读写由 MLA 后端管理。"],
 "swa/swa-qkv":["一次投影得到查询中间量、KV latent、位置 key。","分别归一化，保持维度不变。","生成 64 个头，每头 192+64 维。","只旋转位置段；SWA 的 θ 为 10000。","主缓存保存 latent 和位置 key，不存全部展开的 K/V。"],
 "dsa/pool":["从每个 token 提取 128 维索引特征。","为组内成员生成池化内容和门分数。","每个特征通道在 4 个成员之间分配权重。","按权重汇成一个组向量。","归一化、位置处理与变换后量化，供后续打分。"],
 "dsa/selection":["从 q_c 生成 16 个索引查询头。","从 X 生成带符号的头权重，不是概率。","计算当前 query 对各历史组的检索分数。","只在完成的历史组中选最多 511 组。","展开组内位置，再补当前尾组；总候选不超过 2048。"],
 "dsa/mla":["说明 latent 如何对应逻辑 K/V，不要求恢复全历史张量。","把 K 的投影吸收到当前 Q 一侧。","内容匹配与位置匹配相加，并屏蔽非法位置。","加入 sink 分母；真实 token 的概率和通常小于 1。","先汇总 latent 再投影成 V 输出，避免展开历史 V。","逐通道 gate 后投影、归一化，送回残差路径。"],
 "swa/swa-attn":["窗口内计算内容与位置匹配，并应用 mask。","分配注意力权重，sink 仅占分母。","按概率汇总 value，得到每头上下文。"],
 "moe/router":["为全部 512 个专家算独立 sigmoid 分数。","加修正 bias 后选 16 个专家。","用未加 bias 的分数归一化，再乘 3.998。"],
 "moe/expert":["每个入选专家做带截断的 SwiGLU。","按 router 权重汇总 16 个专家结果。"],
 "layer/dense":["打包生成 gate 与 up 两路。","SiLU 门逐通道筛选 up 特征。","投回 hidden 后归一化，尚未残差相加。"],
 "overview/hc-head":["从展平四流提取每流的门分数。","sigmoid 生成四个独立门，不要求和为 1。","按门归约四流。","最终归一化，得到 LM head 与 DFly 使用的目标 hidden。"],
 "layer/pre":["从四流生成 8 个门分数。","前四个生成输入归约门。","后四个生成稍后残差写回的门。","加权归约并归一化，得到 attention 输入。"],
 "vision/projector":["归一化后合并 2×2 网格，再投影到 3072 维。","整理网格与标记，替换文本视觉占位位置。"],
 "dfly/correction":["拼接当前槽 hidden 与前一个候选的 embedding。","通过 SwiGLU 修正当前槽，保留原 hidden。","用共享 LM head 和运行时采样器生成当前候选。"]
};
const stepDetails:Record<string,Record<number,string>>={
 ...dflyNotes,
 "dsa/pool":{1:"v 是待合并的特征内容；a 是决定各成员占比的原始门分数，经下一步 softmax 后才成为权重。",4:"组 key k_gᴵ 让后面的查询判断：这组历史是否值得读取。"},
 "dsa/selection":{2:"每头查询与组 key 点积 → ReLU → 乘头权重 α_h，再沿 16 个头求和。sₜ,g 是组的检索分数。",4:"r 是组内偏移：历史组取 0…3；当前尾组只取已经出现的 token，即 r=0…(t mod 4)。"},
 "dsa/mla":{2:"Iₜ 来自 IndexPool，最多含 2048 个候选 token 位置；这里只对 j∈Iₜ 打分。"}
};
const qkvTerms=(heads:number):[string,string][]=>[["X / T","子块输入 [T,3072]；T 为本次 token 数。"],["q_a → q_c","查询中间量，RMSNorm 前 → 后；均为 1024 维。"],["c_a → c","共享 KV latent，RMSNorm 前 → 后；均为 512 维。c_a 是中间张量，不是权重。"],["k₀ᴿ → kᴿ","64 维位置 key，旋转前 → 后；各主头共享。"],["q_hᴺ / q_hᴿ",`第 h 头的 192 维内容段 / 64 维位置段；共 ${heads} 头。`],["W_a / W_q","可学习投影：3072→1600 / 1024→头数×256。"],["R_t / j","当前位置的旋转 / 缓存中的 token 逻辑位置。"]];
const concise:Record<string,[string,string][]>= {
 ...dflyTerms,
 "dsa/qkv":qkvTerms(32),"swa/swa-qkv":qkvTerms(64),
 "engram/update":[["Hᵢ / Kᵢ","第 i 条 hidden 流 / 记忆匹配 key；各 3072 维。"],["dᵢ / aᵢ","归一化匹配分数 / 每流动态 sigmoid 门。"],["V / v","共享记忆 value / RMS 归一化并乘 γᵖʳᵉ 后的更新信号。"],["sᵢ,d","可学习的逐流逐通道项，[4,3072]；aᵢ+sᵢ,d 不限于 0～1。"],["i / d","四条流的编号 / 特征通道编号；不同于分数 dᵢ。"]],
 "dsa/mla":[["I_t","IndexPool 给出的候选 token 位置集合，数量≤2048。"],["cⱼ / kⱼᴿ","主缓存：512 维内容 latent + 64 维位置 key。"],["W_K,h / W_V,h","从 latent 得到每头 K/V 的投影；可吸收进 Q 和输出计算。"],["S / M","候选位置分数 / 非法位置屏蔽（−∞）。"],["P / b_h","真实 token 概率 / 仅进分母的可学习 sink。"],["z_h / O_h","加权 latent（512维）/ 每头上下文（256维）。"],["W_g / W_o","由 X 生成 gate / 将拼接结果投回 3072 维。"]],
 "dsa/pool":[["g / r / d","4-token 组编号 / 组内 0…3 / 128 维索引通道。"],["u / v / a","token 索引特征 / 池化内容 / 门分数。"],["A / π","可学习组内位置偏置 / 沿 4 个成员归一化的权重。"],["p_g / k_gᴵ","组向量 / 处理并量化后的组 key；与主 MLA 缓存不同。"]],
 "dsa/selection":[["q_hᴵ / α_h","16 个索引查询头 / X 生成的带符号头权重。"],["s_t,g","当前 query 对历史组 g 的分数，不是主注意力概率。"],["G_t / I_t","选中的历史组 / 展开并加入当前尾组后的 token 位置。"],["511 / 2048","历史组选取上限 / 最终候选位置上限。"]]
};
function Formula({value}:{value:string}){return <div className="latex-render" dangerouslySetInnerHTML={{__html:katex.renderToString(value,{displayMode:true,throwOnError:false,strict:"ignore"})}}/>;}
export function FormulaView({id,node}:{id:string;node:FlashOp}){
 const notes=dflySteps[id]?.map(s=>s.label)??(id==="engram/update"?["先归一化 hidden 与记忆 key，计算匹配分数。","保留分数正负并压缩幅度，再生成 0～1 的动态门。","归一化共享 value，形成更新信号。","动态门加逐通道项后乘 value，再加回原 hidden；无有效 hash 时跳过。"]:stepNotes[id]);
 const lines=dflySteps[id]?.map(s=>s.formula)??(id==="engram/update"?[String.raw`d_i=\langle\operatorname{RMSNorm}(H_i),\operatorname{RMSNorm}(K_i)\rangle/\sqrt{3072}`,String.raw`a_i=\sigma(\operatorname{sign}(d_i)\sqrt{\max(|d_i|,10^{-6})})`,String.raw`v=\operatorname{RMSNorm}(V;\gamma^{pre})`,String.raw`H'_ {i,d}=H_{i,d}+(a_i+s_{i,d})v_d`]:notes?node.formula.replace(/^\\begin\{aligned\}/,"").replace(/\\end\{aligned\}$/,"").split(String.raw`\\`).map(x=>x.replaceAll("&","")):null);
 const terms=concise[id]??node.terms.map((t,i)=>{const p=t.indexOf("：");return p>=0?[t.slice(0,p),t.slice(p+1).split("；")[0]]:[`说明 ${i+1}`,t];});
 return <div className="formula-view flash-formula-view"><span>这一步在做什么</span><div className="formula-purpose">{summaries[id as keyof typeof summaries]}</div><span>{id==="dfly/ascend"?"部署设置":"计算过程"}</span>{lines?<div className="formula-steps">{lines.map((line,i)=><article className="formula-step" key={i}><header>{i+1}. {notes[i]}</header><Formula value={id==="dsa/mla"&&i===2?line+String.raw`,\quad j\in\mathcal I_t`:id==="dsa/selection"&&i===4?String.raw`\mathcal I_t=\{4g+r:g\in\mathcal G_t,0\le r<4\}\cup\{4\lfloor t/4\rfloor+r:0\le r\le t\bmod4\}`:line}/>{stepDetails[id]?.[i]&&<p>{stepDetails[id][i]}</p>}</article>)}</div>:<Formula value={node.formula}/>}
 {id==="engram/update"&&<div className="formula-implementation"><b>先判断匹配，再补充记忆</b><p>点积 → 带符号平方根 → sigmoid，得到动态门 aᵢ；把 (aᵢ+sᵢ,d)·v 加回原 H。所有 hash 无效时保持原值。</p></div>}
 <span>符号与参数</span><div className="formula-terms">{terms.map(([symbol,meaning])=><span key={symbol}><b>{symbol}</b>{meaning}</span>)}</div>
 </div>;
}
