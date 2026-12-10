import type { GraphEdge } from "../../graph/types";
import type { OpKind, OpNode } from "../types";
import content from "./content.json";
import config from "./checkpoint.json";

export type ModuleId = typeof content.modules[number]["id"];
export type FlashOp = typeof content.modules[number]["nodes"][number];
export type Card = {
  id: string; row: number; col: number; span?: number;
  type: "op" | "tensor" | "module"; title?: string; shape?: string;
  op?: string; target?: string; hint?: string; role?: "side" | "weight" | "output";
};
export type Scene = { cards: Card[]; edges: GraphEdge[]; note: string; upstream: [string,string][]; downstream: [string,string][]; bands?: {title:string;start:number;end:number}[] };
export const moduleById = (id:string) => content.modules.find(m=>m.id===id)!;
export const operatorByKey = (key:string|null) => {
  if (!key) return null;
  const [moduleId,id]=key.split("/");
  const module=moduleById(moduleId);
  const node=module?.nodes.find(n=>n.id===id);
  return node?{node,module,key}:null;
};
const kinds:Record<string,OpKind>={embedding:"linear",pre:"norm",attn:"matmul",post:"add","mlp-pre":"norm",mlp:"activation","mlp-post":"add",qkv:"linear",pool:"softmax",selection:"route",mla:"matmul",window:"mask","swa-attn":"matmul","swa-out":"linear",input:"split",router:"route",latent:"linear",expert:"activation",up:"linear",shared:"activation",combine:"norm",hash:"route",lookup:"linear",update:"add",patch:"linear",vit:"matmul",projector:"linear",fusion:"add",draft:"matmul",correction:"activation",verify:"mask",ascend:"io",head:"linear",stack:"io","vision-input":"io"};
kinds.dense="activation";
kinds["hc-head"]="norm";
kinds.logits="linear";
kinds["swa-qkv"]="linear";
export function asGraphOp(key:string):OpNode {
  const {node}=operatorByKey(key)!;
  return {id:key,kind:kinds[node.id]??"io",tone:"attention",kicker:"OP",title:node.title,summary:node.purpose,input:node.io,inputShape:"",output:"",outputShape:"",formula:node.formula,formulaNote:"",runtime:"",source:node.source.symbol,sourceUrl:node.source.url,code:node.source.code,weights:[]};
}
const op=(id:string,key:string,row:number,col=2):Card=>({id,type:"op",op:key,row,col});
const tensor=(id:string,title:string,shape:string,row:number,col=2,role?:Card["role"]):Card=>({id,type:"tensor",title,shape,row,col,role});
const jump=(id:string,title:string,target:string,shape:string,row:number,col=2,hint="点击展开模块"):Card=>({id,type:"module",title,target,shape,row,col,hint});
const edge=(from:string,to:string,options:Partial<GraphEdge>={}):GraphEdge=>({from,to,...options});
const horizontal=(from:string,to:string):GraphEdge=>edge(from,to,{fromPort:"right",toPort:"left"});
const chain=(ids:string[])=>ids.slice(1).map((id,i)=>edge(ids[i],id));

/** All links are model dependencies. DSA/SWA and Dense/MoE are conditional alternatives. */
export function sceneFor(id:string,layer:number):Scene {
 const attention=content.modules.find(m=>m.id==="swa")!;
 const swa=config.text_config.layer_types[layer]==="sliding_attention";
 const common={upstream:[] as [string,string][],downstream:[] as [string,string][]};
 if(id==="overview")return {...common,note:"框内按层重复42次。DSA / SWA 依 layer_types 二选一；Dense / MoE 依层号二选一，分支合流不表示两个结果相加。Engram仅在L1/11/21/31插入，其余层直接进入iHC。DFly是可选草稿支路。",cards:[
  tensor("ids","Token IDs","[T]",1),tensor("pixels","图像 / 视频","处理器输出的patch网格",1,1,"side"),
  op("embed","overview/embedding",2),jump("vision","视觉入口 · ViT ×27","vision","1152 → merger → 3072",2,1),
  tensor("merge","文本 / 视觉合流 → iHC入口","首次 X[T,3072] → H[T,4,3072]",3),
  jump("engram","Engram · 指定层插入","engram","L1 / 11 / 21 / 31 · 其余跳过",4,1,"条件更新 hidden → iHC"),op("pre","layer/pre",4),
  jump("dsa","DSA Sparse MLA · 12层","dsa","32头 · IndexPool · ≤2048候选",5,1,"按层二选一 · 展开 DSA"),jump("swa","SWA MLA · 30层","swa","64头 · 最近512位置",5,3,"按层二选一 · 展开 SWA"),
  jump("boundary","注意力 hc_post → MLP hc_pre","layer","所选注意力输出 → 四流 → 归约 / Norm",6),
  {...op("dense","layer/dense",7,1),title:"L0 · Dense FFN + output norm"},jump("moe","L1–41 · Latent MoE","moe","512选16 + shared · latent1536",7,3,"按层二选一 · 展开 MoE"),
  op("post","layer/mlp-post",8),op("head","overview/hc-head",9),tensor("hidden","Z_target · LM头之前的目标hidden","[T,3072] → 分别供LM head与DFly使用",10),tensor("kvreuse","目标 DSA KV / 索引","L25 / 29 / 33 / 37 / 41",10,3,"side"),
  op("logits","overview/logits",11),jump("dfly","可选 DFly · 5层草稿","dfly","目标hidden + 复用KV / 索引",11,3),
  tensor("outlogits","主模型 logits","[N_logits,120832]",12,2,"output"),tensor("candidates","草稿候选 → 目标模型验证","接受前缀 + bonus token",12,3,"output"),
 ],edges:[edge("ids","embed"),edge("pixels","vision"),edge("embed","merge"),edge("vision","merge",{fromPort:"right",toPort:"left"}),edge("merge","pre"),edge("merge","engram",{fromPort:"left",toPort:"left",route:"side-left"}),horizontal("engram","pre"),edge("pre","dsa"),edge("pre","swa"),edge("dsa","boundary"),edge("swa","boundary"),edge("boundary","dense"),edge("boundary","moe"),edge("dense","post"),edge("moe","post"),edge("post","head"),edge("head","hidden"),edge("hidden","logits"),edge("logits","outlogits"),edge("hidden","dfly",{fromPort:"right",toPort:"left"}),edge("kvreuse","dfly"),edge("dfly","candidates")],bands:[{title:"Decoder ×42 · iHC 四流",start:4,end:9}]};
 if(id==="layer"){
 const hasEngram=config.text_config.engram_layer_ids.some(i=>i-1===layer);
 const cards:Card[]=[
  tensor("h","Hₗ · 四流输入","[T,4,3072]",1),op("pre","layer/pre",2),jump("attention",swa?"SWA 滑窗 MLA":"DSA Sparse MLA",swa?"swa":"dsa",swa?"64头 · window512":"32头 · IndexPool → Sparse MLA",3),op("post","layer/post",4),op("mlppre","layer/mlp-pre",5),
  layer===0?{...op("ffn","layer/dense",6),title:"Dense FFN · 13824 → output norm"}:jump("ffn","Latent MoE + output norm","moe","routed + shared → RMSNorm",6),op("mlppost","layer/mlp-post",7),tensor("out","Hₗ₊₁ · 四流输出","[T,4,3072]",8,2,"output"),
 ];
 if(hasEngram){cards.forEach(c=>{if(c.row>1)c.row++;});cards.splice(1,0,jump("engram","本层 Engram 条件记忆","engram","先更新四流hidden，再进入hc_pre",2));}
 return {...common,upstream:[["overview","文本 / 视觉 embedding → 四流入口"]],downstream:[[swa?"swa":"dsa",swa?attention.title:"DSA / IndexPool"],...(layer===0?[]:[["moe","Latent MoE（L1–41）"]] as [string,string][])],note:`当前 L${layer}：${swa?"SWA · 64头 · 窗口512":"DSA · 32头 · IndexPool"}；${layer===0?"Dense FFN，中间宽13824":"Latent MoE，512选16"}。${hasEngram?"本层先执行Engram，更新后的四流也用于attention残差旁路。":"本层不插入Engram。"}iHC旁路保留四流；attention和MLP各自output norm之后，才执行对应hc_post。`,cards,edges:[...chain(["h",...(hasEngram?["engram"]:[]),"pre","attention","post","mlppre","ffn","mlppost","out"]),edge(hasEngram?"engram":"h","post",{fromPort:"left",toPort:"left",route:"side-left"}),edge("post","mlppost",{fromPort:"right",toPort:"right",route:"side-right"})]};
 }
 if(id==="dsa")return {...common,upstream:[["layer","attention hc_pre + RMSNorm → X̂"]],downstream:[["layer","输出norm → attention hc_post"]],note:"主 Q / KV 路径与 IndexPool 选择路径在稀疏 MLA 汇合。3处侧边X̂与顶部X̂是同一子块输入的重复标注，不增加拷贝算子。组key/tail缓存不同于主MLA latent缓存；I_t只控制分页寻址，未物化全历史K/V。",cards:[
  tensor("x","X̂ · attention子块输入","[T,3072]",1),op("qkv","dsa/qkv",2),tensor("runtime","positions / 分页元数据","RoPE位置 · 写槽slot_mapping · 读页block_table",2,3,"side"),tensor("q","Q · 已旋转位置段","[T,32,192+64]",3,1),tensor("qc","q_c · Index query输入","[T,1024]",3),tensor("cache","主MLA分页缓存","c512 + kᴿ64 / token",3,3,"side"),
  tensor("xpool","同一 X̂ · Index key输入","[T,3072] · 来自子块输入",4,1,"side"),op("pool","dsa/pool",5,1),tensor("poolcache","组key / tail缓存","Index key128 + scale；4-token组",6,1,"side"),tensor("xhead","同一 X̂ · Index头权重输入","[T,3072] · head_weight_projection",5,3,"side"),op("selection","dsa/selection",6),tensor("indices","I_t · 候选索引buffer","[T,2048] int32 · 无效−1",7),tensor("xgate","同一 X̂ · gate输入","[T,3072] · linear_gate",7,3,"side"),op("mla","dsa/mla",8),tensor("y","Y_attn · 已含gate / o_proj / norm","[T,3072] → hc_post",9,2,"output"),
 ],edges:[edge("x","qkv"),edge("runtime","qkv",{fromPort:"left",toPort:"right"}),edge("qkv","q"),edge("qkv","qc"),edge("qkv","cache"),edge("xpool","pool"),edge("pool","poolcache"),horizontal("poolcache","selection"),edge("qc","selection"),edge("xhead","selection"),edge("selection","indices"),edge("indices","mla"),edge("q","mla",{fromPort:"left",toPort:"left",route:"side-left"}),edge("cache","mla",{fromPort:"right",toPort:"right",route:"side-right"}),edge("xgate","mla",{toPort:"top-right"}),edge("mla","y")]};
 if(id==="swa")return {...common,upstream:[["layer","attention归约输入X̂；positions / 分页元数据来自runtime"]],downstream:[["layer","output norm之后 → attention hc_post"]],note:"SWA不执行IndexPool。QKV路径准备Q与供写缓存的latent/位置段；实际KV写入和读取由融合MLA调用管理，图为数学依赖，不增加独立cache写入kernel。输出gate另读同一X̂，不增加hidden拷贝。",cards:[
  tensor("x","X̂","[T,3072]",1),tensor("pos","positions / slot_mapping / block_table","RoPE位置 · 写槽 / 读页 · seq_lens",1,1,"side"),op("qkv","swa/swa-qkv",2),op("window","swa/window",2,1),tensor("q","Q · 64个主query头","[T,64,192+64]",3),tensor("cache","滑窗MLA缓存 · 本步写入 / 历史读取","latent512 + RoPE64",3,3,"side"),op("attn","swa/swa-attn",4),tensor("o","O · 64头拼接","[T,16384]",5),tensor("xgate","同一 X̂ · gate输入","[T,3072] · linear_gate",5,3,"side"),op("out","swa/swa-out",6),tensor("y","Y_attn","[T,3072] → hc_post",7,2,"output"),
 ],edges:[edge("pos","window"),edge("pos","qkv"),edge("x","qkv"),edge("qkv","q"),edge("qkv","cache"),edge("q","attn"),edge("window","attn",{fromPort:"left",toPort:"left",route:"side-left"}),edge("cache","attn",{fromPort:"left",toPort:"right"}),...chain(["attn","o","out","y"]),edge("xgate","out",{toPort:"top-right"})]};
 if(id==="moe")return {...common,upstream:[["layer","MLP hc_pre + RMSNorm → X̂"]],downstream:[["layer","sum / sandwich norm → MLP hc_post"]],note:"同一个X分给router、routed down和shared。router只输出专家ids/weights；shared不经过latent down。两支在3072维合并后，仅做一次output norm。",cards:[
  op("x","moe/input",1),op("router","moe/router",2,1),op("down","moe/latent",2),op("shared","moe/shared",2,3),tensor("weights","Top-16 ids / weights","Σw=3.998；bias只影响选择",3,1),tensor("z","z · routed latent","[T,1536]",3),op("expert","moe/expert",4),op("up","moe/up",5),op("combine","moe/combine",6),tensor("y","Y_moe","[T,3072] → MLP hc_post",7,2,"output"),
 ],edges:[edge("x","router"),edge("x","down"),edge("x","shared"),edge("router","weights"),edge("down","z"),edge("z","expert"),edge("weights","expert"),edge("expert","up"),edge("up","combine"),edge("shared","combine",{fromPort:"right",toPort:"right",route:"side-right"}),edge("combine","y")]};
 if(id==="engram")return {...common,upstream:[["overview","raw token IDs + lookback2"],["layer","指定decoder的四流hidden"]],downstream:[["layer","更新四流hidden → 当前层attention hc_pre"]],note:"这是一条插入主干内部的条件记忆支路，只在0-based L1/11/21/31运行。hash无效时原样返回hidden；不是在42层之前统一运行一次。",cards:[
  tensor("ids","raw IDs + lookback","2/3-gram；跨chunk前2个token",1),op("hash","engram/hash",2),tensor("table","多头记忆表 / norm / projection","16头 ×768；独立于主词表embedding",2,3,"weight"),op("lookup","engram/lookup",3),tensor("hidden","Hₗ · 四流hidden","[T,4,3072]",3,3,"side"),tensor("kv","K₁…K₄ / V","各[T,3072]；线性投影含bias",4),op("update","engram/update",5),tensor("out","H′ · 更新后四流","[T,4,3072] → 当前层hc_pre",6,2,"output"),
 ],edges:[edge("ids","hash"),edge("hash","lookup"),edge("table","lookup"),edge("lookup","kv"),edge("kv","update"),edge("hash","update",{fromPort:"left",toPort:"left",route:"side-left"}),edge("hidden","update",{fromPort:"right",toPort:"right",route:"side-right"}),edge("update","out")]};
 if(id==="vision")return {...common,upstream:[["overview","图像 / 视频处理器 → patch网格"]],downstream:[["overview","视觉3072维embedding替换占位符 → 语言主干"]],note:"视觉tower与文本的42层主干分开。处理后的视觉token数由网格、2×2 merger及格式化决定；视觉路径不使用文本的IndexPool或MoE。",cards:[
  tensor("pixels","RGB 图像 / 视频patch","grid_thw；patch16×16",1),op("patch","vision/patch",2),tensor("patches","Patch特征 + 插值位置嵌入","[N_patch,1152]",3),op("vit","vision/vit",4),op("adapter","vision/projector",5),tensor("out","视觉embedding → 文本占位符合流","[N_visual,3072]",6,2,"output"),
 ],edges:chain(["pixels","patch","patches","vit","adapter","out"])};
 return {...common,upstream:[["overview","目标模型hidden、embedding / LM头"],["dsa","指定目标DSA层KV / 索引"]],downstream:[["overview","目标模型验证候选后，输出接受前缀"]],note:"DFly为可选推测解码，不是主干42层之后的必经步骤。5层draft复用目标KV / 索引；逐槽候选仍需target验证。Ascend部署策略在右侧独立说明，不是CUDA数据流算子。",cards:[
  tensor("state","Anchor embedding / 目标hidden","[B,3072] + [B,3072]",1),op("fusion","dfly/fusion",2),tensor("reuse","目标KV / 索引 · 复用","L25 / 29 / 33 / 37 / 41",2,3,"side"),op("draft","dfly/draft",3),op("correction","dfly/correction",4),op("verify","dfly/verify",5),tensor("out","接受前缀 / bonus token","候选不等于已接受token",6,2,"output"),op("policy","dfly/ascend",6,1),
 ],edges:[...chain(["state","fusion","draft","correction","verify","out"]),edge("reuse","draft")]};
}
