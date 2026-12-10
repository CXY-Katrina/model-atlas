import { FormulaView } from "./formula-view";
import content from "./content.json";
import { moduleById, operatorByKey, sceneFor } from "./canvas";
import { adjacentLabels } from "./diagrams";
import { EngramGuide } from "./engram-guide";

export function FlashDetails({active,moduleId,layer,tab,setTab,pinned,onClear,onOpen}:{
 active:string|null;moduleId:string;layer:number;tab:string;setTab:(tab:string)=>void;pinned:boolean;onClear:()=>void;onOpen:(id:string)=>void;
}){
 const selected=operatorByKey(active),node=selected?.node;
 const module=moduleById(moduleId),scene=sceneFor(moduleId,layer);
 const adjacent=active?adjacentLabels(scene,active):{before:[],after:[]};
 return <aside className="detail-panel flash-details" aria-label="算子说明">
  <header className="detail-header"><div><span>{selected?selected.module.title:"HY4-FLASH · 模块关系"}</span><h2>{node?.title??module.title}</h2></div>{node&&<button onClick={onClear} aria-label="取消固定算子">×</button>}<p>{node?.io??module.description}</p><small>{node?(pinned?"已固定 · 点 × 取消":"悬停预览 · 点击算子固定"):"点击图中带 ↗ 的模块进入子图；点击 OP 查看公式与源码。"}</small></header>
  <nav className="detail-tabs" aria-label="OP详情页签">{[["io","I/O + 权重"],["formula","公式"],["code","代码"]].map(([id,label])=><button disabled={!node} key={id} className={tab===id?"active":""} aria-pressed={tab===id} onClick={()=>setTab(id)}>{label}</button>)}</nav>
  <div className="flash-detail-body" key={`${active??moduleId}-${tab}`}>
   {!node?<>
     {moduleId==="engram"&&<EngramGuide active="engram/overview" section="io"/>}<h3>它在模型中的位置</h3><p>{scene.note}</p>
     <h3>输入从哪里来</h3>{scene.upstream.length?scene.upstream.map(([id,label])=><button className="flash-related" key={label} onClick={()=>onOpen(id)}>← {label}</button>):<p>文本token和可选图像／视频输入，经embedding合流进入主干。</p>}
     <h3>输出到哪里去</h3>{scene.downstream.length?scene.downstream.map(([id,label])=><button className="flash-related" key={label} onClick={()=>onOpen(id)}>{label} →</button>):<p>主模型输出logits；可选DFly利用目标hidden、KV和索引产生草稿，再交目标模型验证。</p>}
     <h3>继续探索</h3>{content.modules.filter(m=>m.id!==moduleId).map(m=><button className="flash-related" key={m.id} onClick={()=>onOpen(m.id)}>{m.title} ↗</button>)}
   </>:tab==="io"?<>
     {active?.startsWith("engram/")&&<details><summary>原理补充</summary><EngramGuide active={active} section="io"/></details>}
     <div className="io-binding-view"><section className="binding-list"><header><span>INPUT BINDINGS</span><b>数据与权重输入</b></header><article className="binding binding-upstream"><div><span>上游张量 / 运行时输入</span></div><b>{node.io.split("→")[0]}</b><p><i>来自</i>{adjacent.before.join(" / ")||"模型调用方 / runtime；见固定源码"}</p></article>{node.weight.map(([key,shard])=><article className="binding binding-weight" key={key}><div><span>权重输入</span></div><b>{key}</b><p><i>来自</i>checkpoint · {shard}</p><small>代表层真实 key；不随导航层号改写。逻辑维度与作用见公式参数。</small></article>)}</section><section className="output-binding"><header><span>OUTPUT BINDING</span><b>计算产物</b></header><article><div><span>输出张量</span></div><b>{node.io.split("→").slice(1).join("→")||node.io}</b><p><i>送往</i>{adjacent.after.join(" / ")||"运行时 / 图中下游；见固定源码"}</p></article></section></div><h3>数据与设计目的</h3><p>{node.purpose}</p>
   </>:tab==="formula"?<>
     <FormulaView id={active!} node={node}/>
   </>:<>
     <a href={node.source.url} target="_blank" rel="noreferrer">{node.source.symbol} · 固定源码 ↗</a><p>原始符号附近的源码摘录；下列链接补充依赖。NVIDIA实现与Ascend教程分别标注。</p>{node.references.map(r=><p key={r.url}><a href={r.url} target="_blank" rel="noreferrer">{r.symbol} ↗</a></p>)}<pre><code>{node.source.code}</code></pre>
   </>}
  </div><footer>{node?"公式、权重和固定源码共同解释当前 OP":"42层 · 12 DSA / 30 SWA · L0 Dense / 其余Latent MoE"}</footer>
 </aside>;
}
