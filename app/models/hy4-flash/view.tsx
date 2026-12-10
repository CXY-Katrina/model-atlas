import { useEffect, useRef, useState } from "react";
import { nextDetailState, type DetailState } from "../../detail-selection";
import { Arrow } from "../../graph/nodes";
import content from "./content.json";
import config from "./checkpoint.json";
import { moduleById } from "./canvas";
import { NativeDiagram } from "./diagrams";
import { FlashDetails } from "./details";

export function FlashView({onExpandedChange}:{onExpandedChange:(expanded:boolean)=>void}){
 const [moduleId,setModule]=useState("overview"),[layer,setLayer]=useState(1),[tab,setTab]=useState("io");
 const [detail,setDetail]=useState<DetailState<string>>({hovered:null,pinned:null});
 const [expanded,setExpanded]=useState(false),[archify,setArchify]=useState(false);
 const [history,setHistory]=useState<{moduleId:string;layer:number}[]>([]),[future,setFuture]=useState<{moduleId:string;layer:number}[]>([]);
 const scroll=useRef<HTMLDivElement>(null);
 const active=detail.pinned??detail.hovered,module=moduleById(moduleId);
 const clear=()=>setDetail({hovered:null,pinned:null});
 const go=(id:string)=>{
  if(id==="swa"&&config.text_config.layer_types[layer]!=="sliding_attention")setLayer(2);
  if(id==="dsa"&&config.text_config.layer_types[layer]==="sliding_attention")setLayer(1);
  if(moduleId==="dfly"&&id==="dsa")setLayer(config.dfly_target_index_layer[0]);
  if(id==="moe"&&layer===0)setLayer(1);
  if(id==="engram"&&!config.text_config.engram_layer_ids.some(i=>i-1===layer))setLayer(1);
  if(id===moduleId){scroll.current?.scrollTo(0,0);clear();return;}
  setHistory(h=>[...h,{moduleId,layer}]);setFuture([]);setModule(id);clear();setTab("io");
 };
 const back=()=>{const next=history.at(-1);if(next){setHistory(h=>h.slice(0,-1));setFuture(f=>[{moduleId,layer},...f]);setModule(next.moduleId);setLayer(next.layer);clear();}};
 const forward=()=>{const next=future[0];if(next){setFuture(f=>f.slice(1));setHistory(h=>[...h,{moduleId,layer}]);setModule(next.moduleId);setLayer(next.layer);clear();}};
 useEffect(()=>{scroll.current?.scrollTo(0,0);},[moduleId,layer]);
 const attention=config.text_config.layer_types[layer]==="sliding_attention"?"SWA":"DSA";
 const diagramUrl=archify?new URL(`models/hy4-flash/diagrams/${moduleId}.html`,document.baseURI).href:"";
 return <div className="screen-grid flash-workbench">
  <section className="map-panel">
   <div className="model-overview flash-overview-strip">
    <button onClick={()=>go("overview")}>输入 / Embedding<code>文本 + 可选视觉</code></button><Arrow/>
    <button className="overview-stack" onClick={()=>go("layer")}><b>Decoder ×42 · iHC 4流</b><span>12 DSA / 30 SWA</span><span>L0 Dense / 41 MoE</span></button><Arrow/>
    <button onClick={()=>go("overview")}>hc_head → norm → logits<code>3072 → vocab120832</code></button>
   </div>
   <div className="layer-nav layer-type-nav flash-family-nav" aria-label="按结构类型导航"><div className="layer-type-options">{[{value:0,label:"L0 · 1 层",title:"Dense FFN + DSA",note:"唯一 Dense 层"},{value:1,label:"L1, 5, 9, …, 41 · 11 层",title:"Latent MoE + DSA",note:"L1 / 21 另有 Engram"},{value:2,label:"其余层 · 30 层",title:"Latent MoE + SWA",note:"L11 / 31 另有 Engram"}].map(f=><button key={f.value} className={((layer===0?0:attention==="DSA"?1:2)===f.value?"active ":"")+(f.value===0?"dense":"sparse")} onClick={()=>{setLayer(f.value);go("layer");clear();}}><span>{f.label}</span><b>{f.title}</b><small>{f.note}</small></button>)}</div></div>
   <nav className="flash-module-nav" aria-label="HY4-Flash 模块">{content.modules.map(m=><button key={m.id} aria-pressed={m.id===moduleId} onClick={()=>go(m.id)}>{m.title}</button>)}</nav>
   <section className="layer-canvas">
    <header><div><span>{moduleId==="overview"?"MODEL OVERVIEW · 模型与模块关系":`HY4-FLASH · ${moduleId.toUpperCase()}`}</span>{moduleId==="layer"&&<label className="flash-layer-select">具体层 <select aria-label="选择 Decoder 层" value={layer} onChange={e=>{setLayer(Number(e.target.value));clear();}}>{config.text_config.layer_types.map((type,i)=><option key={i} value={i}>L{i} · {type==="sliding_attention"?"SWA":"DSA"} · {i===0?"Dense":"MoE"}{config.text_config.engram_layer_ids.includes(i+1)?" · Engram":""}</option>)}</select></label>}<h1>{module.title}{moduleId==="layer"&&` · L${layer} / ${attention} / ${layer===0?"Dense":"Latent MoE"}`}</h1></div><div className="flash-canvas-actions"><button disabled={!history.length} onClick={back} aria-label="返回上一个模块">←</button><button disabled={!future.length} onClick={forward} aria-label="前进到下一个模块">→</button>{moduleId!=="overview"&&<button onClick={()=>go("overview")}>返回总览</button>}<button onClick={()=>{setExpanded(v=>!v);onExpandedChange(!expanded);}}>{expanded?"收起画布":"展开画布"}</button><button onClick={()=>setArchify(true)}>独立图示 ↗</button></div></header>
    <div className="flash-canvas-legend"><span><i className="tensor-swatch"/> TENSOR</span><span><i className="external-swatch"/> EXTERNAL</span><span><i className="weight-swatch"/> WEIGHT</span><span>OPERATOR · 悬停预览 / 点击固定</span><span>模块 ↗ 点击展开 · 滚动查看</span></div>
    <div className="flash-canvas-scroll" ref={scroll}><NativeDiagram key={`${moduleId}-${layer}`} moduleId={moduleId} layer={layer} active={active} onOpen={go} onHover={key=>setDetail(s=>nextDetailState(s,{type:"hover",node:key}))} onLeave={()=>setDetail(s=>nextDetailState(s,{type:"leave"}))} onSelect={key=>{setDetail(s=>nextDetailState(s,{type:"pin",node:key}));setTab("io");}}/></div>
   </section>
  </section>
  <FlashDetails active={active} moduleId={moduleId} layer={layer} tab={tab} setTab={setTab} pinned={detail.pinned!==null} onClear={clear} onOpen={go}/>
  {archify&&<div className="modal-backdrop" onMouseDown={()=>setArchify(false)}><section className="flash-archify-modal" role="dialog" aria-modal="true" aria-label={`${module.title} 独立图示`} onMouseDown={e=>e.stopPropagation()}><header><b>{module.title} · 独立交付图示</b><a href={diagramUrl} target="_blank" rel="noreferrer">新窗口打开 ↗</a><button onClick={()=>setArchify(false)} aria-label="关闭独立图示">×</button></header><iframe title={`${module.title} 独立图示`} src={diagramUrl}/></section></div>}
 </div>;
}
