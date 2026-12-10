import { GraphSurface } from "../../graph/surface";
import { Op, Tensor } from "../../graph/nodes";
import { asGraphOp, sceneFor, type Scene } from "./canvas";

export function NativeDiagram({moduleId,layer,active,onHover,onLeave,onSelect,onOpen}:{
  moduleId:string;layer:number;active:string|null;onHover:(key:string)=>void;
  onLeave:()=>void;onSelect:(key:string)=>void;onOpen:(id:string)=>void;
}) {
 const scene=sceneFor(moduleId,layer);
 return <GraphSurface edges={scene.edges} className={`flash-native-graph flash-scene-${moduleId}`}>
   {scene.bands?.map(b=><div key={b.title} className="flash-graph-band" style={{gridColumn:"1 / 4",gridRow:`${b.start} / ${b.end}`}}><button onClick={()=>onOpen("layer")}>{b.title} <span>展开 Decoder ↗</span></button></div>)}
   {scene.cards.map(c=><div key={c.id} className="flash-graph-cell" style={{gridColumn:`${c.col} / span ${c.span??1}`,gridRow:c.row}}>
     {c.type==="op"? <Op node={{...asGraphOp(c.op!),...(c.title?{title:c.title}:{})}} graphId={c.id} active={active===c.op}
       onHover={()=>onHover(c.op!)} onLeave={onLeave} onSelect={()=>onSelect(c.op!)} />:
      c.type==="tensor"?<Tensor name={c.title!} shape={c.shape!} role={c.role??"tensor"} graphId={c.id}/>:
      <button data-graph-id={c.id} className={`stage-summary flash-module-card flash-module-${c.target}`} onClick={()=>onOpen(c.target!)} aria-label={`展开 ${c.title}`}>
        <small>{c.hint}</small><b>{c.title}</b><code>{c.shape}</code><span aria-hidden="true">↗</span>
      </button>}
   </div>)}
 </GraphSurface>;
}

export function adjacentLabels(scene:Scene,key:string){
 const card=scene.cards.find(c=>c.op===key);
 if(!card)return {before:[],after:[]} as {before:string[];after:string[]};
 const label=(id:string)=>{const c=scene.cards.find(c=>c.id===id)!;return c.title??(c.op?asGraphOp(c.op).title:id);};
 return {before:scene.edges.filter(e=>e.to===card.id).map(e=>label(e.from)),after:scene.edges.filter(e=>e.from===card.id).map(e=>label(e.to))};
}
