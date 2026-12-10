import test from 'node:test';
import assert from 'node:assert/strict';
import {createServer} from 'vite';
import {createElement} from 'react';
import {renderToStaticMarkup} from 'react-dom/server';

test('Flash overview reaches all submodules through native graph cards',async()=>{
 const server=await createServer({server:{middlewareMode:true,hmr:false},appType:'custom'});
 try{
  const {sceneFor,operatorByKey}=await server.ssrLoadModule('/app/models/hy4-flash/canvas.ts');
  const {FlashView}=await server.ssrLoadModule('/app/models/hy4-flash/view.tsx');
  const overview=sceneFor('overview',1);
  const destinations=new Set(overview.cards.map(c=>c.target).filter(Boolean));
  for(const id of ['layer','dsa','swa','moe','engram','vision','dfly'])assert.ok(destinations.has(id),`${id} must be reachable from overview`);
  assert.ok(overview.cards.length>=16,'overview must show the connected model rather than four isolated summaries');
  assert.equal(overview.cards.find(c=>c.id==='hidden').type,'tensor');
  assert.ok(overview.edges.some(e=>e.from==='hidden'&&e.to==='dfly'));
  assert.ok(!overview.edges.some(e=>e.from==='logits'&&e.to==='dfly'));
  const swa=sceneFor('swa',2);
  assert.ok(swa.edges.some(e=>e.from==='xgate'&&e.to==='out'),'SWA output gate must receive original X');
  assert.equal(swa.cards.find(c=>c.id==='qkv').op,'swa/swa-qkv');
  for(const id of ['overview','layer','dsa','swa','moe','engram','vision','dfly']){
   const s=sceneFor(id,1),ids=new Set(s.cards.map(c=>c.id));
   for(const e of s.edges)assert.ok(ids.has(e.from)&&ids.has(e.to),`${id}: ${e.from}→${e.to}`);
   for(const c of s.cards)if(c.op)assert.ok(operatorByKey(c.op),`${id}: unresolved operator ${c.op}`);
  }
  const html=renderToStaticMarkup(createElement(FlashView,{onExpandedChange:()=>{}}));
  assert.ok(html.includes('graph-surface'));
  assert.ok(html.includes("按结构类型导航"));
  assert.ok(!html.includes("42层结构导航"));
  assert.ok(!html.includes('<iframe'),'default architecture must be the interactive HY4 native graph');
  assert.ok(html.includes('展开 DSA Sparse MLA'));
 } finally{await server.close();}
});

test('Flash selected layer changes attention and FFN families',async()=>{
 const server=await createServer({server:{middlewareMode:true,hmr:false},appType:'custom'});
 try{
  const {sceneFor}=await server.ssrLoadModule('/app/models/hy4-flash/canvas.ts');
  assert.equal(sceneFor('layer',0).cards.find(c=>c.id==='attention').target,'dsa');
  assert.equal(sceneFor('layer',0).cards.find(c=>c.id==='ffn').op,'layer/dense');
  assert.equal(sceneFor('layer',2).cards.find(c=>c.id==='attention').target,'swa');
  assert.equal(sceneFor('layer',2).cards.find(c=>c.id==='ffn').target,'moe');
  assert.equal(sceneFor('layer',41).cards.find(c=>c.id==='attention').target,'dsa');
  assert.ok(sceneFor('layer',1).cards.some(c=>c.target==='engram'));
  assert.ok(!sceneFor('layer',2).cards.some(c=>c.target==='engram'));
  assert.ok(sceneFor('layer',1).edges.some(e=>e.from==='engram'&&e.to==='post'));
 } finally{await server.close();}
});
