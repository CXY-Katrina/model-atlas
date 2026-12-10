import test from 'node:test';
import assert from 'node:assert/strict';
import {createServer} from 'vite';
import {createElement} from 'react';
import {renderToStaticMarkup} from 'react-dom/server';
import fs from 'node:fs';
test('every Flash operator has a readable purpose, parameter box and valid formula steps',async()=>{
 const server=await createServer({server:{middlewareMode:true,hmr:false},appType:'custom'});
 try{
 const {FormulaView}=await server.ssrLoadModule('/app/models/hy4-flash/formula-view.tsx');
 const content=JSON.parse(fs.readFileSync('app/models/hy4-flash/content.json','utf8'));
 for(const module of content.modules)for(const node of module.nodes){
 const id=module.id+'/'+node.id,html=renderToStaticMarkup(createElement(FormulaView,{id,node}));
 assert.ok(!html.includes('katex-error'),id+' formula error');
 assert.ok(html.includes('formula-purpose')&&html.includes('formula-terms'),id+' missing reading guide');
 assert.ok(!html.includes('undefined'),id+' missing step caption');

 }
 }finally{await server.close();}
});
