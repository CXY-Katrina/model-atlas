import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import katex from 'katex';
const config=JSON.parse(fs.readFileSync('app/models/hy4-flash/checkpoint.json','utf8'));
const content=JSON.parse(fs.readFileSync('app/models/hy4-flash/content.json','utf8'));
test('HY4 Flash layer families and Engram indexing match selected checkpoint',()=>{
 const c=config.text_config;
 assert.equal(c.num_hidden_layers,42);
 assert.equal(c.layer_types.filter(x=>x==='sliding_attention').length,30);
 assert.equal(c.layer_types.filter(x=>x==='deepseek_sparse_attention').length,12);
 assert.deepEqual(c.engram_layer_ids.map(x=>x-1),content.configSummary.engramZeroBased);
 assert.equal(c.n_routed_experts,512);assert.equal(c.num_experts_per_tok,16);
 assert.equal(c.routed_expert_hidden_size,1536);assert.equal(config.dfly_num_hidden_layers,5);
});
test('Flash module links and mathematical explanations have fixed evidence',()=>{
 for(const m of content.modules){
  const spec=JSON.parse(fs.readFileSync(`docs/models/hy4-flash/diagrams/${m.id}.json`,'utf8'));
  assert.equal(spec.meta.repository.revision,content.configSummary.sha);
  assert.ok(fs.existsSync(`public/models/hy4-flash/diagrams/${m.id}.html`));
  for(const n of m.nodes){assert.ok(n.source.line>0);assert.ok([content.configSummary.sha,content.configSummary.ascend].some(sha=>n.source.url.includes(sha)));assert.ok(n.terms.length);katex.renderToString(n.formula,{throwOnError:true,strict:false});}
 }
});

test('Flash topology preserves conditional Engram and independent MoE branches',()=>{
 const overview=JSON.parse(fs.readFileSync('docs/models/hy4-flash/diagrams/overview.json'));
 assert.ok(!overview.nodes.some(n=>n.id==='engram-in'));
 assert.ok(overview.nodes.find(n=>n.id==='stack').explanation.includes('L1/11/21/31'));
 const moe=JSON.parse(fs.readFileSync('docs/models/hy4-flash/diagrams/moe.json'));
 for(const [from,to] of [['input','router'],['input','latent'],['input','shared'],['latent','expert'],['router','expert'],['expert','up'],['up','combine'],['shared','combine']])assert.ok(moe.flows.some(f=>f.from===from&&f.to===to),`${from}→${to}`);
 for(const m of content.modules.filter(m=>m.id!=='dfly'))for(const n of m.nodes)for(const [key] of n.weight)assert.ok(!key.includes('dfly_layers'),`${m.id}/${n.id}: ${key}`);
 const dsa=content.modules.find(m=>m.id==='dsa');
 assert.ok(dsa.nodes.find(n=>n.id==='selection').formula.includes('ReLU'));
 assert.ok(dsa.nodes.find(n=>n.id==='mla').formula.includes('W_{V,h}'));
 assert.ok(dsa.nodes.find(n=>n.id==='mla').terms.some(t=>t.includes('概率和通常<1')));
});
