import assert from 'node:assert/strict';
import fs from 'node:fs';
import vm from 'node:vm';
import {ModelConsole} from '../src/ui/assets/model-settings.js';
// Exercise the actual plan loader and event callback, without a browser or network.
const html=fs.readFileSync(new URL('../src/ui/dashboard.html',import.meta.url),'utf8');
const elements={'brain-ticker':{dataset:{decision:'old'},textContent:'summary'},'brain-live':{textContent:''},'event-cursor-label':{textContent:''}};
let finish;
const context=vm.createContext({brain:{current_decision_id:'old'},SNAPSHOT:null,state:{},$:(id)=>elements[id],
 api:()=>new Promise(resolve=>{finish=resolve}),toast:()=>{},encodeURIComponent,EventSource:class{},eventStream:null,scheduleEventSync:()=>{}});
vm.runInContext(html.slice(html.indexOf('async function loadFullPlan(){'),html.indexOf("$('plan-toggle').onclick")),context);
const pending=context.loadFullPlan();
context.brain.current_decision_id='new';elements['brain-ticker'].dataset={decision:'new'};
finish({summary:'stale result'});await pending;assert.equal(elements['brain-ticker'].textContent,'summary');
const next=context.loadFullPlan();finish({summary:'Complete committed plan'});await next;
assert.equal(elements['brain-ticker'].textContent,'Complete committed plan');
vm.runInContext(html.slice(html.indexOf('function connectEventStream(cursor)'),html.indexOf('async function refresh(force')),context);
context.connectEventStream(0);
for(const item of [{kind:'PI_MESSAGE_UPDATE',actor:'brain',text:'transient text'},{kind:'COORDINATOR_DECISION',turn:{decision:{summary:'Other plan'}}},{kind:'BRAIN_DECISION',turn:{decision:{summary:'new event'}}}])context.eventStream.onmessage({data:JSON.stringify(item)});
assert.equal(elements['brain-ticker'].textContent,'Complete committed plan');
// A model list reorder must rebuild identity-bound rows, not relabel old indices.
const c=Object.create(ModelConsole.prototype);
let earlyRender=0;c.render=()=>earlyRender++;
await c.click({target:{closest:()=>({dataset:{tab:'tiers'}})}});
assert.equal(c.tab,'tiers');assert.equal(earlyRender,0); // first configuration fetch is still in flight
c.latest={document:{models:{providers:{p:{models:[{id:'a'},{id:'b'}]}}}}};
c.statusIdentities=JSON.stringify(c.models(true).map(m=>JSON.stringify([m.provider,m.id])));
c.tab='status';c.meta=()=>{};let rendered=0;c.render=()=>rendered++;
c.api=async()=>({document:{models:{providers:{p:{models:[{id:'b'}]}}}}});
await c.poll();assert.equal(rendered,1);
let requested=0;c.busy=true;c.api=async()=>requested++;await c.poll();assert.equal(requested,0);
c.edit({target:{dataset:{},id:'mc-total',value:'999'}}); // no mutation while saving
// Busy state freezes inputs for the lifetime of save/apply; telemetry polling does not.
const fields=[{},{}],meta={classList:{toggle(){}}},buttons=[{dataset:{mc:'apply'}},{dataset:{mc:'close'}}];
c.latest={receipts:[],active_revision:'x'};c.base='x';c.dialog={querySelector:()=>meta,querySelectorAll:s=>s==='input,select,textarea'?fields:buttons};
ModelConsole.prototype.meta.call(c);assert(fields.every(f=>f.disabled));assert(buttons[0].disabled);assert(!buttons[1].disabled);
c.busy=false;ModelConsole.prototype.meta.call(c);assert(fields.every(f=>!f.disabled));
// Reordering a shared model changes only the selected tier, never its identity.
c.doc={models:{providers:{p:{models:[{id:'a'},{id:'b'}]}}},runtime:{model_routing:{tiers:{standard:[{provider:'p',id:'a'}],strong:[{provider:'p',id:'a'},{provider:'p',id:'b'}]}}}};
c.mark=()=>{};c.toast=()=>{};
await c.click({target:{closest:()=>({dataset:{priorityTier:'strong',index:'1',direction:'-1'}})}});
assert.deepEqual(c.routing().tiers.strong.map(m=>m.id),['b','a']);
assert.deepEqual(c.routing().tiers.standard.map(m=>m.id),['a']);
// Typing a key updates the visible credential action, without discarding the key.
const secretSelect={value:'keep'};let synced;
globalThis.Workbench={enhance:select=>{synced=select.value}};
c.edit({target:{dataset:{p:'p'},value:'test-only',hasAttribute:name=>name==='data-secret',parentElement:{querySelector:()=>secretSelect}}});
assert.equal(synced,'replace');assert.equal(c.providers().p.apiKey.value,'test-only');
delete globalThis.Workbench;
// Probing an unchanged active configuration never creates a draft.
const requests=[];c.dirty=false;c.saved=null;c.base='active';c.meta=()=>{};c.render=()=>{};
c.save=()=>{throw Error('unchanged probe must not save')};
c.api=async(path,body)=>{requests.push([path,body]);return path==='pi_check'?{status:'passed',duration_sec:1}:{};};
await c.probe('p','a');assert.deepEqual(requests[0],['pi_check',{provider:'p',model:'a',revision:'active'}]);
console.log('plan and settings interaction checks passed');
