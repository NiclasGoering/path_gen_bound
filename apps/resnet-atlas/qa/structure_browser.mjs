import {spawn} from 'node:child_process';
import {writeFileSync,mkdirSync} from 'node:fs';
import {fileURLToPath} from 'node:url';
import path from 'node:path';
const root=path.resolve(path.dirname(fileURLToPath(import.meta.url)),'..');
const url=process.env.ATLAS_PREVIEW_URL||'http://127.0.0.1:8874/';
const chrome=spawn('google-chrome',['--headless','--no-sandbox','--disable-gpu','--disable-dev-shm-usage','--no-first-run','--hide-scrollbars','--remote-debugging-pipe','--user-data-dir=/tmp/resnet-atlas-chrome'],{stdio:['ignore','ignore','pipe','pipe','pipe']});
let nextId=1,buffer='',session,errors=[],warnings=[],stderr='';const pending=new Map(),checks=[];
chrome.stderr.on('data',b=>stderr=(stderr+b).slice(-3000));
chrome.stdio[4].on('data',b=>{buffer+=b.toString();let i;while((i=buffer.indexOf('\0'))>=0){const s=buffer.slice(0,i);buffer=buffer.slice(i+1);if(!s)continue;const m=JSON.parse(s);if(m.id&&pending.has(m.id)){const p=pending.get(m.id);pending.delete(m.id);clearTimeout(p.timeout);m.error?p.reject(new Error(JSON.stringify(m.error))):p.resolve(m.result);}else if(m.method==='Runtime.exceptionThrown')errors.push(m.params.exceptionDetails);else if(m.method==='Runtime.consoleAPICalled'&&['error','warning'].includes(m.params.type))warnings.push(m.params.args.map(a=>a.value||a.description).join(' '));}});
function send(method,params={},sid=session){return new Promise((resolve,reject)=>{const id=nextId++,timeout=setTimeout(()=>{pending.delete(id);reject(new Error('CDP timed out: '+method));},60000);pending.set(id,{resolve,reject,timeout});chrome.stdio[3].write(JSON.stringify({id,method,params,...(sid?{sessionId:sid}:{})})+'\0');});}
async function evaluate(expression){if(/\bawait\b/.test(expression))expression='(async()=>{'+expression+'})()';const r=await send('Runtime.evaluate',{expression,returnByValue:true,awaitPromise:true});if(r.exceptionDetails)throw new Error(JSON.stringify(r.exceptionDetails));return r.result.value;}
async function waitFor(expr,timeout=60000){const begin=Date.now();while(Date.now()-begin<timeout){if(await evaluate(expr))return;await new Promise(r=>setTimeout(r,200));}throw new Error('Timed out waiting for '+expr);}
function check(value,label){if(!value)throw new Error('CHECK FAILED: '+label);checks.push(label);console.log('PASS:',label);}
async function screenshot(name){const r=await send('Page.captureScreenshot',{format:'png',captureBeyondViewport:false});writeFileSync(path.join(root,'previews',name),Buffer.from(r.data,'base64'));}
try{
 const {targetId}=await send('Target.createTarget',{url:'about:blank'},null);session=(await send('Target.attachToTarget',{targetId,flatten:true},null)).sessionId;await send('Runtime.enable');await send('Page.enable');await send('Emulation.setDeviceMetricsOverride',{width:1500,height:1150,deviceScaleFactor:1,mobile:false});await send('Page.navigate',{url});
 await waitFor('window.AtlasStructure?.data && document.querySelectorAll(".st-family-card").length>0');
 check(await evaluate('Atlas.state.view==="structure" && Atlas.state.layer===16'),'opens directly on the deepest structure overview');
 check(await evaluate('AtlasStructure.data.layers.length===17'),'measured organization covers all17 sites');
 check(await evaluate('document.querySelectorAll(".st-family-card").length>=8'),'automatically surfaces response families');
 check(await evaluate('document.querySelectorAll(".st-tree-node").length>1'),'automatically surfaces a readable gate partition');
 check(await evaluate('!performance.getEntriesByType("resource").some(r=>r.name.includes("/channels/")||r.name.includes("/bits/"))'),'overview loads without downloading large raw gate or magnitude banks');
 check(await evaluate('document.documentElement.scrollWidth<=innerWidth'),'desktop overview fits viewport');await screenshot('structure_desktop.png');await evaluate('document.getElementById("play-layers").click()');await waitFor('Atlas.state.layer!==16');await evaluate('Atlas.pause();Atlas.setLayer(16)');check(await evaluate('!performance.getEntriesByType("resource").some(r=>r.name.includes("/channels/")||r.name.includes("/bits/"))'),'structure playback uses precomputed organization without raw-bank downloads');
 await evaluate('document.querySelector("[data-task=cat_dog]").click()');
 check(await evaluate('AtlasStructure.state.task==="cat_dog" && document.getElementById("st-tree-score").textContent==="76.0%"'),'contrast displays measured confirmation result');check(await evaluate('(()=>{const t=AtlasStructure.data.layers[16].contrasts.cat_dog;return [...document.querySelectorAll(".st-tree-node.leaf")].every(el=>el.textContent.includes("Predicts "+Atlas.manifest.classes[t.nodes[+el.dataset.node].prediction]))})()'),'tree leaves show frozen discovery predictions separately from observed confirmation classes');
 const familyId=await evaluate('document.querySelector(".st-family-card").dataset.family');
 await evaluate('document.querySelector(".st-family-open").click()');
 check(await evaluate('!document.getElementById("st-family-detail").hidden && AtlasStructure.state.map==="family"'),'family selection reveals its measured responses and members');
 check(await evaluate('document.getElementById("st-family-detail").textContent.includes("LOWER-RESPONSE EXAMPLES")'),'family evidence includes lower-response examples');
 await evaluate('document.querySelector(".st-outline-button").click()');const cohort=await evaluate('AtlasStructure.state.cohort.slice()');await evaluate('Atlas.setLayer(12)');
 check(JSON.stringify(cohort)===JSON.stringify(await evaluate('AtlasStructure.state.cohort')),'same image cohort persists through depth');
 await evaluate('Atlas.setLayer(16);AtlasStructure.setTask("all");document.getElementById("st-flow-details").open=true;AtlasStructure.render()');
 check(await evaluate('document.getElementById("st-flow-note").textContent.includes("links")'),'cross-stage response correspondence is available');
 await evaluate('document.getElementById("st-tree-section").scrollIntoView();AtlasStructure.render()');await screenshot('structure_tree.png');
 const rootgate=await evaluate('AtlasStructure.data.layers[16].tree.nodes[0].gate');await evaluate('document.querySelector(".st-root-gate-button").click()');await waitFor('Atlas.state.view==="projection" && Atlas.getBit(0,0)!==null');
 check(await evaluate('Atlas.state.channel*16+Atlas.state.row*4+Atlas.state.col==='+rootgate),'automatically discovered split opens its exact spatial gate');
 check(await evaluate('Atlas.state.embedding==="neighbors" && document.getElementById("map-axis-label").textContent.includes("t-SNE")'),'raw microscope uses measured neighborhood map with correct method label');
 await evaluate('Atlas.setView("structure");window.scrollTo(0,0)');await send('Emulation.setDeviceMetricsOverride',{width:390,height:844,deviceScaleFactor:1,mobile:true});await new Promise(r=>setTimeout(r,250));
 check(await evaluate('document.documentElement.scrollWidth<=innerWidth'),'phone overview fits viewport');await screenshot('structure_mobile.png');
 check(errors.length===0,'no browser runtime exceptions');check(warnings.filter(w=>!w.includes('favicon')).length===0,'no application console errors');
 writeFileSync(path.join(root,'qa','structure_browser_results.json'),JSON.stringify({passed:true,url,checks,runtimeExceptions:errors,consoleWarnings:warnings},null,2)+'\n');console.log('ALL STRUCTURE BROWSER CHECKS PASSED');
}catch(e){console.error(e.stack);console.error('Browser exceptions',JSON.stringify(errors));console.error('Console errors',JSON.stringify(warnings));await screenshot('structure_failure.png').catch(()=>{});process.exitCode=1;}finally{chrome.kill('SIGTERM');for(const p of pending.values())clearTimeout(p.timeout);}
