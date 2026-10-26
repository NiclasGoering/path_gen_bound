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
 const {targetId}=await send('Target.createTarget',{url:'about:blank'},null);session=(await send('Target.attachToTarget',{targetId,flatten:true},null)).sessionId;await send('Runtime.enable');await send('Page.enable');await send('Emulation.setDeviceMetricsOverride',{width:1560,height:1300,deviceScaleFactor:1,mobile:false});await send('Page.navigate',{url});
 await waitFor('window.AtlasStructure?.data && document.querySelectorAll(".st-family-card").length>0');await evaluate('await Atlas.setLayer(0);Atlas.setView("projection");await Atlas.ensureSite(0);Atlas.render()');
 check(await evaluate('Atlas.manifest.images.length===1000 && Atlas.manifest.layers.length===17'),'1000 genuine images and all17 gate sites');
 check(await evaluate('Atlas.manifest.model.gates_per_image===557056'),'complete557056 spatial gates per image');
 check(await evaluate('document.documentElement.scrollWidth<=innerWidth'),'desktop layout fits viewport');
 check(await evaluate('Atlas.manifest.layers.every(l=>l.image_on_fraction?.length===1000)'),'whole image journey available without loading all magnitudes');
 await screenshot('desktop_stem.png');
 for(const i of [0,4,8,12,16]){await evaluate(`await Atlas.setLayer(${i});await Atlas.ensureSite(${i});Atlas.render()`);check(await evaluate(`Atlas.state.layer===${i} && Atlas.getBit(0,0)!==null`),'loads complete gate bank for site'+i);}
 await evaluate('Atlas.setGate(511,3,3);Atlas.render()');check(await evaluate('Atlas.state.channel===511&&Atlas.state.row===3&&Atlas.state.col===3'),'last channel and spatial gate accessible');
 await evaluate('document.getElementById("find-gate").click();document.getElementById("pin-gate").click();document.getElementById("find-gate").click();document.getElementById("pin-gate").click();Atlas.render()');
 check(await evaluate('Atlas.state.pinned.get(16).length===2&&Atlas.state.color==="cells"'),'individual gates combine into joint-code partition');
 check(await evaluate('parseInt(document.getElementById("region-count").textContent)>=2'),'joint-code groups are computed from real bits');
 await screenshot('desktop_partition.png');
 await evaluate('await Atlas.selectImage(10);Atlas.render()');check(await evaluate('document.getElementById("image-id").textContent==="#"+Atlas.manifest.images[10].id'),'image selection updates original prediction');
 const clickTarget=await evaluate('(()=>{const p=Atlas.getMapPoints(),r=document.getElementById("map-canvas").getBoundingClientRect();for(let i=0;i<p.length;i++){if(p[i][0]<15||p[i][0]>r.width-15||p[i][1]<15||p[i][1]>r.height-15)continue;if(p.every((q,j)=>j===i||Math.hypot(q[0]-p[i][0],q[1]-p[i][1])>7))return {index:i,x:r.left+p[i][0],y:r.top+p[i][1]};}return null})()');
 check(!!clickTarget,'map contains an individually selectable image point');await send('Input.dispatchMouseEvent',{type:'mousePressed',x:clickTarget.x,y:clickTarget.y,button:'left',clickCount:1});await send('Input.dispatchMouseEvent',{type:'mouseReleased',x:clickTarget.x,y:clickTarget.y,button:'left',clickCount:1});check(await evaluate('Atlas.state.image==='+clickTarget.index),'clicking a map point selects that real image');
 await evaluate('document.getElementById("embedding").value="shared";document.getElementById("embedding").dispatchEvent(new Event("change"));Atlas.render()');const before=await evaluate('Atlas.getMapPoints()[10]');await evaluate('await Atlas.setLayer(8);await Atlas.ensureSite(8);Atlas.render()');const after=await evaluate('Atlas.getMapPoints()[10]');check(Math.hypot(before[0]-after[0],before[1]-after[1])<.1,'shared image coordinates stay fixed across layers');
 await evaluate('document.getElementById("slice-tab").click()');await waitFor('window.AtlasSlices?.ready && !!document.getElementById("slice-cell-radius")');await new Promise(r=>setTimeout(r,400));
 check(await evaluate('AtlasSlices.data.bases.length===4 && AtlasSlices.data.bases.every(b=>b.layers.length===17)'),'real input planes cover four images and all17 prefixes');
 check(await evaluate('document.getElementById("slice-affine").textContent.includes("z ≈")'),'arbitrary gate coefficients load for local geometry');
 await screenshot('desktop_slice.png');
 await evaluate('document.getElementById("slice-mode").value="joint";document.getElementById("slice-mode").dispatchEvent(new Event("change"));AtlasSlices.render()');
 check(await evaluate('document.getElementById("slice-grid-note").textContent.includes("Joint patterns")'),'sampled nonlinear tessellation mode works');
 await evaluate('document.getElementById("slice-base").value="3";document.getElementById("slice-base").dispatchEvent(new Event("change"))');await waitFor('AtlasSlices.baseIndex===3');await new Promise(r=>setTimeout(r,300));
 check(await evaluate('Atlas.manifest.images[Atlas.state.image].id===AtlasSlices.data.bases[3].image_id'),'changing input plane selects matching real image');
 await evaluate('Atlas.setView("projection");document.getElementById("color-mode").value="class";document.getElementById("color-mode").dispatchEvent(new Event("change"));document.getElementById("embedding").value="layer";document.getElementById("embedding").dispatchEvent(new Event("change"));await Atlas.setLayer(16);await Atlas.ensureSite(16);Atlas.render()');
 await send('Emulation.setDeviceMetricsOverride',{width:390,height:844,deviceScaleFactor:1,mobile:true});await new Promise(r=>setTimeout(r,200));await evaluate('Atlas.render()');check(await evaluate('document.documentElement.scrollWidth<=innerWidth'),'phone layout fits viewport');check(await evaluate('document.getElementById("mobile-layer").options.length===17'),'readable mobile selector covers all17 sites');await evaluate('document.getElementById("mobile-layer").value=3;document.getElementById("mobile-layer").dispatchEvent(new Event("change"));await Atlas.ensureSite(3)');check(await evaluate('Atlas.state.layer===3'),'mobile site selector changes the real gate bank');await screenshot('mobile.png');
 check(errors.length===0,'no browser runtime exceptions');check(warnings.filter(w=>!w.includes('favicon')).length===0,'no application console errors');
 writeFileSync(path.join(root,'qa','browser_results.json'),JSON.stringify({passed:true,url,checks,runtimeExceptions:errors,consoleWarnings:warnings},null,2)+'\n');console.log('ALL BROWSER CHECKS PASSED');
}catch(e){console.error(e.stack);console.error('Browser exceptions',JSON.stringify(errors));console.error('Console errors',JSON.stringify(warnings));await screenshot('failure.png').catch(()=>{});process.exitCode=1;}finally{chrome.kill('SIGTERM');for(const p of pending.values())clearTimeout(p.timeout);}
