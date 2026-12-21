const $=s=>document.querySelector(s), all=s=>document.querySelectorAll(s);
const preview=$('#preview'),video=$('#video'),overlay=$('#overlay'),result=$('#result');
let runs=[],model='real',dataset='real',latest=false,page='scan',image,stream,live=false,analyzing=false,revision=0,photoUrl,waiting=false,pending,report,timeout;
const pct=x=>(x*100).toFixed(1)+'%';
function el(tag,content,parent,cls=''){
 const n=document.createElement(tag);n.textContent=content;n.className=cls;parent.append(n);return n
}
function notice(msg){
 const box=$('#notice');box.textContent=msg;box.hidden=false;clearTimeout(timeout);timeout=setTimeout(()=>box.hidden=true,8500)
}
async function api(path,body,method=body?'POST':'GET'){
 const r=await fetch('/api/'+path,{headers:{'X-MedScan':'local'},method,body});
 if(!r.ok){
  let d;try{d=await r.json()}catch{}
  throw Error(typeof d?.detail==='string'?d.detail:'Request failed. Check the local terminal.');
 }
 return r.json()
}
function options(){
 all('.model').forEach(s=>{
  s.replaceChildren(new Option('Real packages · 10 brands','real'),new Option('Starter · fictional demo','starter'));
  if(latest)s.add(new Option('Latest training run','latest'));
  for(const id of runs)s.add(new Option('Run '+id.slice(0,8)+' · '+id.slice(9,11)+':'+id.slice(11,13)+':'+id.slice(13,15),id));
  s.value=model;
  s.onchange=()=>{model=s.value;options();samples();clearScan();if(page==='report')showReport();else if(image&&!stream)analyze()}
 });
 all('.dataset').forEach(s=>{
  s.replaceChildren(new Option('Real packages · 10 brands','real'),new Option('My photos','custom'),new Option('Fictional demo','demo'));
  s.value=dataset;s.onchange=()=>{dataset=s.value;options();loadData()}
 });
}
function go(next){
 if(next!=='data')stopBurst();
 if(next!=='scan')stopCamera();
 page=next;
 all('section').forEach(s=>s.hidden=s.id!==next);
 all('nav button').forEach(b=>b.classList.toggle('active',b.dataset.page===next));
 if(next==='data'||next==='train')loadData();
 if(next==='report')showReport();
 if(next==='scan'&&image&&!analyzing)analyze();
 window.scrollTo(0,0)
}
all('nav button').forEach(b=>b.onclick=()=>go(b.dataset.page));
function clearScan(msg='Choose a photo and select Analyze package.'){
 revision++;overlay.width=1;result.className='verdict';result.textContent=msg;
 $('#scores').replaceChildren();$('#printed').replaceChildren();$('#mode').textContent=model==='starter'?'Demo model':model==='real'?'Real packages':'Saved model'
}
function stopCamera(){
 live=false;stream?.getTracks().forEach(t=>t.stop());stream=null;video.srcObject=null;
 video.hidden=true;preview.hidden=false;$('#camera').textContent='Use webcam';$('#live').textContent='Live scan';
 $('#capture').hidden=$('#live').hidden=true;
 if(page==='scan')clearScan()
}
async function setPhoto(blob,name){
 stopCamera();
 if(!blob||blob.size>12582912){notice('Choose a valid image under 12 MB.');return}
 if(photoUrl)URL.revokeObjectURL(photoUrl);
 image=blob;photoUrl=URL.createObjectURL(blob);preview.src=photoUrl;
 $('#source').textContent=name;clearScan();await analyze()
}
async function samples(load=false){
 const root=$('#samples');root.replaceChildren();
 $('#scopeHint').hidden=model!=='real';
 const demo=model==='starter';
 const names=demo?['Aster','Coral','Lumen','Demo']:['Cataflam','Adol','Augmentin','Brufen','Catafast','Claritine','Flagyl','Glucophage','Motilium','Zyrtec'];
 const ids=['05','01','05','01','03','03','03','03','03','01'];
 $('#sampleHint').textContent=demo?'Fictional packaging':'Real training photos · examples only';
 for(const [i,name] of names.entries()){
  const b=el('button','',root),img=el('img','',b);
  img.src=demo?'/api/example/'+i:'/api/image?mode=real&key='+encodeURIComponent(name+'/huawei_p30/'+ids[i]+'.jpg');
  img.alt=demo?'Demo '+(i+1):name;b.title=img.alt;el('span',img.alt,b);
  b.onclick=async()=>{
   try{
    const response=await fetch(img.src);
    if(!response.ok)throw Error('Unable to load preview.');
    await setPhoto(await response.blob(),img.alt+' · preview')
   }catch(e){notice(e.message)}
  };
 }
 if(load)await root.firstChild.onclick()
}
$('#upload').onclick=()=>$('#photo').click();
$('#photo').onchange=e=>{if(e.target.files[0])setPhoto(e.target.files[0],'Uploaded photo');e.target.value=''};
$('#camera').onclick=async()=>{
 if(stream){stopCamera();$('#source').textContent='Last photo';return}
 try{
  stream=await navigator.mediaDevices.getUserMedia({video:{width:960,height:720},audio:false});
  video.srcObject=stream;await video.play();video.hidden=false;preview.hidden=true;
  $('#capture').hidden=$('#live').hidden=false;$('#camera').textContent='Stop camera';$('#source').textContent='Webcam';
  clearScan('Frame one package, then click Capture or Live scan.')
 }catch(e){stopCamera();notice('Allow camera access or upload a photo.')}
};
function snapshot(){
 const c=document.createElement('canvas');c.width=video.videoWidth;c.height=video.videoHeight;
 c.getContext('2d').drawImage(video,0,0);return new Promise(res=>c.toBlob(res,'image/jpeg',.93))
}
$('#capture').onclick=async()=>setPhoto(await snapshot(),'Camera photo');
$('#live').onclick=async()=>{
 if(live){live=false;$('#live').textContent='Live scan';return}
 live=true;$('#live').textContent='Pause live';
 while(live&&stream){await analyze();await new Promise(res=>setTimeout(res,650))}
};
window.addEventListener('pagehide',stopCamera);
$('#threshold').oninput=e=>{$('#thresholdText').textContent=e.target.value+'%';clearScan('Analyze again with the new threshold.')};
$('#ocr').onchange=()=>clearScan('Analyze again to refresh the text check.');
$('#run').onclick=()=>analyze();
async function analyze(){
 if(analyzing){waiting=true;return}
 if(!image&&!stream)return;
 const id=revision;analyzing=true;$('#run').disabled=true;$('#laser').hidden=false;
 if(!live){result.className='verdict';result.textContent='Reading packaging… First launch loads TensorFlow and OCR.'}
 try{
  const form=new FormData();form.append('image',stream?await snapshot():image,'image.jpg');
  const r=await api('predict?model='+model+'&threshold='+Number($('#threshold').value)/100+'&ocr='+$('#ocr').checked,form);
  if(id!==revision)return;
  $('#mode').textContent=r.mode==='demo'?'Fictional demo':r.mode==='real'?'Real packages':'Custom training';
  result.className='verdict '+(r.candidate?'ok':'warn');result.replaceChildren();
  el('b',r.candidate?'Possible match · '+r.candidate:'Unknown · review needed',result);
  el('div',r.warning||r.reason,result);
  if(r.mentions.length)el('small','OCR words · '+r.mentions.join(', '),result);
  if(r.changed)el('div','Dataset changed since training. Retrain to update.',result);
  $('#scores').replaceChildren();
  for(const item of r.top){
   const div=el('div','',$('#scores'),'score'),row=el('div','',div,'row');
   el('span',item.label,row);el('span',pct(item.score),row);
   el('div','',el('div','',div,'track')).style.width=pct(item.score);
  }
  $('#printed').replaceChildren();overlay.width=r.size[0];overlay.height=r.size[1];
  const ctx=overlay.getContext('2d');ctx.strokeStyle='#00b584';ctx.lineWidth=Math.max(1,overlay.width/340);
  for(const t of r.ocr){
   el('span',t.text,$('#printed'),'token');ctx.beginPath();
   t.box.forEach(([x,y],i)=>i?ctx.lineTo(x,y):ctx.moveTo(x,y));ctx.closePath();ctx.stroke();
  }
  if(!r.ocr.length)el('small',$('#ocr').checked?'No text detected.':'OCR off.',$('#printed'));
 }catch(e){if(id===revision){clearScan(e.message);live=false;$('#live').textContent='Live scan'}}
 finally{analyzing=false;$('#run').disabled=false;$('#laser').hidden=true;if(waiting){waiting=false;if(page==='scan')analyze()}}
}
$('#copy').onclick=async()=>{
 pending=stream?await snapshot():image;
 if(!pending)return;
 $('#batch').value='';const target=$('#pending');target.replaceChildren();
 const thumb=el('img','',target);thumb.src=URL.createObjectURL(pending);thumb.onload=()=>URL.revokeObjectURL(thumb.src);
 el('small','One selected image',target);dataset='custom';options();go('data')
};
$('#batch').onchange=()=>{pending=null;$('#pending').replaceChildren()};
$('#collection').onsubmit=async e=>{
 e.preventDefault();const files=pending?[pending]:[...$('#batch').files];
 if(!files.length)return notice('Select photos or use Add to dataset on the Scan page.');
 const label=$('#label').value,pack=$('#pack').value;
 $('#store').disabled=true;
 let count=0,problem='';
 for(const f of files){
  $('#saved').textContent='Saving '+(count+1)+' of '+files.length;
  const form=new FormData();form.append('label',label);form.append('pack',pack);form.append('image',f,'package.jpg');
  try{await api('photos',form);count++}catch(err){problem=err.message}
 }
 $('#saved').textContent=count+' saved. '+(files.length-count)+' skipped. '+problem;
 $('#store').disabled=false;
 if(count){pending=null;$('#batch').value='';$('#pending').replaceChildren()}
 dataset='custom';options();loadData()
};
async function loadData(){
 const mode=dataset;
 try{
  const d=await api('catalog?mode='+mode);
  if(mode!==dataset)return;
  const names=Object.keys(d.classes);
  $('#totals').textContent=names.length+' labels · '+d.count+' images';
  $('#ready').textContent=d.reason||'Ready to train. '+d.protocol;
  $('#trainInfo').textContent=d.reason||names.length+' labels · '+d.count+' photos · '+d.protocol;
  $('#start').disabled=!!d.reason||training;
  $('#library').replaceChildren();$('#labels').replaceChildren();
  for(const [name,groups] of Object.entries(d.classes)){
   if(mode==='custom')$('#labels').append(new Option(name,name));
   const item=el('details','',$('#library'));
   el('summary',name+' · '+Object.values(groups).flat().length+' photos',item);
   for(const [group,keys] of Object.entries(groups)){
    el('small',group+' · '+keys.length+' photos',item);
    const grid=el('div','',item,'thumbs');
    for(const key of keys){
     const b=el('button',mode!=='custom'?'View':'Remove',grid);
     const img=el('img','',b);img.loading='lazy';img.src='/api/image?mode='+mode+'&key='+encodeURIComponent(key);img.alt=name;
     b.onclick=async()=>{
      if(mode!=='custom'){window.open(img.src,'_blank','noopener');return}
      if(confirm('Remove this saved photo from '+name+'?')){
       try{await api('photos/'+key,null,'DELETE');loadData()}catch(e){notice(e.message)}
      }
     }
    }
   }
  }
 }catch(e){notice(e.message)}
}
$('#toTrain').onclick=()=>go('train');
$('#viewReport').onclick=()=>go('report');
let training=false;
async function poll(){
 try{
  const s=await api('status');$('#runState').textContent=s.message;
  runs=s.runs;latest=s.latest;training=s.running;$('#progress').hidden=!training;$('#start').disabled=training;
  $('#progress').value=s.percent||0;
  $('#eta').textContent=s.percent?s.percent+'% · '+(s.running?'roughly '+s.eta+' s of epochs left, plus export':'run ended'):'';
  $('#liveChart').replaceChildren();
  if(s.history?.length){
   const last=s.history.at(-1);
   el('small','Validation accuracy '+pct(last.val.accuracy)+' · loss '+last.val.loss.toFixed(3),$('#liveChart'));
   chart($('#liveChart'),[{name:s.name,history:s.history,epoch:s.history.length}],'accuracy',true)
  }
  if(training){setTimeout(poll,1250);return}
  if(s.done){model='latest';samples();clearScan();if(page==='report')showReport();if(page==='scan')analyze()}
  options();loadData()
 }catch(e){notice(e.message);$('#start').disabled=false}
}
$('#start').onclick=async()=>{

 $('#start').disabled=true;
 try{
  await api('train?mode='+dataset+'&method='+$('#method').value+'&epochs='+Number($('#epochs').value),new FormData());
  poll()
 }catch(e){notice(e.message);$('#start').disabled=false}
};
function table(parent,header,rows,matrix=false){
 parent.replaceChildren();const t=el('table','',parent),h=el('tr','',t);
 for(const v of header)el('th',v,h);
 rows.forEach((row,i)=>{const tr=el('tr','',t);
  row.forEach((v,j)=>{const cell=el('td',v,tr);if(matrix&&j>0&&v>0)cell.className=i===j-1?'ok':'warn'})
 })
}
function chart(root=$('#curves'),items=report.candidates,key=$('#series').value,livePlot=false){
 if(!livePlot)root.replaceChildren();
 for(const c of items){
  el('h3',c.name+(livePlot?' · epoch ':' · best epoch ')+c.epoch,root);
  el('small','Validation macro F1 '+pct(c.history[c.epoch-1].val.f1),root);
  const maximum=key==='accuracy'?1:Math.max(.01,...c.history.flatMap(p=>[p.train.loss,p.val.loss]));
  const svg=document.createElementNS('http://www.w3.org/2000/svg','svg');svg.setAttribute('viewBox','0 0 440 180');
  let lines='';
  for(let i=0;i<5;i++)lines+='<line x1="44" x2="420" y1="'+(14+i*34)+'" y2="'+(14+i*34)+'" stroke="#d9e6e7"/><text x="36" y="'+(18+i*34)+'" text-anchor="end">'+(maximum*(1-i/4)).toFixed(2)+'</text>';
  for(const [split,color] of [['train','#007960'],['val','#7456db']]){
   const coords=c.history.map((p,i)=>(44+i*376/Math.max(1,c.history.length-1))+','+(150-136*p[split][key]/maximum));
   lines+='<polyline points="'+coords.join(' ')+'" stroke="'+color+'" stroke-width="2.6" fill="none"/>'
  }
  svg.innerHTML=lines+'<text x="44" y="170">Epoch 1</text><text x="420" y="170" text-anchor="end">'+c.history.length+'</text>';
  root.append(svg);el('span','Training',root,'badge').style.color='#007960';el('span','Validation',root,'badge').style.color='#7456db';
 }
}
$('#series').onchange=()=>{if(report)chart()};
async function showReport(){
 try{
  const r=await api('report?model='+model);report=r;
  $('#reportInfo').className='verdict';$('#reportInfo').textContent=(r.mode==='demo'?'Fictional demo only. Results do not measure performance on real medicines. ':r.mode==='real'?'Real package photos. ':'Custom dataset. ')+(r.protocol||'')+' '+(r.changed?'Dataset has changed since this run. ':'')+'Training / validation / test images: '+r.sizes.join(' / ')+'. Metrics use visual predictions before rejection.';
  const box=$('#metrics');box.replaceChildren();
  for(const [title,v] of [['Selected model',r.winner],['Test accuracy',pct(r.test.accuracy)],['Macro F1',pct(r.test.f1)],['Test loss',r.test.loss.toFixed(4)]]){
   const card=el('article','',box);el('small',title,card);el('b',v,card)
  }
  chart();
  table($('#matrix'),['Actual ↓',...r.labels.map((_,i)=>i+1)],r.test.matrix.map((row,i)=>[(i+1)+'. '+r.labels[i],...row]),true);
  table($('#classes'),['Label','Precision','Recall','F1','Test photos'],r.test.classes.map((c,i)=>[r.labels[i],pct(c.precision),pct(c.recall),pct(c['f1-score']),c.support]));
  $('#lite').textContent='Keras vs. TFLite maximum absolute difference on sampled test inputs: '+r.max_lite_difference.toExponential(2)+'.';
  $('#downloads').replaceChildren();
  for(const [kind,title] of [['mobile.zip','Flutter kit'],['package.keras','Keras'],['report.json','JSON report']]){
   const a=el('a',title+' ↓',$('#downloads'),'button');a.href='/api/export?model='+model+'&kind='+kind;
  }
 }catch(e){notice(e.message)}
}
(async()=>{
 const s=await api('status');runs=s.runs;latest=s.latest;options();
 if(s.running)poll();
 await samples(true)
})().catch(e=>notice(e.message));

let burstSession=null;
function stopBurst(){
 if(!burstSession)return;
 burstSession.cancel=true;
 burstSession.media?.getTracks().forEach(t=>t.stop());
 $('#burstVideo').hidden=true;$('#burstVideo').srcObject=null
}
window.addEventListener('pagehide',stopBurst);
$('#burst').onclick=async()=>{
 if(burstSession)return stopBurst();
 const label=$('#label').value.trim(),pack=$('#pack').value;
 if(label.length<2||!$('#collection').reportValidity())return notice('Enter the printed label first.');
 const v=$('#burstVideo'),status=$('#saved'),session={cancel:false};
 burstSession=session;
 const fields=[$('#label'),$('#pack'),$('#batch'),$('#store')];
 fields.forEach(f=>f.disabled=true);
 $('#burst').textContent='Stop capture';
 let saved=0,skipped=0;
 try{
  session.media=await navigator.mediaDevices.getUserMedia({video:{width:960,height:720},audio:false});
  if(session.cancel)return;
  v.srcObject=session.media;v.hidden=false;await v.play();
  const c=document.createElement('canvas');c.width=v.videoWidth;c.height=v.videoHeight;
  for(let i=0;i<50&&saved<30&&!session.cancel;i++){
   c.getContext('2d').drawImage(v,0,0);
   const frame=await new Promise(resolve=>c.toBlob(resolve,'image/jpeg',.9));
   if(session.cancel)break;
   const data=new FormData();data.append('image',frame,'camera.jpg');data.append('pack',pack);data.append('label',label);
   try{await api('photos',data);saved++}catch(e){if(!e.message.includes('already'))throw e;skipped++}
   status.textContent=label+' · '+saved+' of 30 saved. Vary the angle slowly.';
   await new Promise(r=>setTimeout(r,420))
  }
 }catch(e){notice(e.message||'Check your camera permission.')}
 finally{
  stopBurst();burstSession=null;fields.forEach(f=>f.disabled=false);
  $('#burst').textContent='Capture 30 photos with webcam';
  status.textContent=label+' · '+saved+' saved, '+skipped+' duplicates skipped. Review your photos below.';
  if(page==='data'){dataset='custom';options();loadData()}
 }
};
