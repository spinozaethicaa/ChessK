const $=id=>document.getElementById(id);
const DEFAULT=[100,320,335,500,950,8,12,16];
const symbols=['','♟','♞','♝','♜','♛','♚'];
const names=['','piyon','at','fil','kale','vezir','şah'];
const fmt=n=>new Intl.NumberFormat('tr-TR',{maximumFractionDigits:2}).format(n);
const storage={get:(key,fallback)=>{try{return JSON.parse(localStorage.getItem(key))??fallback;}catch{return fallback;}},set:(key,value)=>{try{localStorage.setItem(key,JSON.stringify(value));}catch{}}};
let moves=storage.get('chessk.moves',[]),human=storage.get('chessk.human',1),choice=human,flipped=human===-1,position=null,selected=null,busy=false,generation=0,controller=null,weights=storage.get('chessk.activeWeights',null),trained=storage.get('chessk.model',null),searchEvents=storage.get('chessk.searchLogs',[]),trainingEvents=[],cursor=0,trainingRunning=false,polling=false,toastTimer;
const squareName=s=>'abcdefgh'[s&7]+(8-(s>>4));
function toast(message){$('toast').textContent=message;$('toast').classList.add('show');clearTimeout(toastTimer);toastTimer=setTimeout(()=>$('toast').classList.remove('show'),4500);}
async function api(path,data){const response=await fetch(path,{method:data===undefined?'GET':'POST',headers:data===undefined?{}:{'Content-Type':'application/json'},body:data===undefined?undefined:JSON.stringify(data)});const result=await response.json();if(!response.ok)throw Error(result.error||'İstek tamamlanamadı');return result;}
function download(name,text,type='application/json'){const url=URL.createObjectURL(new Blob([text],{type})),a=document.createElement('a');a.href=url;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);}
function persist(){storage.set('chessk.moves',moves);storage.set('chessk.human',human);}
function tab(name){document.querySelectorAll('.page').forEach(p=>p.classList.toggle('active',p.id===name));document.querySelectorAll('[data-tab]').forEach(b=>b.classList.toggle('active',b.dataset.tab===name));$('page-name').textContent={play:'Oyun masası',training:'Eğitim laboratuvarı',about:'Motor & maliyet'}[name];}
document.querySelectorAll('[data-tab]').forEach(b=>b.onclick=()=>tab(b.dataset.tab));
function render(){
  if(!position)return;
  const board=$('board');board.replaceChildren();
  const last=moves.at(-1),lastSquares=last?[last.slice(0,2),last.slice(2,4)]:[];
  const targets=selected===null?[]:position.legal.filter(m=>m.start===selected).map(m=>m.end);
  for(let row=0;row<8;row++)for(let col=0;col<8;col++){
    const r=flipped?7-row:row,f=flipped?7-col:col,s=r*16+f,p=position.board[s],button=document.createElement('button');
    button.className='square'+((r+f)%2?' dark':'')+(s===selected?' selected':'')+(targets.includes(s)?' legal':'')+(lastSquares.includes(squareName(s))?' last':'')+(position.check===s?' check':'');
    button.dataset.square=squareName(s);button.setAttribute('aria-label',squareName(s)+(p?` ${p>0?'Beyaz':'Siyah'} ${names[Math.abs(p)]}`:' boş')+(targets.includes(s)?' yasal hedef':''));
    if(p){const piece=document.createElement('span');piece.className='piece'+(p>0?' white':'');piece.textContent=symbols[Math.abs(p)];button.append(piece);}
    if(col===0){const rank=document.createElement('span');rank.className='coord rank';rank.textContent=8-r;button.append(rank);}
    if(row===7){const file=document.createElement('span');file.className='coord file';file.textContent='abcdefgh'[f];button.append(file);}
    button.onclick=()=>select(s);board.append(button);
  }
  $('opponent-color').textContent=human===1?'SİYAH TAŞLAR':'BEYAZ TAŞLAR';
  const ended=!['playing','check'].includes(position.status);
  $('turn-tag').textContent=ended?'OYUN BİTTİ':busy?'CHESSK DÜŞÜNÜYOR':position.turn===human?'SIRA SENDE':'SIRA CHESSK’DA';
  const result=position.status==='mate'?(position.turn===human?'Mat. ChessK kazandı.':'Mat! Kazandın.') : position.status==='stalemate'?'Pat. Oyun berabere.':position.status==='draw'?'Berabere: tekrar, 50 hamle veya yetersiz taş.':null;
  $('game-status').textContent=result||(position.status==='check'?'Şah! ': '')+(human===1?'Beyaz':'Siyah')+' taşlarla oynuyorsun';
  $('board-hint').textContent=result||(busy?'ChessK olasılıkları inceliyor…':selected!==null?'İşaretli karelerden birini seç':'Bir taşa tıklayarak başla');
  $('engine-status').textContent=busy?'Düşünüyor · Python araması çalışıyor':weights?'Deneysel model · Hazır':'Sıfırdan geliştirildi · Hazır';
  $('undo').disabled=!moves.length||busy;
  $('move-count').textContent=position.records.length+' YARIM HAMLE';
  const list=$('moves');
  if(position.records.length){list.replaceChildren();for(let i=0;i<position.records.length;i+=2){const row=document.createElement('div');row.className='move-row';for(const text of [String(i/2+1)+'.',position.records[i].san,position.records[i+1]?.san||'—']){const span=document.createElement('span');span.textContent=text;row.append(span);}list.append(row);}list.scrollTop=list.scrollHeight;}
  else list.innerHTML='<div class="empty-moves"><span>♙</span><p>İlk hamle senin.</p><small>Hikâye burada yazılacak.</small></div>';
  const score=position.score/100;$('eval-fill').style.height=(50+Math.max(-44,Math.min(44,score*8)))+'%';$('eval-value').textContent=(score>0?'+':'')+score.toFixed(1);
  $('model-status').textContent=weights?'Oyunda: eğitilmiş deneysel ağırlıklar':'Oyunda: başlangıç ağırlıkları';
}
async function select(s){
  if(busy||!position||position.turn!==human||!position.legal.length)return;
  const available=position.legal.filter(m=>m.start===selected&&m.end===s);
  if(available.length){
    let move=available[0];
    if(available.some(m=>m.promotion)){
      const chosen=await new Promise(resolve=>{const dialog=$('promotion-dialog');$('promotion-options').replaceChildren();for(const option of available){const b=document.createElement('button');b.textContent=symbols[option.promotion];b.setAttribute('aria-label',names[option.promotion]);b.onclick=()=>{dialog.close();resolve(option);};$('promotion-options').append(b);}dialog.oncancel=()=>resolve(null);dialog.showModal();});
      if(!chosen)return;move=chosen;
    }
    const next=[...moves,move.uci];selected=null;busy=true;render();
    try{position=await api('/api/state',{moves:next});moves=next;persist();busy=false;render();await engineTurn();}catch(e){busy=false;toast(e.message);render();}
  }else{selected=position.board[s]*human>0?(selected===s?null:s):null;render();}
}
function showInfo(info){
  $('depth').textContent=info.depth;$('nodes').textContent=info.nodes>=1000?fmt(info.nodes/1000)+'k':info.nodes;$('search-time').textContent=fmt(info.elapsed/1000)+'s';
  const line=document.createElement('div');line.textContent=`› d${info.depth} · ${info.move} · ${(info.score/100).toFixed(2)} · ${info.nodes} düğüm`;$('search-log').append(line);if($('search-log').children.length>30)$('search-log').firstChild.remove();$('search-log').scrollTop=$('search-log').scrollHeight;
  searchEvents.push({...info,timestamp:new Date().toISOString(),fen:position.fen});searchEvents=searchEvents.slice(-1000);storage.set('chessk.searchLogs',searchEvents);
}
async function engineTurn(){
  if(!position||position.turn===human||!position.legal.length)return;
  busy=true;selected=null;render();const request=++generation;controller=new AbortController();
  try{
    const response=await fetch('/api/search',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({moves,time_ms:Number($('difficulty').value),weights}),signal:controller.signal});
    if(!response.ok){const error=await response.json();throw Error(error.error);}
    const reader=response.body.getReader(),decoder=new TextDecoder();let buffer='',gotBest=false;
    while(true){const {done,value}=await reader.read();buffer+=decoder.decode(value||new Uint8Array(),{stream:!done});const lines=buffer.split('\n');buffer=lines.pop();for(const line of lines){if(!line.trim()||request!==generation)continue;const event=JSON.parse(line);if(event.type==='info')showInfo(event);if(event.type==='best'){gotBest=true;if(event.move)moves.push(event.move);position=event.state;persist();}}if(done)break;}
    if(!gotBest&&request===generation)throw Error('Motor yanıtı kesildi. Tekrar deneyebilirsin.');
  }catch(e){if(e.name!=='AbortError'&&request===generation){toast(e.message);$('engine-status').textContent='Arama tamamlanamadı';}}
  finally{if(request===generation){busy=false;render();if(position.turn!==human&&position.legal.length){$('board-hint').textContent='Motor araması kesildi. Tekrar denemek için tıkla.';$('board-hint').onclick=()=>{if(!busy)engineTurn();};}}}
}
document.querySelectorAll('[data-color]').forEach(b=>{b.classList.toggle('selected',Number(b.dataset.color)===choice);b.onclick=()=>{choice=Number(b.dataset.color);document.querySelectorAll('[data-color]').forEach(x=>x.classList.toggle('selected',x===b));};});
$('new-game').onclick=()=>{if(moves.length||busy)$('new-dialog').showModal();else newGame();};
$('cancel-new').onclick=()=>$('new-dialog').close();$('confirm-new').onclick=()=>{$('new-dialog').close();newGame();};
async function newGame(){generation++;controller?.abort();busy=false;selected=null;human=choice|| (Math.random()<.5?1:-1);flipped=human===-1;try{position=await api('/api/state',{moves:[]});moves=[];persist();$('depth').textContent='—';$('nodes').textContent='—';$('search-time').textContent='—';render();await engineTurn();}catch(e){toast(e.message);}}
$('flip').onclick=()=>{flipped=!flipped;render();};
$('undo').onclick=async()=>{if(busy||!moves.length)return;const next=moves.slice(0,Math.max(0,moves.length-(position.turn===human?2:1)));try{position=await api('/api/state',{moves:next});moves=next;selected=null;persist();render();}catch(e){toast(e.message);}};
$('export-search').onclick=()=>download('chessk-arama.jsonl',searchEvents.map(e=>JSON.stringify(e)).join('\n'),'application/x-ndjson');
$('export-pgn').onclick=()=>{const status=position.status,result=status==='mate'?(position.turn===1?'0-1':'1-0'):['draw','stalemate'].includes(status)?'1/2-1/2':'*';let text=`[Event "ChessK Atölyesi"]\n[Site "Yerel"]\n[Date "${new Date().toLocaleDateString('sv-SE').replaceAll('-','.')}" ]\n[White "${human===1?'Sen':'ChessK'}"]\n[Black "${human===-1?'Sen':'ChessK'}"]\n[Result "${result}"]\n\n`;for(let i=0;i<position.records.length;i++)text+=(i%2===0?`${i/2+1}. `:'')+position.records[i].san+' ';download('chessk.pgn',text+result,'application/x-chess-pgn');};
function trainingControls(){
  $('start-training').disabled=trainingRunning;$('stop-training').disabled=!trainingRunning;$('samples').disabled=trainingRunning;$('seed').disabled=trainingRunning;$('use-model').disabled=!trained||trainingRunning||busy;$('export-model').disabled=!trained;
  $('training-indicator').textContent=trainingRunning?'EĞİTİLİYOR':'BEKLEMEDE';
}
function drawChart(){
  const samples=trainingEvents.filter(e=>e.type==='sample');$('chart-empty').style.display=samples.length?'none':'grid';
  const svg=$('loss-chart');svg.replaceChildren();const NS='http://www.w3.org/2000/svg';
  const add=(tag,attrs,text)=>{const el=document.createElementNS(NS,tag);for(const [k,v]of Object.entries(attrs))el.setAttribute(k,v);if(text!==undefined)el.textContent=text;svg.append(el);return el;};
  const max=Math.max(.01,...samples.flatMap(e=>[e.loss,e.validation]));
  for(let i=0;i<5;i++){const y=15+i*42;add('line',{x1:45,x2:630,y1:y,y2:y,stroke:'#e5eadc','stroke-dasharray':'3 5'});add('text',{x:0,y:y+4,fill:'#9ba88b','font-size':10},(max*(1-i/4)).toFixed(3));}
  if(!samples.length)return;
  for(const [key,color]of [['loss','#537543'],['validation','#c4a56d']]){const points=samples.map((e,i)=>`${45+i/Math.max(1,samples.length-1)*580},${183-e[key]/max*168}`).join(' ');add('polyline',{points,fill:'none',stroke:color,'stroke-width':2.5,'stroke-linejoin':'round','stroke-linecap':'round'});}
  add('text',{x:45,y:207,fill:'#9ba88b','font-size':10},'1');add('text',{x:590,y:207,fill:'#9ba88b','font-size':10},String(samples.at(-1).sample));
}
function elapsed(ms){const seconds=Math.floor(ms/1000);return String(Math.floor(seconds/60)).padStart(2,'0')+':'+String(seconds%60).padStart(2,'0');}
function appendEvent(e){
  trainingEvents.push(e);trainingEvents=trainingEvents.slice(-2000);const row=document.createElement('div'),stamp=document.createElement('span');stamp.textContent=e.timestamp?new Date(e.timestamp).toLocaleTimeString('tr-TR'):'—';row.append(stamp);
  if(e.type==='start')row.append(`BAŞLADI · seed=${e.seed} · ${e.samples} pozisyon · Python CPU`);
  if(e.type==='sample'){
    row.append(`[${e.sample}/${e.total}] d=${e.depth} nodes=${e.nodes} MSE=${e.loss.toFixed(5)} MAE=${e.validation.toFixed(5)} güncelleme=${e.steps}`);
    $('sample-count').textContent=e.accepted;$('loss').textContent=e.loss.toFixed(4);$('val-loss').textContent=e.validation.toFixed(4);$('training-progress').style.width=(e.sample/e.total*100)+'%';$('training-state').textContent=`${e.sample} / ${e.total} pozisyon · ${e.steps} güncelleme`;$('train-duration').textContent=elapsed(e.elapsed);
  }
  if(e.type==='complete'){
    row.append(`${e.stopped?'DURDURULDU':'TAMAMLANDI'} · ${e.accepted} örnek · ${e.steps} güncelleme · ${fmt(e.elapsed/1000)} sn · CPU ${fmt(e.cpu_seconds)} sn`);
    trained={version:1,engine:'ChessK',method:'search-distillation',weights:e.weights,seed:e.seed,steps:e.steps,run_id:e.run_id};storage.set('chessk.model',trained);storage.set('chessk.lastRun',e);$('training-state').textContent=`${e.stopped?'Durduruldu':'Tamamlandı'} · ${e.accepted} örnek · ${e.steps} güncelleme`;$('train-duration').textContent=elapsed(e.elapsed);updateCost();
  }
  $('training-log').append(row);while($('training-log').children.length>250)$('training-log').firstChild.remove();$('training-log').scrollTop=$('training-log').scrollHeight;
}
async function pollTraining(){
  if(polling)return;polling=true;
  try{
    const result=await api('/api/training/status?since='+cursor);cursor=result.cursor;
    if(result.events.length){if(result.events[0].type==='start'){trainingEvents=[];$('training-log').replaceChildren();}result.events.forEach(appendEvent);drawChart();}
    trainingRunning=result.running;trainingControls();if(result.error){toast(result.error);$('training-state').textContent='Eğitim hatası: '+result.error;}
  }catch(e){if(trainingRunning)toast('Eğitim bağlantısı kesildi. Python hizmetini kontrol et.');}finally{polling=false;setTimeout(pollTraining,trainingRunning?500:2000);}
}
$('start-training').onclick=async()=>{try{await api('/api/training/start',{samples:Number($('samples').value),seed:Number($('seed').value),weights:trained?.weights||DEFAULT});cursor=0;trainingEvents=[];$('training-log').replaceChildren();trainingRunning=true;trainingControls();$('training-progress').style.width='0%';$('training-state').textContent='Python eğitimi başlıyor…';}catch(e){toast(e.message);}};
$('stop-training').onclick=async()=>{try{await api('/api/training/stop',{});$('stop-training').disabled=true;$('training-state').textContent='Mevcut örnek tamamlanınca duracak…';}catch(e){toast(e.message);}};
$('use-model').onclick=()=>{if(busy){toast('Modeli uygulamak için aramanın bitmesini bekle.');return;}weights=[...trained.weights];storage.set('chessk.activeWeights',weights);render();toast('Eğitilmiş ağırlıklar bir sonraki motor hamlesinde kullanılacak.');};
$('reset-model').onclick=()=>{if(busy){toast('Aramanın bitmesini bekle.');return;}weights=null;storage.set('chessk.activeWeights',null);render();toast('Oyunda başlangıç ağırlıkları kullanılacak.');};
$('export-model').onclick=()=>download('chessk-model.json',JSON.stringify(trained,null,2));
$('export-training').onclick=()=>download('chessk-egitim.jsonl',trainingEvents.map(e=>JSON.stringify(e)).join('\n')+'\n','application/x-ndjson');
function updateCost(){const watts=Math.max(0,Number($('watts').value)||0),tariff=Math.max(0,Number($('tariff').value)||0),hours=Math.max(0,Number($('hours').value)||0);$('cost-estimate').textContent=fmt(watts/1000*hours*tariff)+' TL';const run=storage.get('chessk.lastRun',null);$('run-cost').textContent=run?(watts/1000*run.elapsed/3600000*tariff).toLocaleString('tr-TR',{maximumFractionDigits:6})+' TL':'—';}
for(const id of ['watts','tariff','hours']){$(id).value=storage.get('chessk.cost.'+id,$(id).value);$(id).oninput=()=>{storage.set('chessk.cost.'+id,$(id).value);updateCost();};}
async function init(){
  try{try{position=await api('/api/state',{moves});}catch{moves=[];position=await api('/api/state',{moves:[]});persist();}render();trainingControls();updateCost();drawChart();
    const status=await api('/api/training/status');
    if(!status.events.length){const history=await api('/api/training/history');if(history.length){$('training-log').replaceChildren();history.forEach(appendEvent);drawChart();$('training-indicator').textContent='SON GERÇEK KOŞU';trainingControls();}}
    pollTraining();engineTurn();
  }catch(e){toast('Python hizmetine bağlanılamadı: '+e.message);$('board-hint').textContent='start.bat dosyasını açarak Python hizmetini başlat.';}
}
init();
