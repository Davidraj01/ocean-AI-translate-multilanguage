const videoInput=document.getElementById('video'), filename=document.getElementById('filename'), go=document.getElementById('go'), statusBox=document.getElementById('status'), download=document.getElementById('download'), bar=document.getElementById('bar'), barFill=document.getElementById('barfill'), playerCard=document.getElementById('playerCard');
let jobId=null, barTimer=null, busy=false, runSeq=0;
const LOAD_SECONDS=10;
async function loadLanguages(){const data=await fetch('/api/languages').then(r=>r.json());const root=document.getElementById('langs');let saved=[];try{saved=JSON.parse(localStorage.getItem('ov_langs')||'[]')}catch(e){}const ok=data.filter(x=>x.available).map(x=>x.code);saved=saved.filter(c=>ok.includes(c));root.innerHTML=data.map(x=>`<label class="lang ${x.available?'':'disabled'}"><input type="checkbox" value="${x.code}" ${x.available?(saved.length?saved.includes(x.code):x.code==='ta')?'checked':'':''} ${x.available?'':'disabled'}><span>${x.name}<small>${x.available?'Natural AI voice':'Voice not configured yet'}</small></span></label>`).join('');
const src=document.getElementById('srcLang');let savedSrc='auto';try{savedSrc=localStorage.getItem('ov_src')||'auto'}catch(e){}
if(src){src.innerHTML='<option value="auto">Auto-detect</option>'+data.filter(x=>x.available).map(x=>`<option value="${x.code}">${x.name}</option>`).join('');if([...src.options].some(o=>o.value===savedSrc))src.value=savedSrc}}
loadLanguages();
/* ---- Cloned CEO voice: upload a sample once, then use it for the dubbed audio ---- */
const ceoSample=document.getElementById('ceoSample'), ceoMsg=document.getElementById('ceoMsg');
async function loadVoice(){try{const v=await fetch('/api/voice').then(r=>r.json());if(v.available&&v.ready){ceoMsg.textContent='Cloned CEO voice is ready. It speaks every male line (it works as the male voice). Female lines keep the female voice.'}else if(!v.available){ceoMsg.textContent='CEO voice needs FISH_API_KEY in .env.'}else{ceoMsg.textContent='Upload a clear voice sample (10-60 seconds) to make the cloned CEO voice.'}}catch(e){ceoMsg.textContent='Could not read CEO voice status.'}}
loadVoice();
ceoSample.addEventListener('change',async()=>{const f=ceoSample.files[0];if(!f)return;ceoMsg.textContent='Cloning the CEO voice from the sample…';try{const fd=new FormData();fd.append('sample',f);const r=await fetch('/api/voice/sample',{method:'POST',body:fd});const d=await r.json();if(!r.ok)throw Error(d.detail||'Could not clone the voice');ceoMsg.textContent='Cloned CEO voice is ready. It speaks every male line. Run the video now.';}catch(e){ceoMsg.textContent='CEO voice error: '+e.message;loadVoice();}});
document.addEventListener('change',e=>{if(e.target.closest('#langs')){const sel=[...document.querySelectorAll('#langs input:checked')].map(x=>x.value);try{localStorage.setItem('ov_langs',JSON.stringify(sel))}catch(err){}}if(e.target.id==='srcLang'){try{localStorage.setItem('ov_src',e.target.value)}catch(err){}}});
function showBar(on){if(bar)bar.hidden=!on;if(!on){clearInterval(barTimer);barTimer=null;if(barFill)barFill.style.width='0%'}}
function startBar(){const t0=performance.now();showBar(true);if(!barFill)return;barFill.style.width='0%';clearInterval(barTimer);barTimer=setInterval(()=>{const p=Math.min(95,(performance.now()-t0)/1000/LOAD_SECONDS*100);barFill.style.width=p.toFixed(0)+'%'},100)}
videoInput.addEventListener('change',()=>{const f=videoInput.files[0];filename.textContent=f?f.name:'';go.disabled=!f;download.hidden=true;playerCard.hidden=true;player.close();statusBox.textContent='';if(f)start()});
go.addEventListener('click',()=>start());
async function start(){const f=videoInput.files[0], selected=[...document.querySelectorAll('#langs input:checked')].map(x=>x.value);if(!f){statusBox.textContent='Choose a video first.';return}if(!selected.length){statusBox.textContent='Choose at least one language.';return}
  // If a job is running with an old language choice, stop it and start again with the new choice.
  if(busy){const old=jobId;runSeq++;if(old)fetch(`/api/cancel/${old}`,{method:'POST'}).catch(()=>{});}
  const myRun=++runSeq;busy=true;go.disabled=true;download.hidden=true;playerCard.hidden=true;player.close();statusBox.textContent='Uploading video…';startBar();try{const fd=new FormData();fd.append('video',f);let r=await fetch('/api/upload',{method:'POST',body:fd}),d=await r.json();if(!r.ok)throw Error(d.detail||'Upload failed');const id=d.job_id;if(myRun!==runSeq){fetch(`/api/cancel/${id}`,{method:'POST'}).catch(()=>{});return}jobId=id;statusBox.textContent=`Uploaded (${Math.round(d.duration_seconds)} seconds). Generating dubbing…`;const pf=new FormData();pf.append('languages',selected.join(','));pf.append('source',(document.getElementById('srcLang')||{value:'auto'}).value);r=await fetch(`/api/process/${id}`,{method:'POST',body:pf});d=await r.json();if(!r.ok)throw Error(d.detail||'Could not start processing');if(myRun!==runSeq){fetch(`/api/cancel/${id}`,{method:'POST'}).catch(()=>{});return}poll(myRun,id)}catch(e){if(myRun!==runSeq)return;statusBox.textContent='Error: '+e.message;busy=false;go.disabled=false;showBar(false)}}
async function poll(myRun,id){if(myRun!==runSeq)return;try{const r=await fetch(`/api/status/${id}`),d=await r.json();if(myRun!==runSeq)return;if(d.status!=='done'&&d.status!=='error')statusBox.textContent=d.progress||d.status;if(d.status==='done'){showBar(false);download.href=d.download;download.hidden=false;statusBox.textContent='Finished in '+d.elapsed_seconds+'s! Audio tracks: '+d.languages.join(', ')+(d.ceo_voice?(' (cloned CEO voice for '+d.voices.male+' male lines in '+d.ceo_voice+', female voice for '+d.voices.female+' female lines)'):(d.voices?(' ('+d.voices.male+' male lines, '+d.voices.female+' female lines; men get a male voice, women get a female voice)'):''))+'. Your MP4 is ready.';if(d.preview)player.open(d.preview,d.download);busy=false;go.disabled=false;return}if(d.status==='error'){showBar(false);statusBox.textContent='Processing error: '+d.error;busy=false;go.disabled=false;return}setTimeout(()=>poll(myRun,id),500)}catch(e){if(myRun!==runSeq)return;showBar(false);statusBox.textContent='Could not check job status: '+e.message;busy=false;go.disabled=false}}

/* ---- Preview player with an audio track menu (Vimeo-style) ---- */
const player=(()=>{
  const box=document.getElementById('pv'), vid=document.getElementById('pvVideo'), big=document.getElementById('pvBig');
  const playBtn=document.getElementById('pvPlay'), timeEl=document.getElementById('pvTime'), seek=document.getElementById('pvSeek');
  const muteBtn=document.getElementById('pvMute'), vol=document.getElementById('pvVol'), gear=document.getElementById('pvGear');
  const menu=document.getElementById('pvMenu'), back=document.getElementById('pvBack'), tracksEl=document.getElementById('pvTracks'), fullBtn=document.getElementById('pvFull'), dl=document.getElementById('pvDl');
  let audio=new Audio(), tracks=[], active=0, ready=false, muted=false;
  function setSubs(url){
    vid.querySelectorAll('track').forEach(t=>t.remove());
    if(!url)return;
    const el=document.createElement('track');
    el.kind='subtitles'; el.label='Subtitles'; el.srclang='und'; el.default=true; el.src=url;
    el.addEventListener('load',()=>{try{el.track.mode='showing'}catch(e){}});
    vid.appendChild(el);
    setTimeout(()=>{try{if(el.track)el.track.mode='showing'}catch(e){}},300);
  }

  function fmt(s){s=Math.max(0,Math.floor(s||0));return Math.floor(s/60)+':'+String(s%60).padStart(2,'0')}
  function setPlaying(p){playBtn.textContent=p?'❚❚':'▶';big.hidden=p}
  function renderTracks(){
    tracksEl.innerHTML=tracks.map((t,i)=>`<button class="pv-track ${i===active?'on':''}" data-i="${i}"><span>${t.name}</span><b>${i===active?'✓':''}</b></button>`).join('');
  }
  function selectTrack(i){
    if(i<0||i>=tracks.length)return;
    const wasPlaying=ready&&!vid.paused, t=vid.currentTime;
    active=i; audio.src=tracks[i].src; audio.volume=+vol.value; audio.muted=muted;
    audio.load();
    setSubs(tracks[i].subs);
    audio.addEventListener('loadedmetadata',()=>{try{audio.currentTime=Math.min(t,audio.duration||t)}catch(e){} if(wasPlaying)audio.play().catch(()=>{})},{once:true});
    renderTracks();
  }
  function open(preview,downloadUrl){
    tracks=preview.tracks||[]; active=0; ready=false; muted=false;
    if(downloadUrl){dl.href=downloadUrl;dl.hidden=false}else{dl.removeAttribute('href');dl.hidden=true}
    vol.value=1; muteBtn.textContent='🔊';
    vid.src=preview.video; vid.muted=true; vid.load();
    audio.pause(); audio.removeAttribute('src');
    if(tracks.length)selectTrack(0);
    playerCard.hidden=false; box.scrollIntoView({behavior:'smooth',block:'center'});
  }
  function close(){try{vid.pause();audio.pause();vid.removeAttribute('src');vid.load();audio.removeAttribute('src');}catch(e){} ready=false}
  function toggle(){if(!vid.src)return; if(vid.paused){audio.currentTime=vid.currentTime;vid.play().then(()=>audio.play()).catch(()=>{})}else{vid.pause();audio.pause()}}
  function seekTo(t){if(!vid.src)return; vid.currentTime=t; try{audio.currentTime=t}catch(e){}}
  vid.addEventListener('loadedmetadata',()=>{ready=true;seek.max=vid.duration||0;timeEl.textContent='0:00 / '+fmt(vid.duration)});
  vid.addEventListener('play',()=>{try{audio.currentTime=vid.currentTime}catch(e){} audio.play().catch(()=>{});setPlaying(true)});
  vid.addEventListener('pause',()=>{audio.pause();setPlaying(false)});
  vid.addEventListener('seeking',()=>{try{audio.currentTime=vid.currentTime}catch(e){}});
  vid.addEventListener('seeked',()=>{try{audio.currentTime=vid.currentTime}catch(e){}});
  vid.addEventListener('waiting',()=>{if(!audio.paused)audio.pause()});
  vid.addEventListener('playing',()=>{if(!vid.paused&&audio.paused){try{audio.currentTime=vid.currentTime}catch(e){} audio.play().catch(()=>{})}});
  vid.addEventListener('timeupdate',()=>{if(!seek.matches(':active'))seek.value=vid.currentTime;timeEl.textContent=fmt(vid.currentTime)+' / '+fmt(vid.duration);
    // keep the selected audio track in sync with the picture
    if(!audio.paused&&Math.abs(audio.currentTime-vid.currentTime)>0.25){try{audio.currentTime=vid.currentTime}catch(e){}}});
  vid.addEventListener('ended',()=>{audio.pause();setPlaying(false)});
  vid.addEventListener('click',toggle); big.addEventListener('click',toggle); playBtn.addEventListener('click',toggle);
  seek.addEventListener('input',()=>{if(ready)seekTo(+seek.value); timeEl.textContent=fmt(+seek.value)+' / '+fmt(vid.duration)});
  muteBtn.addEventListener('click',()=>{muted=!muted; audio.muted=muted; muteBtn.textContent=muted?'🔇':'🔊'});
  vol.addEventListener('input',()=>{audio.volume=+vol.value; if(+vol.value>0&&muted){muted=false;audio.muted=false;muteBtn.textContent='🔊'}});
  gear.addEventListener('click',e=>{e.stopPropagation();menu.hidden=!menu.hidden});
  back.addEventListener('click',()=>{menu.hidden=true});
  tracksEl.addEventListener('click',e=>{const b=e.target.closest('.pv-track');if(!b)return;selectTrack(+b.dataset.i);menu.hidden=true});
  document.addEventListener('click',e=>{if(!menu.hidden&&!menu.contains(e.target)&&e.target!==gear){menu.hidden=true}});
  fullBtn.addEventListener('click',()=>{if(document.fullscreenElement)document.exitFullscreen();else box.requestFullscreen&&box.requestFullscreen()});
  return {open,close};
})();
