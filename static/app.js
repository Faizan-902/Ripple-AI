const $ = selector => document.querySelector(selector);
const icons={
 chat:'M21 11a9 9 0 0 1-12 8.5L3 21l1.5-5A9 9 0 1 1 21 11ZM8 10h8M8 14h5',
 book:'M12 6Q8 3 2 5v15q6-2 10 1 4-3 10-1V5Q16 3 12 6v15',
 image:'M3 3h18v18H3zM3 17l6-6 4 4 3-3 5 5M16 7a1.4 1.4 0 1 0 .01 0',
 file:'M5 2h9l5 5v15H5zM14 2v6h5M9 12h6m-6 4h5',
 upload:'M12 16V3m-5 5 5-5 5 5M4 14v6h16v-6',
 up:'M12 20V4m-7 7 7-7 7 7',plus:'M12 4v16M4 12h16',
 moon:'M21 14A9 9 0 0 1 10 3 9 9 0 1 0 21 14Z',
 help:'M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0M9 9a3 3 0 1 1 4 3q-1 0-1 2m0 3h.01',
 down:'M5 12h14m-6-6 6 6-6 6',close:'M5 5l14 14M19 5 5 19',
 expand:'M9 4H4v5M15 4h5v5M4 15v5h5m6 0h5v-5',
 clip:'M20 11 11 20a6 6 0 0 1-8-8l10-10a4 4 0 0 1 6 6L9 18a2 2 0 0 1-3-3l9-9',
 arrow:'M5 19 19 5M6 5h13v13'
};
function icon(node,key){
 const path=key==='logo'?Array.from({length:6},(_,i)=>'<ellipse cx="12" cy="12" rx="10" ry="4.6" transform="rotate('+i*30+' 12 12)"/>').join(''):'<path d="'+icons[key]+'"/>';
 node.insertAdjacentHTML('afterbegin','<svg aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="'+(key==='logo'?.95:1.8)+'" stroke-linecap="round" stroke-linejoin="round">'+path+'</svg>');
}
document.querySelectorAll('[data-i]').forEach(el=>icon(el,el.dataset.i));
for(let n=0;n<26;n++){
 let d='';
 for(let x=0;x<=400;x+=2){
  const y=50+Math.sin(x/41+n*.094)*Math.cos(x/113-1.5)*42;
  d+=(x?'L':'M')+x+' '+y;
 }
 $('#wave').insertAdjacentHTML('beforeend','<path d="'+d+'" fill="none" stroke="white" opacity="'+(.2+n*.025)+'" stroke-width=".85"/>');
}
function add(parent, tag, text) {
  const el = document.createElement(tag);
  el.textContent = text;
  parent.append(el);
  return el;
}
const chapters = new Map();
let active, queued, busy = false, timer;
const sessionKey='ripple.uploads.v3';
function remember(){
  try{
    sessionStorage.setItem(sessionKey,JSON.stringify({
      active:active.topicId,
      files:Array.from(chapters.values(),c=>({topicId:c.topicId,name:c.name}))
    }));
  }catch{/* Storage may be disabled in private browsing. */}
}
async function restore(){
  let saved;
  try{ saved=JSON.parse(sessionStorage.getItem(sessionKey)); }catch{}
  if(!saved?.files?.length)return lock(false);
  lock(true,'Opening your chapters…');
  try{
    const files=await Promise.all(saved.files.map(async file=>{
      const res=await fetch('/chapters/'+encodeURIComponent(file.topicId));
      if(res.status===404)return null;
      if(!res.ok)throw Error('Unable to restore your chapters. Upload the PDF again.');
      return {...await res.json(),name:file.name,history:[]};
    }));
    for(const c of files)if(c)chapters.set(c.topicId,c);
    const target=chapters.get(saved.active);
    if(target){select(target);lock(false);return;}
    lock(false,'Your previous PDF is unavailable. Please upload it again.',true);
  }catch(e){report(e);}
}
const input = $('textarea');
const mobile = () => matchMedia('(max-width:720px)').matches;
function sync(){
  input.style.height='auto';
  input.style.height=Math.min(input.scrollHeight||35,106)+'px';
  $('#details').disabled=!active||busy;
  input.disabled=!active||busy;
  $('form button[type=submit]').disabled=input.disabled||!input.value.trim();
  $('#reset').disabled=busy||!active;
}
function lock(value,message='',error=false){
  $('#status').classList.toggle('error',error);

  clearInterval(timer);
  const start=Date.now();
  if(value)timer=setInterval(()=>{
    $('#status').textContent=(queued?'PDF queued. ': '')+message+' · '+Math.floor((Date.now()-start)/1000)+'s';
  },1000);
  busy=value;
  document.body.classList.toggle('busy',busy);
  $('#state').classList.toggle('wait',busy||!active);
  $('#state').textContent=busy?(message.startsWith('Searching')?'Searching':'Processing'):active?'Ready':'Unavailable';
  if(!active){
    $('#welcome h2').textContent=busy?'Opening your PDF…':'Upload a PDF to get started';
    $('#intro').textContent=busy?'Preparing the text for questions.':'Drop a PDF anywhere or choose a file from your device.';
    $('#start').disabled=busy;
  }
  $('#status').textContent=message;
  document.querySelectorAll('#list button,#ideas button,#menu').forEach(b=>b.disabled=value);
  sync();
  if(!busy&&queued){
    const files=queued;queued=null;
    queueMicrotask(()=>receive(files));
  }
}
async function request(path,body){
  const res=await fetch(path,{method:'POST',body,signal:AbortSignal.timeout(path==='/chat'?200000:600000),headers:typeof body==='string'?{'Content-Type':'application/json'}:{}});
  const json=await res.json().catch(()=>{throw Error('Server error. Restart Ripple with Start.command and retry.');});
  if(!res.ok)throw Error(typeof json.detail==='string'?json.detail:'Check the file or question.');
  return json;
}
function select(chapter){
  if(active)active.draft=input.value;
  active=chapter;
  document.body.classList.remove('empty');
  $('#welcome h2').textContent='What would you like to learn?';
  remember();
  view("Chat");
  $('#current').textContent=chapter.name;
  $('#stats').textContent=chapter.pages+(chapter.pages===1?' page':' pages')+'  ·  '+chapter.chunks+(chapter.chunks===1?' passage':' passages');
  $('#count').textContent=chapters.size;
  $('#list').replaceChildren();
  for(const c of chapters.values()){
    const button=add($('#list'),'button','');
    icon(button,'file');
    const label=add(button,'span',c.name);
    add(label,'small',c.pages+(c.pages===1?' page':' pages'));
    if(c===chapter){button.className='active';button.setAttribute('aria-current','true');}
    button.title=c.name+'.pdf';
    button.onclick=()=>select(c);
  }
  $('#intro').textContent='Ask about '+chapter.name+' to see answers with page references.';
  $('#ideas').replaceChildren();
  for(const q of ['What is this PDF about?']){
    const idea=add($('#ideas'),'button',q);icon(idea,'arrow');idea.onclick=()=>ask(q);
  }
  $('#messages').replaceChildren(...chapter.history);
  $('#welcome').hidden=!!chapter.history.length;
  input.value=chapter.draft||'';
  sync();
  input.placeholder='Ask about '+chapter.name+'…';
  $('#status').textContent='';
  bottom();
}
function bottom(){ $('#scroll').scrollTop=$('#scroll').scrollHeight; }
function report(e){
  lock(false,e.name==='TimeoutError'?'Processing timed out. Retry with a shorter chapter or restart Ollama.':e instanceof TypeError?'Cannot reach Ripple. Open Start.command and reload the page.':e.message,true);
}
function receive(files){
  view("Chat");
  if(busy){if(queued){$('#status').textContent='A PDF is already queued. Wait until it opens.';return;}queued=Array.from(files);$('#status').textContent='Your PDF will open after the current request.';return;}
  const file=files[0];
  if(files.length!==1)return lock(false,'Choose one PDF at a time.',true);
  if(!/\.pdf$/i.test(file.name)&&file.type!=='application/pdf')return lock(false,'Choose a PDF file.',true);
  if(!file.size||file.size>20*1024*1024)return lock(false,'Choose a nonempty PDF up to 20 MB.',true);
  upload(file);
}
async function upload(file,ocr=false){
  if(busy)return;

  const data=new FormData();
  data.append('file',file);
  if(ocr)data.append('ocr','true');
  lock(true,'Indexing text and figures in '+file.name+'…');
  try{
    const c=await request('/upload',data);
    c.name=file.name.replace(/\.pdf$/i,'');
    const existing=chapters.get(c.topicId);
    c.history=existing?.history||[];
    c.draft=existing===active?input.value:existing?.draft;

    chapters.set(c.topicId,c);
    select(c);
    lock(false,file.name+' is ready · '+c.pages+(c.pages===1?' page':' pages')+' · '+c.chunks+(c.chunks===1?' passage':' passages')+' · '+c.images+' figures'+(c.ocrPages?' · Scanned text recognized':'')+(existing?' · Reused existing index':''));
    if(file&&!mobile())input.focus({preventScroll:true});
  }catch(e){
    report(e);
    if(!ocr && e.message.startsWith('No readable text') && !queued){
      const retry=add($('#status'),'button','Read scan with English OCR');
      retry.type='button';
      retry.onclick=()=>upload(file,true);
    }
  }
}
async function ask(question){
  question=question.trim();
  if(!question||busy||!active)return;
  $('#status').textContent='';
  const refocus=document.activeElement===input;
  input.value='';
  $('#welcome').hidden=true;
  const row=add($('#messages'),'div','');
  active.history.push(row);
  add(row,'div',question).className='question';
  lock(true,'Searching the chapter and checking the answer…');
  bottom();
  try{
    const r=await request('/chat',JSON.stringify({topicId:active.topicId,question,previousQuote:active.history.at(-2)?.result?.quote?.slice(0,500)||''}));
    const labels={out_of_scope:'Outside this PDF',instruction_override:'Request declined',insufficient_evidence:'Insufficient evidence'};
    icon(add(row,'h4',labels[r.reason]||'Ripple'),'logo');
    add(row,'div',r.answer).className='answer';
    if(r.image){row.className='illustrated';figure(row,r.image);}
    else if(r.grounded)add(row,'small','No matching diagram for this answer.');
    for(const s of r.sources){
      const details=add(row,'details','');
      add(details,'summary','Source · Page '+s.page+(s.section?' · '+s.section:'')+(s.ocr?' · OCR':''));
      const i=s.text.toLowerCase().indexOf(r.quote.toLowerCase());
      details.append(s.text.slice(0,i));
      add(details,'mark',s.text.slice(i,i+r.quote.length));
      details.append(s.text.slice(i+r.quote.length));
    }
    row.result=r;
    lock(false);
    if(mode!=='Chat'){view(mode);return;}
    if((refocus||document.activeElement===document.body)&&!mobile())input.focus({preventScroll:true});
    $('#scroll').scrollTop+=row.getBoundingClientRect().top-$('#scroll').getBoundingClientRect().top-16;
  }catch(e){active.history.pop();row.remove();input.value=question;
    $('#welcome').hidden=!!active.history.length;report(e);}
}
$('form').onsubmit=e=>{e.preventDefault();ask(input.value);};
input.onkeydown=e=>{if(e.key==='Enter'&&!e.shiftKey&&!e.isComposing){e.preventDefault();ask(input.value);}};

input.oninput=sync;
$('#start').onclick=$('#attach').onclick=$('#upload').onclick=$('#browse').onclick=()=>$('#file').click();
$('#file').onchange=e=>{if(e.target.files.length)receive(e.target.files);e.target.value='';};
$('#reset').onclick=()=>{active.history=[];input.value='';select(active);input.focus();};
let depth=0;
function hideDrop(){depth=0;$('#drop').hidden=true;}
for(const type of ['dragenter','dragover','dragleave','drop']){
  window.addEventListener(type,e=>{
    if(!Array.from(e.dataTransfer.types).includes('Files')&&!depth)return;
    e.preventDefault();
    if(type==='dragenter')depth++;
    if(type==='dragleave'){if(--depth<=0)hideDrop();return;}
    if(type==='drop'){hideDrop();receive(e.dataTransfer.files);return;}
    e.dataTransfer.dropEffect='copy';
    $('#drop').hidden=false;
  });
}
window.addEventListener('dragend',hideDrop);
window.addEventListener('blur',hideDrop);
const dialog=$('dialog'),content=$('#content');
function modal(title){
 $('#heading').textContent=title;
 content.replaceChildren();
 dialog.showModal();
}
$('dialog button').onclick=()=>dialog.close();
function figure(parent,item){
 const card=add(parent,'figure','');
 const btn=add(card,'button','');
 btn.setAttribute('aria-label','Enlarge '+item.title);
 const img=add(btn,'img','');
 img.alt=item.description;
 img.loading='lazy';img.src=item.url;
 icon(add(card,'figcaption','Page '+item.page+' · '+item.title),'expand');
 btn.onclick=()=>{modal(item.title);content.append(img.cloneNode());};
 img.onerror=()=>{btn.replaceWith('Diagram unavailable');};
}
let mode='Chat', revision=0;
async function view(name){
 mode=name;
 const version=++revision;
 const chat=name==='Chat',other=$('#other');
 $('#scroll').hidden=!chat;$('#bottom').hidden=!chat||!active;
 other.hidden=chat;
 $('#home').classList.toggle('active',chat);
 $('#gallery').classList.toggle('active',name==='Diagrams');
 document.querySelectorAll('[data-view]').forEach(el=>el.setAttribute('aria-pressed',el.dataset.view===name));
 $('#viewTitle').textContent=chat?'Conversation':name;
 icon($('#viewTitle'),chat?'chat':name==='Sources'?'book':'image');
 if(chat)return;
 other.replaceChildren();
 other.scrollTop=0;
 if(!active){add(other,'p',busy?'Preparing your chapter…':'Upload a chapter first.');return;}
 if(name==='Sources'){
  for(const row of active.history){
   if(!row.result?.sources.length)continue;
   add(other,'h4',row.querySelector('.question').textContent);
   row.querySelectorAll('details').forEach(detail=>{
    const copy=detail.cloneNode(true);copy.open=true;other.append(copy);
   });
  }
  if(!other.children.length)add(other,'p','Cited passages will appear here after the tutor finds an answer in your chapter.');
  return;
 }
 add(other,'p','Loading chapter diagrams…');
 try{
  const response=await fetch('/images/'+active.topicId);
  if(!response.ok)throw Error();
  const images=await response.json();
  if(version!==revision)return;
  other.replaceChildren();
  if(!images.length){add(other,'p','No separate figures were detected. You can still ask questions and check cited passages.');return;}
  const grid=add(other,'div','');grid.className='gallery';
  images.forEach(item=>figure(grid,item));
 }catch{
  if(version!==revision)return;
  other.textContent='Could not load diagrams. ';
  add(other,'button','Try again').onclick=()=>view(name);
 }
}
document.querySelectorAll('[data-view]').forEach(el=>el.onclick=()=>view(el.dataset.view));
$('#home').onclick=()=>{view('Chat');input.focus();};
$('#gallery').onclick=()=>view('Diagrams');
$('#menu').onclick=$('#details').onclick=()=>{
 modal('Chapters');
 for(const chapter of chapters.values()){
  const btn=add(content,'button',chapter.name+' · '+chapter.pages+' pages · '+chapter.chunks+' passages');
  icon(btn,'file');
  btn.onclick=()=>{dialog.close();select(chapter);input.focus();};
 }
 add(content,'p','Drop a PDF anywhere or choose a file up to 20 MB and 100 pages.');
 add(content,'button','Upload PDF').onclick=()=>{dialog.close();$('#file').click();};
};
$('#help').onclick=()=>{
 modal('Using Ripple');
 for(const line of ['Choose a chapter from the book menu or drop a PDF anywhere. For image-only PDFs, retry with English OCR when prompted.','Press Enter to ask and Shift + Enter for a new line. Follow-ups can use the previous cited passage.','Open a source to check the highlighted text. Matching diagrams appear when available.','New chat clears the current conversation. Reloading clears chats but keeps the chapter list in this tab. Indexed text stays on this computer.'])add(content,'p',line);
};
for(const [id,key] of [['theme','dark'],['expand','focus']]){
 $('#'+id).onclick=e=>e.currentTarget.setAttribute('aria-pressed',document.body.classList.toggle(key));
}
const compact=matchMedia('(max-width:800px), (max-height:520px)');
compact.onchange=()=>{document.body.classList.remove('focus');$('#expand').setAttribute('aria-pressed','false');};
$('#reset').setAttribute('aria-label','New chat');
$('#browse').setAttribute('aria-label','Upload PDF');
view('Chat');
restore();
