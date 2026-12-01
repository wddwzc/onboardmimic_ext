(()=>{
 const $=id=>document.getElementById(id),held=new Map(),client=crypto.randomUUID?crypto.randomUUID():Math.random().toString(36).slice(2);
 let seq=0,token='',state={},ready=false,last=0,busy=false,commandBusy=false,speedEdited=false,tab='planner';
 const dirs=[...document.querySelectorAll('[data-move],[data-turn]')];
 const keys={w:{move:'forward'},arrowup:{move:'forward'},s:{move:'backward'},arrowdown:{move:'backward'},a:{move:'left'},arrowleft:{move:'left'},d:{move:'right'},arrowright:{move:'right'},q:{turn:'left'},e:{turn:'right'}};
 const labels={stopped:'尚未启动',loading:'加载控制器',preparing:'准备姿态中',prepared:'姿态已就绪',starting_policy:'正在接管',active:'控制器已运行',error:'控制器异常'};
 async function post(path,data,timeout=5000){if(!token){const r=await fetch('/api/session',{cache:'no-store'});if(!r.ok)throw Error('无法获取会话');token=(await r.json()).token}const r=await fetch(path,{method:'POST',headers:{'Content-Type':'application/json','X-Control-Token':token},body:JSON.stringify(data),signal:AbortSignal.timeout(timeout)});const x=await r.json();if(!r.ok){if(r.status===403)token='';throw Error(x.error||'请求未确认')}return x}
 function paintHeld(){dirs.forEach(b=>b.classList.toggle('active',[...held.values()].some(x=>b.dataset.move?x.move===b.dataset.move:x.turn===b.dataset.turn)))}
 async function send(stop=false){if(!stop&&(!ready||!held.size||busy))return;const data={client,seq:++seq};if(stop)data.stop=true;else{const speed=Number($('speed').value);if(!$('speed').value||!Number.isFinite(speed)||speed<0||speed>Number($('speed').max)){release();$('message').textContent='目标速度超出控制器范围';return}data.speed=speed;for(const v of held.values())Object.assign(data,v)}if(!stop)busy=true;try{await post('/api/control',data);$('message').textContent=stop?'已请求停止运动':'Planner 控制中'}catch(e){held.clear();paintHeld();$('message').textContent=e.message}finally{if(!stop)busy=false}}
 function release(){document.querySelectorAll('[data-stick]').forEach(p=>{p._pointer=null;p.querySelector('.knob').style.transform=''});const had=held.size;held.clear();paintHeld();if(had)send(true)}
 function begin(id,v){if(!ready||tab!=='planner'||commandBusy)return;held.set(id,v);paintHeld();send()}
 function end(id){if(!held.delete(id))return;paintHeld();if(held.size)send();else send(true)}
 dirs.forEach(b=>{b.onpointerdown=e=>{if(e.pointerType!=='mouse'||e.button!==0)return;e.preventDefault();b.setPointerCapture(e.pointerId);begin('p'+e.pointerId,b.dataset.move?{move:b.dataset.move}:{turn:b.dataset.turn})};for(const event of ['pointerup','pointercancel','lostpointercapture'])b.addEventListener(event,e=>end('p'+e.pointerId))});

 document.querySelectorAll('[data-stick]').forEach(p=>{
  const id='stick-'+p.dataset.stick;
  function update(e){if(p._pointer!==e.pointerId)return;const r=p.getBoundingClientRect(),x=e.clientX-r.left-r.width/2,y=e.clientY-r.top-r.height/2,limit=r.width*.3,len=Math.hypot(x,y),scale=len>limit?limit/len:1;p.querySelector('.knob').style.transform=`translate(${x*scale}px,${y*scale}px)`;if(len<r.width*.12){end(id);return}const value=p.dataset.stick==='turn'?(Math.abs(x)<r.width*.12?null:{turn:x<0?'left':'right'}):{move:Math.abs(x)>Math.abs(y)?(x<0?'left':'right'):(y<0?'forward':'backward')};if(value)begin(id,value);else end(id)}
  p.onpointerdown=e=>{if(!ready||commandBusy||p._pointer!=null)return;e.preventDefault();p._pointer=e.pointerId;p.setPointerCapture(e.pointerId);update(e)};
  p.onpointermove=e=>{if(p._pointer===e.pointerId){e.preventDefault();update(e)}};
  for(const name of ['pointerup','pointercancel','lostpointercapture'])p.addEventListener(name,e=>{if(p._pointer!==e.pointerId)return;p._pointer=null;p.querySelector('.knob').style.transform='';end(id)});
  p.oncontextmenu=e=>e.preventDefault();
 });
 function fillRateRows(body,rows,kind){if(!body)return;body.replaceChildren();const columns=kind==='send'?3:2;if(!rows||!rows.length){const tr=document.createElement('tr'),td=document.createElement('td');td.colSpan=columns;td.textContent='—';tr.appendChild(td);body.appendChild(tr);return}for(const row of rows){const tr=document.createElement('tr');const cells=kind==='send'?[row.topic,row.zmq_hz,row.udp_hz]:[row.topic,row.hz];for(const value of cells){const td=document.createElement('td');td.textContent=value==null||value===''?'—':String(value);tr.appendChild(td)}body.appendChild(tr)}}
 // Display-only thresholds (°C), not the motor or SoC protection limits.
 const JOINT_WARM=60,JOINT_HOT=75,SOC_WARM=70,SOC_HOT=85;
 const level=(v,warm,hot)=>v==null?'none':v>=hot?'hot':v>=warm?'warm':'ok';
 const thermalJoints=(()=>{
  const leg=[['髋P','髋 pitch',327,322],['髋R','髋 roll',343,322],['髋Y','髋 yaw',335,337],['膝','膝',330,440],['踝P','踝 pitch',321,540],['踝R','踝 roll',337,540]];
  const arm=[['肩P','肩 pitch',277,106],['肩R','肩 roll',293,106],['肩Y','肩 yaw',281,140],['肘','肘',265,215],['腕R','腕 roll',260,258],['腕P','腕 pitch',249,300],['腕Y','腕 yaw',263,300]];
  const list=[];
  for(const [side,sign,legBase,armBase] of [['L',1,0,15],['R',-1,6,22]]){
   const mx=x=>sign>0?x:720-x,lx=sign>0?205:515,anchor=sign>0?'end':'start',name=side==='L'?'左':'右';
   leg.forEach(([s,f,x,y],i)=>list.push({index:legBase+i,short:side+' '+s,full:name+f,x:mx(x),y,lx,ly:350+i*44,anchor}));
   arm.forEach(([s,f,x,y],i)=>list.push({index:armBase+i,short:side+' '+s,full:name+f,x:mx(x),y,lx,ly:70+i*30,anchor}));
  }
  [['腰Y','腰 yaw'],['腰R','腰 roll'],['腰P','腰 pitch']].forEach(([s,f],i)=>list.push({index:12+i,short:s,full:f,x:338,y:222+i*22,lx:350,ly:222+i*22,anchor:'start'}));
  return list;
 })();
 function buildThermal(){
  const ns='http://www.w3.org/2000/svg',root=$('thermal-joints'),make=(tag,attrs)=>{const el=document.createElementNS(ns,tag);for(const k in attrs)el.setAttribute(k,attrs[k]);return el};
  for(const j of thermalJoints){
   const g=make('g',{class:'joint none'});
   if(j.lx!==j.x+12)g.appendChild(make('line',{x1:j.lx+(j.anchor==='end'?4:-4),y1:j.ly-4,x2:j.x,y2:j.y}));
   j.dot=make('circle',{cx:j.x,cy:j.y,r:6});j.label=make('text',{x:j.lx,y:j.ly,'text-anchor':j.anchor});j.title=make('title',{});
   g.append(j.dot,j.label,j.title);root.appendChild(g);j.group=g;
  }
 }
 function renderThermal(s){
  if(!$('thermal'))return;
  if(!thermalJoints[0].group)buildThermal();
  const t=s.telemetry||{},temps=t.fresh&&t.valid&&Array.isArray(t.motor_temperature)?t.motor_temperature:null;
  let hottest=null;
  for(const j of thermalJoints){
   const pair=(temps&&Array.isArray(temps[j.index])?temps[j.index]:[]).filter(v=>Number.isFinite(v)),value=pair.length?Math.max(...pair):null;
   j.group.setAttribute('class','joint '+level(value,JOINT_WARM,JOINT_HOT));
   j.label.textContent=j.short+' '+(value==null?'—':Math.round(value)+'°');
   j.title.textContent=j.full+' ('+j.index+')：'+(pair.length?pair.join(' / ')+' °C':'无数据');
   if(value!=null&&(!hottest||value>hottest.value))hottest={value,name:j.full};
  }
  $('thermal-joint-state').textContent=hottest?'实时 · 最高 '+Math.round(hottest.value)+'°C（'+hottest.name+'）':'等待关节反馈';
  $('thermal-joint-state').className=hottest?level(hottest.value,JOINT_WARM,JOINT_HOT):'none';
  const zones=Array.isArray(s.soc_temperature)?s.soc_temperature.filter(z=>z&&Number.isFinite(z.celsius)):[],body=$('soc-temps');
  body.replaceChildren(...zones.map(z=>{const tr=document.createElement('tr'),name=document.createElement('td'),value=document.createElement('td');name.textContent=z.name;value.textContent=z.celsius.toFixed(1);tr.className=level(z.celsius,SOC_WARM,SOC_HOT);tr.append(name,value);return tr}));
  if(!zones.length){const tr=document.createElement('tr'),td=document.createElement('td');td.colSpan=2;td.textContent='—';tr.appendChild(td);body.appendChild(tr)}
  const top=zones.reduce((a,z)=>!a||z.celsius>a.celsius?z:a,null);
  $('soc-max').textContent=top?'最高 '+top.celsius.toFixed(1)+'°C · '+top.name:'—';
  $('soc-max').className='soc-max '+(top?level(top.celsius,SOC_WARM,SOC_HOT):'none');
 }
 function render(s){document.body.dataset.controllerState=s.state||"unavailable";window.onboardMimicPlatform.update(s);state=s;last=Date.now();const t=s.telemetry||{};ready=s.capabilities?.includes('planner')&&s.planner_control_allowed&&s.state==='active'&&s.input_mode==='planner'&&!s.mode_switch_pending&&t.fresh&&t.valid&&!t.faults?.length;if(!ready)release();dirs.forEach(b=>b.disabled=!ready||commandBusy);document.querySelectorAll('[data-stick]').forEach(p=>p.setAttribute('aria-disabled',String(!ready||commandBusy)));$('speed').disabled=!ready||held.size>0||commandBusy;if(Number.isFinite(s.max_speed))$('speed').max=s.max_speed;for(const mode of ['planner','pose','infer'])$(mode+'-tab').hidden=!s.capabilities?.includes(mode);if(!speedEdited&&Number.isFinite(s.default_speed))$('speed').value=s.default_speed;
 const modeLabel=s.input_mode==='pose'?'PICO Pose':s.input_mode==='infer'?'Infer':'Planner';
 $('connection').textContent=(s.robot||'—')+' / '+(s.backend_label||'—')+' · '+(t.fresh&&t.valid?'状态反馈正常':'等待有效反馈');$('mode-state').textContent=(labels[s.state]||'连接未就绪')+(s.state==='active'?' · '+(s.mode_switch_pending?'切换中':modeLabel):'');
 const cameraOn=!!s.camera_relay_running;$('start-camera').textContent=cameraOn?'数据桥关闭':'数据桥启动';$('start-camera').classList.toggle('danger',cameraOn);$('start-camera').disabled=commandBusy;$('camera-type').disabled=commandBusy||cameraOn;if(cameraOn&&(s.camera_relay_type==='realsense'||s.camera_relay_type==='stereo'||s.camera_relay_type==='stereo_left'))$('camera-type').value=s.camera_relay_type;
 const rates=s.bridge_rates||{};fillRateRows($('bridge-send'),rates.send,'send');fillRateRows($('bridge-recv'),rates.receive,'receive');
 $('connect').disabled=commandBusy||!s.setup_available;$('disconnect').disabled=commandBusy||!s.disconnect_available;$('prepare').disabled=commandBusy||!s.prepare_available;$('start').disabled=commandBusy||!s.pose_ready;
 const boot=$('boot-pose');if(boot&&document.activeElement!==boot&&(s.boot_pose==='stand'||s.boot_pose==='squat'))boot.value=s.boot_pose;if(boot)boot.disabled=commandBusy||s.boot_pose_editable===false;
 const low=$('low-torque');if(low){low.disabled=commandBusy||!s.maintenance_low_enabled;low.textContent=s.maintenance_low_label||'低扭站立'}
 const squat=$('squat');if(squat)squat.disabled=commandBusy||!s.maintenance_squat_enabled;
 const relax=$('relax');if(relax)relax.disabled=commandBusy||!s.maintenance_relax_enabled;
 const hint=$('maint-hint');if(hint)hint.textContent=s.maintenance_hint||'';
 $('workspace').hidden=s.state!=='active';$('waiting').hidden=s.state==='active';$('select-planner').disabled=commandBusy||s.state!=='active'||s.mode_switch_pending||s.input_mode==='planner';$('select-pose').disabled=commandBusy||!s.input_mode_switch_available||!s.pose_input_ready||!s.stationary||s.input_mode==='pose';$('pose-stop').disabled=s.state!=='active'||s.input_mode!=='pose';
 const tokenHz=Number(s.token_hz);const hzText='Token '+(Number.isFinite(tokenHz)?tokenHz.toFixed(1):'0.0')+' Hz';if($('token-rate'))$('token-rate').textContent=hzText;$('select-infer').disabled=commandBusy||!s.infer_enter_available;const frozen=!!s.infer_frozen;$('start-infer').textContent=frozen?'继续执行':'开始执行';$('start-infer').disabled=commandBusy||s.input_mode!=='infer'||s.mode_switch_pending||(s.infer_executing?!frozen:!s.infer_settled)||!(tokenHz>=20);$('pause-infer').disabled=commandBusy||s.input_mode!=='infer'||!s.infer_executing||frozen;$('reset-infer').disabled=commandBusy||s.input_mode!=='infer'||!s.infer_executing;$('infer-back').disabled=commandBusy||s.state!=='active'||s.mode_switch_pending||s.input_mode!=='infer';
 $('pico-state').textContent=!s.pose_adapter_ready?'PICO 未启用。按安装说明配置可选接收器后使用。':s.pose_input_ready?'追踪数据就绪 · '+(s.stationary?'可切入 Pose':'先停止并等待站稳'):(s.pose_input_detail||'等待 PICO 全身数据');if(s.setup_error||s.workflow_error||s.mode_switch_error||s.setup_message)$('message').textContent=s.setup_error||s.workflow_error||s.mode_switch_error||s.setup_message;
 renderThermal(s);
 }
 async function command(action,extra={}){if(commandBusy&&action!=='estop')return;release();commandBusy=true;render(state);$('message').textContent='请求处理中…';try{const timeout=['start_camera','stop_camera','estop','disconnect_services','prepare_pose'].includes(action)?20000:5000;const s=await post('/api/controller',{action,...extra},timeout);render(s);$('message').textContent=action==='estop'?'已终止控制器并断开服务':action==='disconnect_services'?'已断开服务，桥接不再发送电机指令':'请求已发送，请观察状态与现场机器人'}catch(e){$('message').textContent='操作未确认：'+e.message}finally{commandBusy=false;render(state)}}
 $('start-camera').onclick=()=>state.camera_relay_running?command('stop_camera'):command('start_camera',{camera:$('camera-type').value});
 if($('boot-pose'))$('boot-pose').onchange=()=>command('set_boot_pose',{boot_pose:$('boot-pose').value});
 function sendMaintenance(action){if(action===4&&!confirm(window.onboardMimicI18n.t('放松会在 2 秒内把刚度降到 0，需要外部支撑。确认放松？')))return;command('maintenance',{maintenance_action:action,low_torque:action===1?1:0})}
 if($('low-torque'))$('low-torque').onclick=()=>sendMaintenance(state.maintenance_low_action||1);
 if($('squat'))$('squat').onclick=()=>sendMaintenance(state.maintenance_squat_action||3);
 if($('relax'))$('relax').onclick=()=>sendMaintenance(4);
 $('connect').onclick=()=>command('connect_services');$('disconnect').onclick=()=>{if(confirm(window.onboardMimicI18n.t('断开服务会停止桥接，之后不再发送电机指令（桥接最后发出的是阻尼指令）。请先可靠支撑机器人。确认断开？')))command('disconnect_services')};$('prepare').onclick=()=>command('prepare_pose');$('start').onclick=()=>command('start_policy');$('estop').onclick=()=>command('estop');$('stop').onclick=$('pose-stop').onclick=()=>{release();send(true)};
 $('select-planner').onclick=()=>command('select_input_mode',{input_mode:'planner'});$('select-pose').onclick=()=>{if(confirm(window.onboardMimicI18n.t('请确认机器人已站稳，操作者已与机器人姿态和朝向对齐，再进入全身遥操。')))command('select_input_mode',{input_mode:'pose'})};
 $('select-infer').onclick=()=>command('select_input_mode',{input_mode:'infer'});$('start-infer').onclick=()=>command('start_infer');$('pause-infer').onclick=()=>command('pause_infer');$('reset-infer').onclick=()=>command('reset_infer');$('infer-back').onclick=()=>command('select_input_mode',{input_mode:'planner'});
 for(const name of ['planner','pose','infer'])$(name+'-tab').onclick=()=>{release();tab=name;for(const n of ['planner','pose','infer']){$(n+'-tab').setAttribute('aria-selected',String(n===name));$(n+'-panel').hidden=n!==name}};
 $('speed').addEventListener('input',()=>{speedEdited=true;release()});
 document.addEventListener('keydown',e=>{if(/INPUT|TEXTAREA|SELECT/.test(e.target.tagName))return;const k=e.key.toLowerCase();if(k===' '||k==='escape'){e.preventDefault();held.clear();paintHeld();send(true)}else if(keys[k]){e.preventDefault();if(!e.repeat)begin(k,keys[k])}});document.addEventListener('keyup',e=>end(e.key.toLowerCase()));
 window.addEventListener('blur',release);window.addEventListener('pagehide',release);document.addEventListener('visibilitychange',()=>{if(document.hidden)release()});
 async function poll(){try{const r=await fetch('/api/controller',{cache:'no-store',signal:AbortSignal.timeout(2000)});if(!r.ok)throw Error();render(await r.json())}catch{ready=false;release();render({});$('message').textContent='连接中断，等待恢复；不会自动启动控制器'}setTimeout(poll,500)}
 setInterval(()=>{if(Date.now()-last>1500){ready=false;release();dirs.forEach(b=>b.disabled=true)}send()},150);poll();
})();
