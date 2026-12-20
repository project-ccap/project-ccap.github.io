const CGI='http://langprod.cogsci.illinois.edu/cgi-bin/webfit.cgi'
const codes=['correct','semantic','formal','mixed','unrelated','nonword']
function numeric(value,label,max=1e6,min=0,integer=false){
 let t=String(value).normalize('NFKC').trim(),x=Number(t)
 if(!/^(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?$/i.test(t)||x<min||x>max||!Number.isFinite(x)||(integer&&!Number.isInteger(x))||(x>0&&x<1e-12))throw Error(label+' は '+min+'～'+max+' の'+(integer?'整数':'数値')+'で指定してください。')
 return x
}
function normalize(data){
 const n=numeric(data.n,'N',999999,1,true),unit=data.unit
 if(!['count','ratio','percent'].includes(unit)||data.values.length!==6)throw Error('入力単位または列数を確認してください。')
 const scale=unit==='count'?n:unit==='ratio'?1:100
 const values=data.values.map((v,i)=>numeric(unit==='percent'?String(v).normalize('NFKC').trim().replace(/%$/,''):v,['正答','意味性錯語','語形性錯語','混合性錯語','無関連性錯語','非語'][i],scale,0,unit==='count'))
 const total=values.reduce((a,b)=>a+b,0)
 if(!total||total>scale*(unit==='count'?1:1.03)+1e-12)throw Error('6分類の合計・単位・N を確認してください。')
 return {n,values,total,ratios:values.map(x=>x/total),adjusted:Math.abs(total-scale)>1e-9}
}
function payload(d){
 if(!['10','20','30'].includes(d.mix))throw Error('混合機会が不正です。')
 const mweights={'10':'91','20':'82','30':'73'}[d.mix]
 if(d.run===true){
 const val=(k,m)=>numeric(d[k],k,m),int=(k,m,l=1)=>numeric(d[k],k,m,l,true)
 return {LESION:'SF','WEIGHT-S':val('s',.1),'WEIGHT-F':val('p',.1),DECAYSF:val('decay',1),TRIALS:int('trials',10000),STEPS:int('steps',32),INOISE:val('inoise',1),ANOISE:val('anoise',1),STRENGTH:val('strength',100),JOLT:val('jolt',1000),SEED:int('seed',2147483647,0),modeltype:'naming',mweights}
 }
 if(!['chi','mle','rmsd'].includes(d.opt))throw Error('推定基準が不正です。')
 const {n,values}=normalize(d)
 return {...Object.fromEntries(codes.map((c,i)=>[c,values[i].toFixed(14).replace(/\.?0+$/,'')])),opt:d.opt,n,mweights}
}
function unpack(html,run){
 if(!html.includes('Your results'))throw Error('WebFit の結果を認識できません。')
 const cells=html.split('Your results')[1].split(/<\/table>/i)[0].split(/<td\b[^>]*>/i).slice(1).map(x=>x.replace(/<[^>]*>/g,'').trim().replace(/\]$/,''))
 function read(label,count){
 const k=label?cells.indexOf(label)+1:0
 const arr=cells.slice(k,k+count).map(x=>x?Number(x):NaN)
 if((label&&!k)||arr.length!==count||!arr.every(Number.isFinite)||arr.slice(0,6).some(x=>x<0)||Math.abs(arr.slice(0,6).reduce((x,y)=>x+y,0)-1)>.002)throw Error('結果の数値を確認できません。')
 return arr
 }
 function model(label){const a=read(label,11);return {pred:a.slice(0,6),rmsd:a[6],chi:a[7],mle:a[8],first:a[9],second:a[10]}}
 return run?{pred:read('',6)}:{target:read('Target Data',6),sp:model('Semantic/Phonological'),wd:model('Weight/Decay')}
}
// Define ALLOWED_ORIGIN and a private ACCESS_KEY in Worker settings.
export default {async fetch(req,env){
 const origin=req.headers.get('Origin')
 if(!origin||origin!==env.ALLOWED_ORIGIN||new URL(req.url).pathname!=='/')return new Response(null,{status:403})
 const headers={'Access-Control-Allow-Origin':origin,'Access-Control-Allow-Headers':'Content-Type, Authorization','Access-Control-Allow-Methods':'POST, OPTIONS','Cache-Control':'no-store','Vary':'Origin'}
 const reply=(data,status=200)=>Response.json(data,{status,headers})
 if(req.method==='OPTIONS')return new Response(null,{status:204,headers})
 if(req.method!=='POST'||!env.ACCESS_KEY||env.ACCESS_KEY.length<20||req.headers.get('Authorization')!=='Bearer '+env.ACCESS_KEY)return reply({error:'中継キーまたは設定を確認してください。'},403)
 if(!req.headers.get('content-type')?.startsWith('application/json')||Number(req.headers.get('content-length')??99999)>4096)return reply({error:'入力形式が不正です。'},400)
 let d,body
 try{d=await req.json();body=new URLSearchParams(payload(d)).toString()}catch{return reply({error:'入力範囲を確認してください。'},400)}
 try{
 const res=await fetch(CGI,{method:'POST',headers:{'Content-Type':'application/x-www-form-urlencoded'},body,redirect:'manual',signal:AbortSignal.timeout(95000)})
 if(!res.ok)return reply({error:'Illinois 大学から HTTP '+res.status+' が返りました。'},502)
 const result=unpack(await res.text(),d.run===true)
 if(result.target&&normalize(d).ratios.some((v,i)=>Math.abs(v-result.target[i])>0.00006))throw Error()
 return reply(result)
 }catch{return reply({error:'WebFit に接続できないか、結果を確認できませんでした。'},502)}
}}
