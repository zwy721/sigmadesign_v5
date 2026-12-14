const fs=require("fs"),vm=require("vm"),d=__dirname+"/../examples/";
let checked=0;
const all=JSON.parse(fs.readFileSync(d+'index.json','utf8'));
for(const name of Object.values(all)){
 if(!name)continue;
 const html=fs.readFileSync(d+name+"/view.html","utf8");
 const contents=html.split('<script>')[1].split('</script>')[0];
 const elements={}; let arcs=0;
 const graph=new Proxy({},{get:(_,x)=> (...args)=>{if (x=='arc') arcs++; if (args.some(k=>typeof k=='number'&&!Number.isFinite(k))) throw Error('nonfinite in '+x)}});
 const get=id=>elements[id]??=( {getContext:()=>graph,add:()=>{},append:()=>{},value:id==='zoom'?100:0,checked:false} );
 const context=vm.createContext({document:{getElementById:get,createElement:()=>({})},Option:function(){}});
 vm.runInContext(contents,context);
 for(let step=0;step<6;step++){
  get('step').value=step;get('pock').checked=step%2===1;get('tri').checked=true;get('atoms').checked=true;
  get('step').oninput();
  if(!['0','1','2'].every(i=>get('e'+i).innerHTML.includes('<tr>')&&!get('e'+i).innerHTML.match(/NaN|undefined/)))throw Error('table');
  checked++;
 }
 get('prev').onclick();get('reset').onclick();
 console.log(name,arcs,'projection and tables OK')
}
console.log(checked,'views with 3 arms passed simulated controls')
