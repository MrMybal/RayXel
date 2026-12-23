// Check each control combination and pixel read without starting a browser or a GPU.
const fs=require("node:fs"),vm=require("node:vm");
const code=fs.readFileSync("results/compare.html","utf8").split("<script>")[1].split("</script>")[0];
const elements={},ctx={putImageData(){},drawImage(){},save(){},restore(){},clip(){},beginPath(){},rect(){},fillRect(){}};
const element=()=>({options:[{},{},{}],getContext:()=>ctx,replaceChildren(){},append(){}});
const document={getElementById:id=>elements[id]??=element(),createElement:element,querySelectorAll:()=>[]};
const set=(id,v)=>document.getElementById(id).value=v;
set("split",50);set("time",0);set("mode","rt1");set("region","8,8,32");set("left","1");
const sandbox={document,ImageData:class{constructor(w,h){this.data=new Uint8ClampedArray(w*h*4)}},atob:s=>{
    const d=atob(s);
    if(!d.startsWith("P6\n48 48\n255\n")||d.length!==13+48*48*3)throw Error("P6");
    return d;
}};
vm.runInNewContext(code,sandbox);
let runs=0;
for(const mode of ["rt1","pt1","pt2","pt4"])for(let i=0;i<6;i++)for(const t of [false,true])
for(const id of ["1","0","3","ref"])for(const region of ["8,8,32","14,15,16","24,16,16","8,12,16"]){
    set("mode",mode);set("time",i);set("left",id);set("region",region);elements.temporal.checked=t;
    sandbox.render();runs++;
}
console.log(runs,"viewer selections OK");
