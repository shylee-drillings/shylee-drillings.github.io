(()=>{
  const root=document.getElementById('beam-studio');
  const get=id=>root.querySelector('#beam-'+id);
  const materials=[['Steel',200],['Brass',101],['Aluminum',68.9],['Acrylic',3.2],['Polycarbonate',2.41]];
  const format=n=>n<.01?n.toPrecision(3):n.toFixed(3);
  function inertia(shape,b,h){
    if(shape==='circle')return Math.PI*b**4/64;
    if(shape==='rectangle')return b*h**3/12;
    const tf=h*.15, tw=b*.2, clear=h-2*tf;
    if(shape==='ibeam_weak')return(clear*tw**3+2*tf*b**3)/12;
    const offset=(h-tf)/2;
    return tw*clear**3/12+2*(b*tf**3/12+b*tf*offset**2);
  }
  function render(){
    const shape=get('shape').value, p=Number(get('load').value), l=Number(get('span').value), b=Number(get('width').value), h=Number(get('height').value);
    get('load-label').textContent=p+' N';get('span-label').textContent=l+' mm';get('width-label').textContent=b+' mm';get('height-label').textContent=h+' mm';
    get('width-name').textContent=shape==='circle'?'Diameter':'Width';
    get('height-field').hidden=shape==='circle';get('height-field').style.display=shape==='circle'?'none':'flex';
    get('svg-load').textContent=p+' N';get('svg-span').textContent=l+' mm';
    const I=inertia(shape,b/1000,h/1000);
    const results=materials.map(([name,E])=>({name,E,d:p*(l/1000)**3/(48*E*1e9*I)*1000})).sort((a,b)=>a.d-b.d);
    const max=results[results.length-1].d;
    get('best').textContent=results[0].name;
    get('best-value').textContent=format(results[0].d)+' mm predicted center deflection';
    const bend=2+Math.min(27,Math.log1p(results[0].d*70)*7);
    get('deflected').setAttribute('d','M35 76 Q220 '+(76+2*bend)+' 405 76');
    get('results').innerHTML=results.map((r,i)=>'<div class="result-line"><div class="material-name"><span>'+r.name+(i===0?' · Stiffest':'')+'</span><span class="text-small text-muted">E = '+r.E+' GPa</span></div><div class="bar-track" aria-hidden="true"><div class="bar" style="width:'+100*r.d/max+'%"></div></div><span class="numeral tabular-nums">'+format(r.d)+' mm</span></div>').join('');
    get('shape-foot').textContent=shape.startsWith('ibeam')?'I-beam demo assumes flange thickness = 15% of height and web thickness = 20% of width.':'Same beam dimensions and load for all materials.';
  }
  ['shape','load','span','width','height'].forEach(id=>get(id).addEventListener('input',render));
  render();
})();
