/* Small, dependency-free primitives, shared by the classical ML lessons. */
(function () {
  'use strict';
  const NS = 'http://www.w3.org/2000/svg';
  let nextId = 0;
  const el = (tag, attrs = {}, text) => {
    const node = document.createElementNS(NS, tag);
    Object.entries(attrs).forEach(([key, value]) => node.setAttribute(key, value));
    if (text !== undefined) node.textContent = text;
    return node;
  };
  function fmt(value, digits = 2) {
    if (!Number.isFinite(value)) return '—';
    if (value !== 0 && (Math.abs(value) >= 1e6 || Math.abs(value) < 0.001)) return value.toExponential(2);
    const out = new Intl.NumberFormat('en-IN', { maximumFractionDigits: digits }).format(Object.is(value, -0) ? 0 : value);
    return out === '-0' ? '0' : out;
  }
  function ticks(min, max, count = 4) {
    const raw = (max - min) / count;
    if (!(raw > 0) || !Number.isFinite(raw)) return [min];
    const power = 10 ** Math.floor(Math.log10(raw));
    const size = [1, 2, 2.5, 5, 10].find(n => n * power >= raw) * power;
    const values = [];
    for (let n = Math.ceil(min / size) * size; n <= max + size * 1e-8; n += size) values.push(Math.abs(n) < size * 1e-8 ? 0 : n);
    return values;
  }
  function plot(host, { x, y, xLabel = '', yLabel = '', title = '', height = 300, xTicks, yTicks, xFormat = fmt, yFormat = fmt } = {}) {
    const width = Math.max(280, host.clientWidth || 440);
    const m = { left:65, right:18, top:34, bottom:49 };
    const pw = width - m.left - m.right, ph = height - m.top - m.bottom;
    const X = n => m.left + (n - x[0]) / (x[1] - x[0]) * pw;
    const Y = n => height - m.bottom - (n - y[0]) / (y[1] - y[0]) * ph;
    const svg = el('svg', { viewBox:`0 0 ${width} ${height}`, role:'img', 'aria-label':title });
    svg.append(el('title', {}, title));
    const clipId = `plot-clip-${++nextId}`;
    const defs = el('defs'), clip = el('clipPath', { id:clipId });
    clip.append(el('rect', { x:m.left, y:m.top, width:pw, height:ph })); defs.append(clip); svg.append(defs);
    const heat = el('g', { 'clip-path':`url(#${clipId})` }); svg.append(heat);
    (yTicks || ticks(...y)).forEach(n => {
      svg.append(el('line', { x1:m.left, x2:width-m.right, y1:Y(n), y2:Y(n), class:'grid-line' }));
      svg.append(el('text', { x:m.left-8, y:Y(n)+4, 'text-anchor':'end' }, yFormat(n)));
    });
    (xTicks || ticks(...x, width < 380 ? 3 : 4)).forEach(n => {
      svg.append(el('line', { x1:X(n), x2:X(n), y1:m.top, y2:height-m.bottom, class:'grid-line' }));
      svg.append(el('text', { x:X(n), y:height-m.bottom+21, 'text-anchor':'middle' }, xFormat(n)));
    });
    svg.append(el('path', { d:`M ${m.left} ${m.top} V ${height-m.bottom} H ${width-m.right}`, fill:'none', class:'axis-line' }));
    svg.append(el('text', { x:m.left, y:17, class:'axis-title' }, yLabel));
    svg.append(el('text', { x:m.left+pw/2, y:height-6, 'text-anchor':'middle', class:'axis-title' }, xLabel));
    const marks = el('g', { 'clip-path':`url(#${clipId})` }); svg.append(marks);
    host.replaceChildren(svg);
    function line(points, { color='var(--ok)', width=2.5, dash='' } = {}) {
      const valid = points.filter(p => p.every(Number.isFinite));
      if (!valid.length) return;
      marks.append(el('path', { d:valid.map((p,i) => `${i ? 'L' : 'M'} ${X(p[0])} ${Y(p[1])}`).join(' '), fill:'none', stroke:color, 'stroke-width':width, 'stroke-dasharray':dash, 'stroke-linejoin':'round' }));
    }
    function points(data, { color='var(--accent)', radius=4.5, hollow=false, labels=[] } = {}) {
      data.forEach((p,i) => {
        if (!p.every(Number.isFinite)) return;
        const dot = el('circle', { cx:X(p[0]), cy:Y(p[1]), r:radius, fill:hollow?'var(--surface)':color, stroke:hollow?color:'var(--surface)', 'stroke-width':1.5 });
        dot.append(el('title', {}, labels[i] || `${fmt(p[0])}, ${fmt(p[1])}`)); marks.append(dot);
      });
    }
    function residuals(data, predict) {
      data.forEach(([a,b]) => line([[a,b],[a,predict(a)]], { color:'var(--bad)', width:1.5, dash:'4 3' }));
    }
    function heatmap(fn, { columns=44, rows=32 } = {}) {
      const cells = [];
      for (let i=0;i<columns;i++) for (let j=0;j<rows;j++) {
        const a=x[0]+(i+.5)/columns*(x[1]-x[0]), b=y[0]+(j+.5)/rows*(y[1]-y[0]);
        cells.push({ i,j,v:Math.log1p(Math.max(0,fn(a,b))) });
      }
      const lo=Math.min(...cells.map(c=>c.v)), hi=Math.max(...cells.map(c=>c.v));
      cells.forEach(c => heat.append(el('rect', { x:m.left+c.i*pw/columns, y:height-m.bottom-(c.j+1)*ph/rows, width:pw/columns+.3, height:ph/rows+.3, fill:'var(--accent)', opacity:.04+.42*(1-(c.v-lo)/(hi-lo||1)) })));
      return { min:Math.expm1(lo), max:Math.expm1(hi) };
    }
    return { svg, X, Y, line, points, residuals, heatmap };
  }
  function slider(host, { id, label, min, max, step, value, format=fmt, onInput=()=>{} }) {
    const wrap=document.createElement('div'); wrap.className='slider';
    const lab=document.createElement('label'); lab.htmlFor=id;
    const name=document.createElement('span'); name.textContent=label;
    const out=document.createElement('output'); out.htmlFor=id;
    const input=document.createElement('input'); input.type='range'; input.id=id;
    Object.assign(input,{ min,max,step,value });
    const update=()=>{out.textContent=format(+input.value);input.setAttribute('aria-valuetext',out.textContent);};
    input.addEventListener('input',()=>{update();onInput(+input.value);});
    lab.append(name,out); wrap.append(lab,input); host.append(wrap); update();
    return { input, set(n){input.value=n;update();}, get value(){return +input.value;} };
  }
  function runner(host, { onStep, onReset, delay=110 }) {
    let timer=null, stopped=false;
    const make=(text,cls='')=>{const b=document.createElement('button');b.type='button';b.textContent=text;b.className=cls;host.append(b);return b;};
    const step=make('Step'), run=make('Run','primary'), reset=make('Reset');
    function pause(){clearInterval(timer);timer=null;run.textContent='Run';run.setAttribute('aria-pressed','false');}
    function advance(){if(onStep()===false){pause();stopped=true;step.disabled=true;run.disabled=true;}}
    step.onclick=()=>{pause();advance();};
    run.onclick=()=>{if(timer){pause();return;}if(stopped)return;run.textContent='Pause';run.setAttribute('aria-pressed','true');timer=setInterval(advance,delay);};
    function restart(){pause();stopped=false;step.disabled=false;run.disabled=false;onReset();}
    reset.onclick=restart; run.setAttribute('aria-pressed','false');
    return { pause, reset:restart, run:()=>{if(!timer&&!stopped)run.click();} };
  }
  function table(host, { columns, rows, caption='', selected=-1 }) {
    const table=document.createElement('table');
    if(caption){const cap=table.createCaption();cap.textContent=caption;}
    const head=table.createTHead().insertRow();
    columns.forEach(c=>{const th=document.createElement('th');th.scope='col';th.textContent=c;head.append(th);});
    const body=table.createTBody();
    rows.forEach((row,i)=>{const tr=body.insertRow();if(i===selected)tr.className='selected';row.forEach(value=>{tr.insertCell().textContent=value;});});
    host.replaceChildren(table); return table;
  }
  function colors(){const css=getComputedStyle(document.documentElement);return Object.fromEntries(['accent','ink','muted','surface','line','ok','bad'].map(k=>[k,css.getPropertyValue(`--${k}`).trim()]));}
  function theme(select){select.addEventListener('change',()=>{if(select.value==='auto')delete document.documentElement.dataset.theme;else document.documentElement.dataset.theme=select.value;});}
  function rail(nav){
    if(!('IntersectionObserver' in window))return;
    const links=[...nav.querySelectorAll('a[href^="#"]')];
    const observer=new IntersectionObserver(entries=>{
      const visible=entries.filter(e=>e.isIntersecting).sort((a,b)=>a.boundingClientRect.top-b.boundingClientRect.top);
      if(!visible.length)return;
      links.forEach(a=>{if(a.hash===`#${visible[0].target.id}`)a.setAttribute('aria-current','step');else a.removeAttribute('aria-current');});
    },{rootMargin:'-5% 0px -60% 0px',threshold:0});
    links.forEach(a=>{const target=document.querySelector(a.hash);if(target)observer.observe(target);});
  }
  window.MLLesson = { fmt, ticks, plot, slider, runner, table, colors, theme, rail };
})();
