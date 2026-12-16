/* Optional 3D enhancement. The SVG lesson remains usable without WebGL or a CDN. */
(function () {
  'use strict';
  const THREE_URL = 'https://cdn.jsdelivr.net/npm/three@0.187.0/build/three.module.js';

  // value(x,y) supplies the actual loss, not a pre-rendered illustration.
  // update accepts { x, y, value, path:[[x,y]], minimum:[x,y], xLabel, yLabel }.
  function lossSurface(host, { fallback, onState = () => {} }) {
    let THREE, renderer, scene, camera, model, surface, axes, trail, labels = [], signature, quadSignature, axisMeta;
    let disposed = false, failed = false, yaw = .68, elevation = .57, pointer;
    const canvas = document.createElement('canvas');
    canvas.tabIndex = 0;
    canvas.setAttribute('role', 'img');
    canvas.setAttribute('aria-label', 'Loss surface. Drag or use arrow keys to turn. Height is log10(1 + MSE).');
    const stage = document.createElement('div'); stage.className = 'surface-stage';
    const labelLayer = document.createElement('div'); labelLayer.className = 'surface-labels';
    labelLayer.setAttribute('aria-hidden', 'true');
    stage.append(canvas, labelLayer);
    const toolbar = document.createElement('div'); toolbar.className = 'surface-toolbar';
    const hint = document.createElement('span'); hint.textContent = 'Drag / arrow keys to turn';
    const reset = document.createElement('button'); reset.type = 'button'; reset.textContent = 'Reset view';
    toolbar.append(hint, reset); host.append(stage, toolbar); host.hidden = true;
    function mode(state, message) {
      host.dataset.mode = state;
      host.hidden = state !== '3d'; fallback.hidden = state === '3d';
      onState(state, message);
    }
    mode('loading', '2D map · loading the 3D surface…');
    function clear(group) {
      if (!group) return;
      group.traverse(item => {
        item.geometry?.dispose();
        if (Array.isArray(item.material)) item.material.forEach(m => m.dispose());
        else item.material?.dispose();
      });
      scene.remove(group);
    }
    function fail(message) {
      if (disposed || failed) return;
      failed = true;
      mode('fallback', message);
      if (scene) { clear(surface); clear(axes); clear(trail); }
      renderer?.dispose();
    }
    function rebuildAxes(force = false) {
      if (!axisMeta || !renderer || failed || disposed) return;
      const xSide = Math.sin(yaw) >= 0 ? 1 : -1;
      const zSide = Math.cos(yaw) >= 0 ? 1 : -1;
      const rxSide = Math.cos(yaw) >= 0 ? 1 : -1;
      const rzSide = Math.sin(yaw) >= 0 ? -1 : 1;
      const qKey = `${xSide},${zSide},${rxSide},${rzSide}`;
      if (!force && qKey === quadSignature) return;
      quadSignature = qKey;
      clear(axes); axes = new THREE.Group(); scene.add(axes);
      labels = []; labelLayer.replaceChildren();
      const { x, y, low, high, xLabel, yLabel, colors } = axisMeta;
      // Floor perimeter plus vertical height axis on the right-hand silhouette corner.
      line([
        new THREE.Vector3(-3,0,-2.5), new THREE.Vector3(3,0,-2.5),
        new THREE.Vector3(3,0,2.5), new THREE.Vector3(-3,0,2.5),
        new THREE.Vector3(-3,0,-2.5)
      ], colors.muted, axes);
      line([
        new THREE.Vector3(3*rxSide,0,2.5*rzSide),
        new THREE.Vector3(3*rxSide,3.6,2.5*rzSide)
      ], colors.muted, axes);
      // Place parameter axes on the front-facing floor edges so tick labels stay clear of the surface.
      const xA = new THREE.Vector3(-3,0,2.5*zSide), xB = new THREE.Vector3(3,0,2.5*zSide);
      const zA = new THREE.Vector3(3*xSide,0,2.5), zB = new THREE.Vector3(3*xSide,0,-2.5);
      label(xLabel, new THREE.Vector3(0,0,2.5*zSide), true, { kind:'xtitle', edge:[xA,xB] });
      label(yLabel, new THREE.Vector3(3*xSide,0,0), true, { kind:'ztitle', edge:[zA,zB] });
      label('MSE · log height', new THREE.Vector3(3*rxSide,3.6,2.5*rzSide), true, { kind:'ytitle' });
      axisTicks(x[0],x[1]).forEach(v=>{
        const t=(v-x[0])/(x[1]-x[0]), px=-3+6*t;
        line([new THREE.Vector3(px,0,2.5*zSide),new THREE.Vector3(px,0,2.68*zSide)],colors.muted,axes);
        label(MLLesson.fmt(v),new THREE.Vector3(px,0,2.5*zSide), false, { kind:'xtick', edge:[xA,xB] });
      });
      axisTicks(y[0],y[1]).forEach(v=>{
        const t=(v-y[0])/(y[1]-y[0]), pz=2.5-5*t;
        line([new THREE.Vector3(3*xSide,0,pz),new THREE.Vector3(3.2*xSide,0,pz)],colors.muted,axes);
        label(MLLesson.fmt(v),new THREE.Vector3(3*xSide,0,pz), false, { kind:'ztick', edge:[zA,zB] });
      });
      heightTicks(low,high).forEach(v=>{
        const t=(Math.log10(1+v)-low)/(high-low || 1), py=3.4*t;
        line([new THREE.Vector3(3*rxSide,py,2.5*rzSide),new THREE.Vector3(3.18*rxSide,py,2.65*rzSide)],colors.muted,axes);
        label(MLLesson.fmt(v),new THREE.Vector3(3*rxSide,py,2.5*rzSide), false, { kind:'ytick' });
      });
    }
    function hull2D(pts) {
      const sorted = pts.slice().sort((a, b) => a.x - b.x || a.y - b.y);
      const cross = (o, a, b) => (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x);
      const lower = [], upper = [];
      for (const p of sorted) {
        while (lower.length >= 2 && cross(lower[lower.length - 2], lower[lower.length - 1], p) <= 0) lower.pop();
        lower.push(p);
      }
      for (let i = sorted.length - 1; i >= 0; i--) {
        const p = sorted[i];
        while (upper.length >= 2 && cross(upper[upper.length - 2], upper[upper.length - 1], p) <= 0) upper.pop();
        upper.push(p);
      }
      return lower.slice(0, -1).concat(upper.slice(0, -1));
    }
    function hullClearance(cx, cy, hw, hh, hull) {
      let sep = -Infinity;
      const testAxis = (ux, uy) => {
        let hMin = Infinity, hMax = -Infinity;
        for (const p of hull) {
          const d = p.x * ux + p.y * uy;
          if (d < hMin) hMin = d;
          if (d > hMax) hMax = d;
        }
        const rc = cx * ux + cy * uy, rr = Math.abs(ux) * hw + Math.abs(uy) * hh;
        sep = Math.max(sep, rc - rr - hMax, hMin - (rc + rr));
      };
      testAxis(1, 0); testAxis(0, 1);
      for (let i = 0; i < hull.length; i++) {
        const a = hull[i], b = hull[(i + 1) % hull.length];
        const ex = b.x - a.x, ey = b.y - a.y, len = Math.hypot(ex, ey);
        if (len > 1e-6) testAxis(-ey / len, ex / len);
      }
      return sep;
    }
    function placedClearance(cx, cy, hw, hh, placed) {
      let minSep = Infinity;
      for (const r of placed) {
        const sep = Math.max(Math.abs(cx - r.x) - (hw + r.hw), Math.abs(cy - r.y) - (hh + r.hh));
        if (sep < minSep) minSep = sep;
      }
      return minSep;
    }
    function placeLabels(width, height) {
      const proj = v => { const p = v.clone().project(camera); return { x: (p.x + 1) * width / 2, y: (1 - p.y) * height / 2 }; };
      const corners = [];
      for (const sx of [-3, 3]) for (const sy of [0, 3.55]) for (const sz of [-2.5, 2.5]) corners.push(proj(new THREE.Vector3(sx, sy, sz)));
      const hull = hull2D(corners);
      const floorCenter = proj(new THREE.Vector3(0, 0, 0));
      const placed = [];
      const clampPt = (cx, cy, hw, hh) => {
        const padX = Math.min(width / 2 - 4, hw + 4), padY = Math.min(height / 2 - 4, hh + 2);
        return { x: Math.max(padX, Math.min(width - padX, cx)), y: Math.max(padY, Math.min(height - padY, cy)) };
      };
      const chooseBest = (cands, ideal, hw, hh, minHull = 4, minLbl = 3) => {
        let best = null, bestClear = -Infinity, bestDist = Infinity;
        for (const raw of cands) {
          const c = clampPt(raw.x, raw.y, hw, hh);
          const hc = hullClearance(c.x, c.y, hw, hh, hull);
          const lc = placedClearance(c.x, c.y, hw, hh, placed);
          const ok = hc >= minHull && lc >= minLbl;
          const dist = Math.hypot(c.x - ideal.x, c.y - ideal.y);
          const clear = Math.min(hc - minHull, lc - minLbl);
          if (ok && (bestClear < 0 || dist < bestDist)) { best = c; bestClear = 1; bestDist = dist; }
          else if (bestClear < 0 && clear > bestClear) { best = c; bestClear = clear; bestDist = dist; }
        }
        return best || clampPt(ideal.x, ideal.y, hw, hh);
      };
      const edgeBasis = ([a3, b3]) => {
        const pA = proj(a3), pB = proj(b3), pM = { x: (pA.x + pB.x) / 2, y: (pA.y + pB.y) / 2 };
        const dx = pB.x - pA.x, dy = pB.y - pA.y, L = Math.hypot(dx, dy) || 1;
        let nx = -dy / L, ny = dx / L;
        if (nx * (pM.x - floorCenter.x) + ny * (pM.y - floorCenter.y) < 0) { nx = -nx; ny = -ny; }
        return { pA, pB, pM, tx: dx / L, ty: dy / L, nx, ny, L };
      };
      const setPos = (item, pos, hw, hh) => {
        item.node.style.left = `${pos.x}px`; item.node.style.top = `${pos.y}px`;
        placed.push({ x: pos.x, y: pos.y, hw, hh });
      };
      const sizeOf = item => ({ hw: (item.node.offsetWidth || 40) / 2, hh: (item.node.offsetHeight || 16) / 2 });
      for (const item of labels.filter(l => l.kind === 'ytick')) {
        const { hw, hh } = sizeOf(item), p = proj(item.position);
        const ideal = { x: p.x + 8 + hw, y: p.y };
        const pos = chooseBest([ideal, { x: p.x + 12 + hw, y: p.y }, { x: p.x + 6 + hw, y: p.y - 8 }, { x: p.x + 6 + hw, y: p.y + 8 }], ideal, hw, hh, 3, 2);
        setPos(item, pos, hw, hh);
      }
      const tickReach = { x: 0, z: 0 };
      for (const [tKind, key] of [['xtick', 'x'], ['ztick', 'z']]) {
        for (const item of labels.filter(l => l.kind === tKind)) {
          const { hw, hh } = sizeOf(item), p = proj(item.position), b = edgeBasis(item.edge);
          const d0 = 7 + Math.abs(b.nx) * hw + Math.abs(b.ny) * hh;
          const ideal = { x: p.x + b.nx * d0, y: p.y + b.ny * d0 };
          const cands = [0, 6, 12, 18].map(ex => ({ x: p.x + b.nx * (d0 + ex), y: p.y + b.ny * (d0 + ex) }));
          const pos = chooseBest(cands, ideal, hw, hh, 3, 2);
          setPos(item, pos, hw, hh);
          const reach = (pos.x - b.pM.x) * b.nx + (pos.y - b.pM.y) * b.ny + Math.abs(b.nx) * hw + Math.abs(b.ny) * hh;
          tickReach[key] = Math.max(tickReach[key], reach);
        }
      }
      for (const [mKind, key] of [['xtitle', 'x'], ['ztitle', 'z']]) {
        for (const item of labels.filter(l => l.kind === mKind)) {
          const { hw, hh } = sizeOf(item), b = edgeBasis(item.edge);
          const dTitle = Math.max(20, tickReach[key]) + 8 + Math.abs(b.nx) * hw + Math.abs(b.ny) * hh;
          const ideal = { x: b.pM.x + b.nx * dTitle, y: b.pM.y + b.ny * dTitle };
          const front = b.pA.y >= b.pB.y ? b.pA : b.pB;
          const back = b.pA.y < b.pB.y ? b.pA : b.pB;
          const cands = [];
          for (const d of [dTitle, dTitle + 10, dTitle + 20]) {
            for (const s of [0, 0.35, -0.35, 0.65, -0.65]) {
              cands.push({ x: b.pM.x + b.tx * b.L * s + b.nx * d, y: b.pM.y + b.ty * b.L * s + b.ny * d });
            }
          }
          cands.push(
            { x: front.x, y: front.y + 18 + hh },
            { x: front.x - hw * 0.35, y: front.y + 28 + hh },
            { x: front.x + hw * 0.35, y: front.y + 28 + hh },
            { x: b.pM.x, y: Math.max(b.pA.y, b.pB.y) + 26 + hh },
            { x: back.x + b.nx * dTitle, y: back.y - 16 - hh }
          );
          setPos(item, chooseBest(cands, ideal, hw, hh, 4, 3), hw, hh);
        }
      }
      for (const item of labels.filter(l => l.kind === 'ytitle')) {
        const { hw, hh } = sizeOf(item), pTop = proj(item.position);
        const hullTop = Math.min(...hull.map(p => p.y));
        const ideal = { x: pTop.x + 12, y: pTop.y - 12 - hh };
        const cands = [];
        for (const dy of [-12 - hh, -22 - hh, -4 - hh, 4]) {
          for (const dx of [12, 0, hw + 10, -12, 24]) cands.push({ x: pTop.x + dx, y: pTop.y + dy });
        }
        for (const x of [pTop.x, pTop.x - 20, width - hw - 4, pTop.x + hw]) cands.push({ x, y: hullTop - 8 - hh });
        for (const y of [pTop.y - hh - 4, pTop.y - hh - 16, pTop.y + 8]) cands.push({ x: pTop.x + 10 + hw, y });
        setPos(item, chooseBest(cands, ideal, hw, hh, 4, 3), hw, hh);
      }
    }
    function draw() {
      if (!renderer || !model || failed || disposed) return;
      rebuildAxes(false);
      const width = Math.max(1, stage.clientWidth), height = Math.max(1, stage.clientHeight);
      renderer.setSize(width, height, false);
      // Orthographic projection keeps equal-sized parameter steps comparable.
      const halfHeight = Math.max(4.4, 5.6 * height / width), aspect = width / height;
      camera.left = -halfHeight * aspect; camera.right = halfHeight * aspect;
      camera.top = halfHeight; camera.bottom = -halfHeight; camera.updateProjectionMatrix();
      camera.position.set(12 * Math.sin(yaw) * Math.cos(elevation), 1.3 + 12 * Math.sin(elevation), 12 * Math.cos(yaw) * Math.cos(elevation));
      camera.lookAt(0, 1.3, 0); camera.updateMatrixWorld();
      renderer.render(scene, camera);
      placeLabels(width, height);
    }
    function line(points, color, group, opacity = 1) {
      const geometry = new THREE.BufferGeometry().setFromPoints(points);
      const material = new THREE.LineBasicMaterial({ color, transparent:opacity < 1, opacity });
      const item = new THREE.Line(geometry, material); group.add(item); return item;
    }
    function label(text, position, major = false, meta = {}) {
      const node = document.createElement('span'); node.textContent = text;
      if (major) node.className = 'axis-name';
      labelLayer.append(node); labels.push({ node, position, ...meta });
    }
    function axisTicks(min, max) {
      for (const count of [2, 3, 4]) {
        const list = MLLesson.ticks(min, max, count).filter(v => {
          const t = (v - min) / (max - min || 1);
          return t >= 0.12 && t <= 0.88;
        });
        if (list.length >= 2) return list.length > 2 ? [list[0], list[list.length - 1]] : list;
      }
      return [min + (max - min) * 0.25, min + (max - min) * 0.75];
    }
    function heightTicks(low, high) {
      const span = high - low || 1;
      const minPow = Math.floor(low), maxPow = Math.ceil(high);
      const pow10 = [];
      for (let p = minPow; p <= maxPow; p++) {
        const v = 10 ** p, t = (Math.log10(1 + v) - low) / span;
        if (t >= 0.12 && t <= 0.88) pow10.push(v);
      }
      if (pow10.length >= 2) return pow10.length > 2 ? [pow10[0], pow10[pow10.length - 1]] : pow10;
      const candidates = [];
      for (let p = minPow - 1; p <= maxPow; p++) {
        for (const m of [1, 2, 5]) {
          const v = m * 10 ** p, t = (Math.log10(1 + v) - low) / span;
          if (t >= 0.12 && t <= 0.88) candidates.push(v);
        }
      }
      if (candidates.length >= 2) return [candidates[0], candidates[candidates.length - 1]];
      return [10 ** (low + 0.3 * span) - 1, 10 ** (low + 0.7 * span) - 1];
    }
    function rebuild() {
      if (!renderer || !model || failed || disposed) return;
      const { x, y, value, minimum, xLabel, yLabel } = model;
      const colors = MLLesson.colors();
      const key = JSON.stringify([x, y, minimum, xLabel, yLabel, colors]);
      const low = Math.log10(1 + value(...minimum));
      // Convex MSE reaches its largest value on this rectangle at a corner.
      const high = Math.max(...x.flatMap(a => y.map(b => Math.log10(1 + value(a,b)))));
      const position = (a,b,lift = 0) => new THREE.Vector3(
        -3 + 6 * (a-x[0])/(x[1]-x[0]),
        3.4 * (Math.log10(1+value(a,b))-low)/(high-low || 1) + lift,
        2.5 - 5 * (b-y[0])/(y[1]-y[0]));
      if (key !== signature) {
        signature = key; clear(surface); surface = new THREE.Group(); scene.add(surface);
        renderer.setClearColor(colors.surface, 1);
        const vertices = [], shades = [], indices = [], resolution = 64;
        const bottom = new THREE.Color(colors.ok), top = new THREE.Color(colors.accent);
        for (let j=0;j<=resolution;j++) for (let i=0;i<=resolution;i++) {
          const p = position(x[0]+i/resolution*(x[1]-x[0]), y[0]+j/resolution*(y[1]-y[0]));
          vertices.push(p.x,p.y,p.z);
          const color = bottom.clone().lerp(top, p.y/3.4).lerp(new THREE.Color(colors.surface), .32);
          shades.push(color.r,color.g,color.b);
          if(i<resolution && j<resolution) {
            const a=j*(resolution+1)+i, b=a+resolution+1;
            indices.push(a,b,a+1,b,b+1,a+1);
          }
        }
        const geometry = new THREE.BufferGeometry();
        geometry.setAttribute('position',new THREE.Float32BufferAttribute(vertices,3));
        geometry.setAttribute('color',new THREE.Float32BufferAttribute(shades,3));
        geometry.setIndex(indices); geometry.computeVertexNormals();
        surface.add(new THREE.Mesh(geometry,new THREE.MeshBasicMaterial({ vertexColors:true, side:THREE.DoubleSide, polygonOffset:true, polygonOffsetFactor:1, polygonOffsetUnits:1 })));
        // Parameter grid follows the surface; floor grid makes its height legible.
        for(let i=0;i<=12;i++) {
          const a=x[0]+i/12*(x[1]-x[0]), b=y[0]+i/12*(y[1]-y[0]);
          line(Array.from({length:65},(_,k)=>position(a,y[0]+k/64*(y[1]-y[0]),.006)),colors.ink,surface,.18);
          line(Array.from({length:65},(_,k)=>position(x[0]+k/64*(x[1]-x[0]),b,.006)),colors.ink,surface,.18);
          line([new THREE.Vector3(-3+i/2,-.06,-2.5),new THREE.Vector3(-3+i/2,-.06,2.5)],colors.line,surface);
          line([new THREE.Vector3(-3,-.06,-2.5+i*5/12),new THREE.Vector3(3,-.06,-2.5+i*5/12)],colors.line,surface);
        }
        axisMeta = { x, y, low, high, xLabel, yLabel, colors };
        rebuildAxes(true);
      }
      clear(trail); trail = new THREE.Group(); scene.add(trail);
      const inside = ([a,b]) => a>=x[0]&&a<=x[1]&&b>=y[0]&&b<=y[1];
      // Clip each step to the fixed parameter window, then sample the curved
      // surface between updates. Straight 3D chords would cut through the bowl.
      const path = model.path || [];
      for(let i=1;i<path.length;i++) {
        const a=path[i-1], b=path[i]; let enter=0, leave=1;
        for(let axis=0;axis<2;axis++) {
          const bounds=axis?y:x, delta=b[axis]-a[axis];
          if(delta===0) { if(a[axis]<bounds[0]||a[axis]>bounds[1]) leave=-1; }
          else {
            const ts=bounds.map(bound=>(bound-a[axis])/delta).sort((c,d)=>c-d);
            enter=Math.max(enter,ts[0]); leave=Math.min(leave,ts[1]);
          }
        }
        if(enter>leave)continue;
        const points=Array.from({length:25},(_,k)=>{
          const t=enter+(leave-enter)*k/24;
          return position(a[0]+t*(b[0]-a[0]),a[1]+t*(b[1]-a[1]),.035);
        });
        const item=line(points,colors.ink,trail); item.material.depthTest=false; item.renderOrder=2;
      }
      function marker(p, color, radius, ring=false) {
        if(!inside(p))return;
        if(ring) {
          const halo=new THREE.Mesh(new THREE.TorusGeometry(radius,.048,8,32),new THREE.MeshBasicMaterial({color:colors.surface,depthTest:false}));
          halo.position.copy(position(...p,.055)); halo.rotation.x=Math.PI/2; halo.renderOrder=3; trail.add(halo);
        }
        const geometry=ring?new THREE.TorusGeometry(radius,.025,8,32):new THREE.SphereGeometry(radius,12,8);
        const item=new THREE.Mesh(geometry,new THREE.MeshBasicMaterial({color,depthTest:false}));
        item.position.copy(position(...p,.06));
        if(ring)item.rotation.x=Math.PI/2;
        item.renderOrder=ring?4:5; trail.add(item);
      }
      path.forEach((p,i)=>{if(i===0||i%Math.max(1,Math.ceil(path.length/70))===0)marker(p,colors.ink,.035);});
      marker(minimum,colors.ok,.18,true);
      if(path.length)marker(path[path.length-1],colors.bad,.09);
      draw();
    }
    reset.onclick=()=>{yaw=.68;elevation=.57;draw();};
    canvas.addEventListener('keydown',event=>{
      if(!['ArrowLeft','ArrowRight','ArrowUp','ArrowDown'].includes(event.key))return;
      event.preventDefault();
      yaw+=event.key==='ArrowLeft'?-.12:event.key==='ArrowRight'?.12:0;
      elevation=Math.max(.18,Math.min(1.35,elevation+(event.key==='ArrowUp'?.08:event.key==='ArrowDown'?-.08:0)));
      draw();
    });
    canvas.addEventListener('pointerdown',event=>{
      pointer={id:event.pointerId,x:event.clientX,y:event.clientY}; canvas.setPointerCapture(event.pointerId); canvas.focus({preventScroll:true});
    });
    canvas.addEventListener('pointermove',event=>{
      if(!pointer||pointer.id!==event.pointerId)return;
      yaw-=(event.clientX-pointer.x)*.008;
      elevation=Math.max(.18,Math.min(1.35,elevation+(event.clientY-pointer.y)*.008));
      pointer.x=event.clientX;pointer.y=event.clientY;draw();
    });
    const release=()=>{pointer=null;};
    canvas.addEventListener('pointerup',release); canvas.addEventListener('pointercancel',release); canvas.addEventListener('lostpointercapture',release);
    canvas.addEventListener('webglcontextlost',event=>{event.preventDefault();fail('2D map · 3D graphics became unavailable.');});
    const resize=new ResizeObserver(draw);resize.observe(stage);
    const theme=new MutationObserver(rebuild);theme.observe(document.documentElement,{attributes:true,attributeFilter:['data-theme']});
    const media=matchMedia('(prefers-color-scheme: dark)');media.addEventListener('change',rebuild);
    async function init() {
      let timeout;
      try {
        // Probe before importing: unavailable WebGL is a normal fallback, not an error.
        const context=canvas.getContext('webgl2',{antialias:true,alpha:false});
        if(!context){fail('2D map · WebGL unavailable.');return;}
        THREE=await Promise.race([
          import(THREE_URL),
          new Promise((_,reject)=>{timeout=setTimeout(()=>reject(new Error('timeout')),8000);})
        ]);
        if(disposed||failed)return;
        renderer=new THREE.WebGLRenderer({canvas,context,antialias:true});
        renderer.setPixelRatio(Math.min(devicePixelRatio,2));
        scene=new THREE.Scene();camera=new THREE.OrthographicCamera(-5,5,5,-5,.1,100);
        mode('3d','Height = log10(1 + MSE). Tick labels show MSE.');rebuild();
      } catch { fail('2D map · 3D unavailable. The experiment still works.'); }
      finally {clearTimeout(timeout);}
    }
    init();
    return {
      update(next){model=next;rebuild();},
      destroy(){disposed=true;resize.disconnect();theme.disconnect();media.removeEventListener('change',rebuild);if(scene){clear(surface);clear(axes);clear(trail);}renderer?.dispose();host.replaceChildren();fallback.hidden=false;}
    };
  }
  window.MLLesson.lossSurface = lossSurface;
})();
