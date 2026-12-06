// Run the blog schematic generator (references/pic_map_schematic.js) under node with a minimal DOM shim and print the
// items as SVG fragments (JSON on stdout). Usage: node schematic_export.js <pic_map_data.js> <pic_map_schematic.js>
// Colors: every item is drawn and highlighted with col = "currentColor", so the consumer sets the category color via
// the CSS `color` property of the containing <g>. Fixed colors written by the generator (text, frame lines, unlinked
// wires #56606e) are kept as they are.
'use strict';
const fs = require('fs');
const vm = require('vm');

class El {
  constructor(tag) { this.tag = tag; this.attrs = []; this.children = []; this.textContent = ''; }
  setAttribute(k, v) { const i = this.attrs.findIndex(a => a[0] === k); if (i >= 0) this.attrs[i][1] = String(v); else this.attrs.push([k, String(v)]); }
  appendChild(c) { this.children.push(c); return c; }
}
const esc = s => s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
function ser(e) {
  const a = e.attrs.map(([k, v]) => ` ${k}="${esc(v)}"`).join('');
  const inner = e.children.map(ser).join('') + esc(e.textContent || '');
  return inner ? `<${e.tag}${a}>${inner}</${e.tag}>` : `<${e.tag}${a}/>`;
}
// approximate geometric bbox of an element tree (stroke width ignored); text = its anchor point
function bbox(e, bb) {
  const g = k => { const a = e.attrs.find(x => x[0] === k); return a ? parseFloat(a[1]) : NaN; };
  const add = (x, y) => { if (Number.isFinite(x) && Number.isFinite(y)) { bb[0] = Math.min(bb[0], x); bb[1] = Math.min(bb[1], y); bb[2] = Math.max(bb[2], x); bb[3] = Math.max(bb[3], y); } };
  const pts = s => (s || '').trim().split(/\s+/).forEach(p => { const [x, y] = p.split(',').map(Number); add(x, y); });
  const attr = k => (e.attrs.find(x => x[0] === k) || [])[1];
  switch (e.tag) {
    case 'rect': add(g('x'), g('y')); add(g('x') + g('width'), g('y') + g('height')); break;
    case 'polygon': case 'polyline': pts(attr('points')); break;
    case 'line': add(g('x1'), g('y1')); add(g('x2'), g('y2')); break;
    case 'text': add(g('x'), g('y')); break;
    case 'circle': add(g('cx') - g('r'), g('cy') - g('r')); add(g('cx') + g('r'), g('cy') + g('r')); break;
    case 'path': {
      // M/L absolute pairs; a relative arc: start point + endpoint offset + radius box (generator uses these only)
      const d = attr('d') || ''; let cx = 0, cy = 0;
      for (const m of d.matchAll(/([MLa])\s*([^MLa]*)/g)) {
        const n = m[2].trim().split(/[\s,]+/).map(Number);
        if (m[1] === 'a') { add(cx - n[0], cy - n[1]); add(cx + n[0] * 2, cy + n[1] * 2); cx += n[5]; cy += n[6]; add(cx, cy); }
        else for (let i = 0; i + 1 < n.length; i += 2) { cx = n[i]; cy = n[i + 1]; add(cx, cy); }
      }
      break;
    }
    default: break;
  }
  e.children.forEach(c => bbox(c, bb));
  return bb;
}

const [dataPath, schPath] = process.argv.slice(2);
const window = {};
const document = { createElementNS: (_ns, tag) => new El(tag) };
const ctx = vm.createContext({ window, document, Math, Object, JSON, Array, String, Number });
vm.runInContext(fs.readFileSync(dataPath, 'utf8'), ctx, { filename: 'pic_map_data.js' });
vm.runInContext(fs.readFileSync(schPath, 'utf8'), ctx, { filename: 'pic_map_schematic.js' });
const SCH = window.buildSchematic(window.PIC_DATA);
const COL = 'currentColor';
// Item kind from the schematic.js builder that made the item (no change to the generator):
//   wire()   sets it.wire = true                                   -> 'wire'
//   device() sets hit/highlight; kind 'group' (BPD pair frame) has a border-only hit rect (pointer-events="stroke")
//            -> 'frame', every other device kind -> 'device'
//   text()   no hit, draws one <text>                               -> 'label'
//   line()   no hit, draws one <polyline> (TX/RX divider)           -> 'frame'
function itemKind(it, gd, hit) {
  if (it.wire) return 'wire';
  if (it.hit) {
    const pe = (hit.attrs.find(a => a[0] === 'pointer-events') || [])[1];
    return hit.tag === 'rect' && pe === 'stroke' ? 'frame' : 'device';
  }
  if (gd.children.length === 1 && gd.children[0].tag === 'text') return 'label';
  if (gd.children.length === 1 && gd.children[0].tag === 'polyline') return 'frame';
  throw new Error('unclassified schematic item: ' + JSON.stringify(gd.children.map(c => c.tag)));
}
const items = SCH.items.map(it => {
  const gd = new El('g'); it.draw(gd, COL);
  const hit = it.hit ? it.hit() : null;
  const gh = new El('g'); if (it.highlight) it.highlight(gh, COL, 1);
  const bb = bbox(gd, [Infinity, Infinity, -Infinity, -Infinity]);
  return {
    kind: itemKind(it, gd, hit),
    comps: it.comps || [],
    anchor: it.anchor || null,
    wire: !!it.wire,
    bbox: bb.every(Number.isFinite) ? bb : null,
    draw: gd.children.map(ser).join(''),
    hit: hit ? ser(hit) : '',
    highlight: gh.children.map(ser).join(''),
  };
});
process.stdout.write(JSON.stringify({ viewBox: SCH.viewBox, items }));
