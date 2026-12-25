/* Live-Stimme: Kyutai Pocket TTS (ONNX, int8) laeuft komplett auf dem Geraet, nichts ist vorab aufgenommen.
   Nachricht rein: {t:'load'} | {t:'say', id, text, voice, now}  | {t:'stop'}   raus: progress, ready, audio, done, err */
/* global ort, importScripts */
var BASE = self.VB || self.location.href.replace(/[^/]*$/, ''), CACHE = 'stimme-v1', N = 320, SR = 24000;
var FILES = [['tokens.json', 90], ['voices.bin', 1076], ['lm_flow.onnx', 9730], ['text.onnx', 16005], ['decoder.onnx', 22162], ['lm_main.onnx', 74552]];
var S = {}, TOK = null, TMAX = 0, VOI = null, VMETA = null, VSTATE = {}, Q = [], BUSY = false, CUR = null;
function get(name, onp) {
  var url = BASE + name;
  function read(r) {
    if (!r.ok) throw new Error(name + ' HTTP ' + r.status);
    var rd = r.body.getReader(), parts = [], n = 0;
    return (function next() { return rd.read().then(function (x) { if (x.done) { var u = new Uint8Array(n), o = 0; parts.forEach(function (p) { u.set(p, o); o += p.length; }); return u; } parts.push(x.value); n += x.value.length; onp(n); return next(); }); })();
  }
  if (!self.caches) return fetch(url).then(read);
  return caches.open(CACHE).then(function (c) {
    return c.match(url).then(function (hit) {
      if (hit) return hit.arrayBuffer().then(function (b) { return new Uint8Array(b); });
      return fetch(url).then(read).then(function (u) { return c.put(url, new Response(u, { headers: { 'Content-Type': 'application/octet-stream' } })).catch(function () {}).then(function () { return u; }); });
    });
  });
}
function load() {
  importScripts(BASE + 'ort.wasm.min.js');
  ort.env.wasm.numThreads = 1; ort.env.wasm.wasmPaths = BASE; ort.env.logLevel = 'error';
  var all = FILES.reduce(function (a, f) { return a + f[1]; }, 0) * 1024, base = 0, last = 0;
  var chain = fetch(BASE + 'voices.json').then(function (r) { return r.json(); }).then(function (j) { VMETA = j; });
  FILES.forEach(function (f) {
    chain = chain.then(function () { return get(f[0], function (n) { var p = Math.min(99, Math.floor(100 * (base + n) / all)); if (p > last) { last = p; postMessage({ t: 'progress', p: p }); } }); }).then(function (u) {
      base += f[1] * 1024;
      if (f[0] === 'tokens.json') { TOK = new Map(); JSON.parse(new TextDecoder().decode(u)).forEach(function (x, i) { TOK.set(x[0], [i, x[1]]); TMAX = Math.max(TMAX, x[0].length); }); return; }
      if (f[0] === 'voices.bin') { VOI = new Float32Array(u.buffer, u.byteOffset, u.byteLength / 4); return; }
      return ort.InferenceSession.create(u, { executionProviders: ['wasm'], graphOptimizationLevel: 'all', enableCpuMemArena: true }).then(function (s) { S[f[0].replace('.onnx', '')] = s; });
    });
  });
  return chain;
}
function T(type, data, dims) { return new ort.Tensor(type, data, dims); }
function f32(n, d) { return T('float32', new Float32Array(n), d); }
/* Sentencepiece (Unigram): beste Zerlegung per Viterbi, unbekannte Zeichen als Bytes */
function encode(text) {
  var s = '\u2581' + text.replace(/ /g, '\u2581'), n = s.length, best = new Array(n + 1).fill(-1e9), from = new Array(n + 1), i, l; best[0] = 0;
  for (i = 0; i < n; i++) {
    if (best[i] <= -1e9) continue;
    for (l = 1; l <= TMAX && i + l <= n; l++) { var p = s.substr(i, l), h = TOK.get(p); if (h && h[0] > 259 && best[i] + h[1] > best[i + l]) { best[i + l] = best[i] + h[1]; from[i + l] = [i, [h[0]]]; } }
    if (best[i] - 30 > best[i + 1]) { best[i + 1] = best[i] - 30; from[i + 1] = [i, Array.from(new TextEncoder().encode(s[i])).map(function (b) { return TOK.get('<0x' + (b < 16 ? '0' : '') + b.toString(16).toUpperCase() + '>')[0]; })]; }
  }
  var out = []; for (i = n; i > 0; i = from[i][0]) out = from[i][1].concat(out); return out;
}
function initLM() { var o = {}; for (var i = 0; i < 6; i++) { o['state_' + 3 * i] = T('float32', new Float32Array(2 * N * 1024), [2, 1, N, 16, 64]); o['state_' + (3 * i + 1)] = f32(0, [0]); o['state_' + (3 * i + 2)] = T('int64', new BigInt64Array(1), [1]); } return o; }
var DEC = 'b f1,512,6 b f1,64,2 f1,256,6 b f1,256,2 b f1,128,0 f1,128,5 b f1,128,2 b f1,64,0 f1,64,4 b f1,64,2 b f1,32,0 n i i n i i b f1,512,16 b f1,1,6 b f1,64,2 b f1,32,0 b f1,512,2 b f1,64,4 b f1,128,2 b f1,64,0 b f1,128,5 b f1,256,2 b f1,128,0 b f1,256,6 n i i n i i f1,512,16'.split(' ');
function initDec() {
  var o = {};
  DEC.forEach(function (d, i) {
    var k = 'state_' + i;
    if (d === 'b') o[k] = T('bool', new Uint8Array([1]), [1]);
    else if (d === 'i') o[k] = T('int64', new BigInt64Array(1), [1]);
    else if (d === 'n') o[k] = T('float32', new Float32Array(2 * 8 * 1000 * 64), [2, 1, 8, 1000, 64]);
    else { var q = d.slice(1).split(',').map(Number); o[k] = f32(q[0] * q[1] * q[2], q); }
  });
  return o;
}
function step(sess, inp, st) {
  var q = {}, k; for (k in st) q[k] = st[k]; for (k in inp) q[k] = inp[k];
  return sess.run(q).then(function (r) { var s = {}; for (var k in r) if (k.indexOf('out_state_') === 0) s[k.slice(4)] = r[k]; return [r, s]; });
}
var E0 = function () { return f32(0, [1, 0, 1024]); }, Q0 = function () { return f32(0, [1, 0, 32]); };
async function voiceState(v) {
  if (!VSTATE[v]) { var m = VMETA[v]; VSTATE[v] = (await step(S.lm_main, { sequence: Q0(), text_embeddings: T('float32', VOI.slice(m[0], m[0] + m[1] * 1024), [1, m[1], 1024]) }, initLM()))[1]; }
  return VSTATE[v];
}
function gauss(sd) { var a = 1 - Math.random(), b = Math.random(); return Math.sqrt(-2 * Math.log(a)) * Math.cos(6.283185307 * b) * sd; }
async function say(job) {
  var t0 = performance.now(), text = job.text.replace(/\s+/g, ' ').trim(), words = text.split(' ').length, sent = 0;
  text = text[0].toUpperCase() + text.slice(1); if (!/[.!?]$/.test(text)) text += '.';
  text = '        ' + text;
  var tail = (words <= 4 ? 3 : 1) + 2, ids = encode(text);
  var emb = (await S.text.run({ token_ids: T('int64', BigInt64Array.from(ids.map(BigInt)), [1, ids.length]) })).embeddings;
  var st = (await step(S.lm_main, { sequence: Q0(), text_embeddings: emb }, await voiceState(job.voice)))[1], dst = initDec();
  var x = new Float32Array(32).fill(NaN), max = Math.min(N - VMETA[job.voice][1] - ids.length - 4, Math.round((words * 0.6 + 3) * 12.5)), eos = -1, lat = [];
  for (var i = 0; i < max; i++) {
    if (job.off) return false;
    var r = await step(S.lm_main, { sequence: T('float32', x, [1, 1, 32]), text_embeddings: E0() }, st); st = r[1];
    if (eos < 0 && r[0].eos_logit.data[0] > -4) eos = i;
    if (eos >= 0 && i >= eos + tail) break;
    x = new Float32Array(32); for (var j = 0; j < 32; j++) x[j] = gauss(Math.sqrt(0.6));
    var K = 2; for (var s = 0; s < K; s++) { var d = (await S.lm_flow.run({ c: r[0].conditioning, s: T('float32', new Float32Array([s / K]), [1, 1]), t: T('float32', new Float32Array([(s + 1) / K]), [1, 1]), x: T('float32', x, [1, 32]) })).flow_dir.data, y = new Float32Array(32); for (j = 0; j < 32; j++) y[j] = x[j] + d[j] / K; x = y; }
    lat.push(x);
    if (lat.length >= (sent < 3 ? 1 : 3)) await flush();
  }
  if (lat.length) await flush();
  postMessage({ t: 'done', id: job.id, ms: Math.round(performance.now() - t0), sec: sent * 0.08 });
  return true;
  async function flush() {
    var z = new Float32Array(32 * lat.length); lat.forEach(function (l, i) { z.set(l, 32 * i); });
    var r = await step(S.decoder, { latent: T('float32', z, [1, lat.length, 32]) }, dst); dst = r[1]; sent += lat.length; lat = [];
    var a = new Float32Array(r[0].audio_frame.data); postMessage({ t: 'audio', id: job.id, a: a }, [a.buffer]);
  }
}
async function pump() {
  if (BUSY) return; BUSY = true;
  while (Q.length) {
    CUR = Q.shift();
    try { if (!(await say(CUR)) && !CUR.drop) { postMessage({ t: 'reset', id: CUR.id }); CUR.off = false; Q.push(CUR); } } catch (e) { postMessage({ t: 'err', id: CUR.id, e: String(e && e.message || e).slice(0, 200) }); }
  }
  CUR = null; BUSY = false;
}
self.onmessage = function (e) {
  var m = e.data;
  if (m.t === 'load') load().then(function () { return voiceState('b'); }).then(function () { return say({ id: 'probe', text: 'Hello, are you ready to play?', voice: 'b' }); }).then(function () { postMessage({ t: 'ready' }); pump(); }).catch(function (x) { postMessage({ t: 'fail', e: String(x && x.message || x).slice(0, 300) }); });
  else if (m.t === 'say') {
    var i = Q.findIndex(function (j) { return j.id === m.id; }), old = i >= 0 ? Q.splice(i, 1)[0] : null;
    if (CUR && CUR.id === m.id && !CUR.off) return;
    if (m.now) { Q.unshift(old || m); if (CUR) CUR.off = true; } else Q.push(old || m);
    if (S.lm_main) pump();
  } else if (m.t === 'clear') { Q = []; }
};
