// Build-time patch: turn heic2any's blob-URL Web Worker into an in-page (main-thread) decoder.
// No Worker, no blob: URL, no eval/new Function added by us.
const fs = require("fs");
const src = fs.readFileSync(process.argv[2], "utf8").split("\n");
const wsLine = src.findIndex((l) => l.startsWith('var workerString = "'));
if (wsLine < 0 || !src[wsLine + 1].startsWith("var blob = new Blob([workerString]") || !src[wsLine + 2].startsWith("window.__heic2any__worker = new Worker(URL.createObjectURL(blob));"))
  throw new Error("unexpected heic2any layout");
const literal = src[wsLine].slice('var workerString = '.length).replace(/;\s*$/, "");
const workerCode = JSON.parse(literal);            // the worker source as plain JS text
// remove the two eval-style code generators in emscripten/embind so the decoder also runs under a CSP without 'unsafe-eval'
let workerPatched = workerCode;
const reNamed = /new Function\("body","return function "\+A\+'\(\) \{\\n    "use strict";    return body\.apply\(this, arguments\);\\n\};\\n'\)\(e\)/g;
const nNamed = (workerPatched.match(reNamed) || []).length;
workerPatched = workerPatched.replace(reNamed, '(function(body){var f=function(){return body.apply(this,arguments)};try{Object.defineProperty(f,"name",{value:A})}catch(_){}return f})(e)');
const reDyn = /new Function\("dynCall","rawFunction",i\)\(A,n\)/g;
const nDyn = (workerPatched.match(reDyn) || []).length;
workerPatched = workerPatched.replace(reDyn, '(function(dynCall,rawFunction){return function(){var a=[rawFunction];for(var k=0;k<arguments.length;k++)a.push(arguments[k]);return dynCall.apply(null,a)}})(A,n)');
// embind craftInvokerFunction (minified "xe") builds its invoker from a code string via new_(Function, ...).
// Replace it with Emscripten's own closure-based (DYNAMIC_EXECUTION=0) equivalent. HA = throwBindingError, CA = runDestructors.
{
  const a = workerPatched.indexOf("function xe(A,e,r,i,f){"), b = workerPatched.indexOf("He(Function,d).apply(null,k)}", a);
  if (a < 0 || b < 0) throw new Error("embind invoker not found");
  const xe = 'function xe(A,e,r,i,f){var n=e.length;n<2&&HA("argTypes array size mismatch! Must at least get return value and \'this\' types!");' +
    'var t=null!==e[1]&&null!==r,o=!1,a;for(a=1;a<e.length;++a)if(null!==e[a]&&void 0===e[a].destructorFunction){o=!0;break}' +
    'var c="void"!==e[0].name,x=n-2;var fnc=function(){if(arguments.length!==x)HA("function "+A+" called with "+arguments.length+" arguments, expected "+x+" args!");' +
    'var ds=o?[]:null,args=[f],tw,aw=new Array(x),k;if(t){tw=e[1].toWireType(ds,this);args.push(tw)}' +
    'for(k=0;k<x;++k){aw[k]=e[k+2].toWireType(ds,arguments[k]);args.push(aw[k])}var rv=i.apply(null,args);' +
    'if(o)CA(ds);else for(k=t?1:2;k<e.length;++k){var h=1===k?tw:aw[k-2];null!==e[k].destructorFunction&&e[k].destructorFunction(h)}' +
    'if(c)return e[0].fromWireType(rv)};try{Object.defineProperty(fnc,"name",{value:YA(A)})}catch(_){}return fnc}';
  workerPatched = workerPatched.slice(0, a) + xe + workerPatched.slice(b + "He(Function,d).apply(null,k)}".length);
  if (workerPatched.includes("He(Function")) throw new Error("Function constructor use left");
}
if (/new Function|\beval\(/.test(workerPatched)) throw new Error("eval-style code left in decoder");
console.log("replaced named-function generators:", nNamed, "dynCall generators:", nDyn);
const rest = src[wsLine + 2].slice("window.__heic2any__worker = new Worker(URL.createObjectURL(blob));".length);
const shim = `
window.__heic2any__worker = (function () {
  var handlers = [], onmsg = null;
  function emit(data) { var hs = handlers.slice(); for (var i = 0; i < hs.length; i++) { try { hs[i]({ data: data }); } catch (e) {} } }
  function boot() {
    if (onmsg) return onmsg;
    onmsg = (function (postMessage) {
      var onmessage, libheif, exports, module, define, Module, __ctx = {};
      (function () {
${workerPatched}
      }).call(__ctx);
      libheif = libheif || __ctx.libheif;
      return onmessage;
    })(function (data) { setTimeout(function () { emit(data); }, 0); });
    return onmsg;
  }
  return {
    addEventListener: function (type, fn) { if (type === "message") handlers.push(fn); },
    removeEventListener: function (type, fn) { var i = handlers.indexOf(fn); if (i >= 0) handlers.splice(i, 1); },
    postMessage: function (msg) {
      setTimeout(function () {
        try { boot()({ data: msg }); }
        catch (e) { emit({ id: msg && msg.id, imageDataArr: [], error: "ERR_LIBHEIF " + (e && e.message ? e.message : String(e)) }); }
      }, 0);
    }
  };
})();`;
const out = [...src.slice(0, wsLine), shim + rest, ...src.slice(wsLine + 3)].join("\n");
if (out.includes("__heic2any__worker = new Worker")) throw new Error("worker construction still present");
fs.writeFileSync(process.argv[3], out.replace(/<\/script/gi, "<\\/script"));
console.log("patched", (out.length / 1e6).toFixed(2), "MB");
