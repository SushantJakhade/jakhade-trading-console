// Names a page's scripts use but nothing defines: a typo, or a helper that lives on another page.
// Such a call only fails when someone clicks it, so no page-load test sees it.
//
//   node --expose-internals undefined_names.js < pages.json
//   pages.json: {"/path": {"scripts": ["code", ...], "handlers": ["onclick code", ...]}, ...}
//   prints    : {"/path": ["name", ...], ...} for pages with a problem
//
// Uses the parser that ships inside Node, so there is nothing to install.
const acorn = require('internal/deps/acorn/acorn/dist/acorn');

const NOT_IN_BROWSERS = ['process', 'Buffer', 'global', 'require', 'module', 'exports', 'setImmediate', 'clearImmediate'];
const BROWSER = `window self document location history navigator localStorage sessionStorage alert confirm prompt open close print
  requestAnimationFrame cancelAnimationFrame getComputedStyle getSelection matchMedia innerWidth innerHeight devicePixelRatio
  scrollTo scrollX scrollY screen Image Audio AudioContext Option Node Element HTMLElement SVGElement DOMParser XMLHttpRequest
  FileReader Notification CustomEvent KeyboardEvent MouseEvent PointerEvent IntersectionObserver ResizeObserver
  MutationObserver CSS event arguments undefined LightweightCharts`.split(/\s+/);
const known = new Set([...Object.getOwnPropertyNames(globalThis), ...BROWSER].filter(n => !NOT_IN_BROWSERS.includes(n)));

const isFunction = n => /Function/.test(n.type);
const children = n => Object.entries(n).filter(([k]) => k !== 'type' && k !== 'start' && k !== 'end')
  .flatMap(([, v]) => Array.isArray(v) ? v : [v]).filter(v => v && typeof v.type === 'string');

// Names a pattern binds: a, {a, b: c = 1}, [a, ...rest]
function bound(p) {
  if (!p) return [];
  switch (p.type) {
    case 'Identifier': return [p.name];
    case 'ObjectPattern': return p.properties.flatMap(q => bound(q.type === 'RestElement' ? q.argument : q.value));
    case 'ArrayPattern': return p.elements.flatMap(bound);
    case 'AssignmentPattern': return bound(p.left);
    case 'RestElement': return bound(p.argument);
    default: return [];
  }
}

// `var` anywhere in a function belongs to the whole function.
const vars = n => (n.type === 'VariableDeclaration' && n.kind === 'var' ? n.declarations.flatMap(d => bound(d.id)) : [])
  .concat(children(n).filter(c => !isFunction(c)).flatMap(vars));
const lexical = body => body.flatMap(n =>
  n.type === 'VariableDeclaration' ? n.declarations.flatMap(d => bound(d.id))
    : (n.type === 'FunctionDeclaration' || n.type === 'ClassDeclaration') && n.id ? [n.id.name] : []);

function walk(node, scopes, report) {
  const into = (names, ...nodes) => nodes.filter(Boolean).forEach(n => walk(n, [new Set(names), ...scopes], report));
  const here = n => n && walk(n, scopes, report);
  // Inside a pattern only defaults and computed keys are uses.
  const pattern = p => {
    if (!p) return;
    if (p.type === 'AssignmentPattern') { pattern(p.left); here(p.right); }
    else if (p.type === 'ObjectPattern') p.properties.forEach(q => { if (q.computed) here(q.key); pattern(q.type === 'RestElement' ? q.argument : q.value); });
    else if (p.type === 'ArrayPattern') p.elements.forEach(pattern);
    else if (p.type === 'RestElement') pattern(p.argument);
    else if (p.type !== 'Identifier') here(p);
  };
  if (isFunction(node)) {
    const names = [...node.params.flatMap(bound), ...(node.id ? [node.id.name] : []), ...vars(node.body),
                   ...(node.body.type === 'BlockStatement' ? lexical(node.body.body) : [])];
    const inner = [new Set(names), ...scopes];
    node.params.forEach(p => { if (p.type !== 'Identifier') walk({type: 'Pattern', p}, inner, report); });
    if (node.body.type === 'BlockStatement') node.body.body.forEach(n => walk(n, inner, report)); else walk(node.body, inner, report);
    return;
  }
  switch (node.type) {
    case 'Pattern': return pattern(node.p);
    case 'Identifier': if (!scopes.some(s => s.has(node.name))) report(node.name); return;
    case 'BlockStatement': case 'StaticBlock': return into(lexical(node.body), ...node.body);
    case 'SwitchStatement': here(node.discriminant); return into(lexical(node.cases.flatMap(c => c.consequent)), ...node.cases);
    case 'ForStatement': return into(node.init && node.init.type === 'VariableDeclaration' ? lexical([node.init]) : [], node.init, node.test, node.update, node.body);
    case 'ForInStatement': case 'ForOfStatement':
      return into(node.left.type === 'VariableDeclaration' ? lexical([node.left]) : [], node.left, node.right, node.body);
    case 'CatchClause': return into(bound(node.param), node.body);
    case 'VariableDeclaration': return node.declarations.forEach(d => { pattern(d.id); here(d.init); });
    case 'MemberExpression': here(node.object); if (node.computed) here(node.property); return;
    case 'Property': case 'MethodDefinition': case 'PropertyDefinition': if (node.computed) here(node.key); return here(node.value);
    case 'LabeledStatement': return here(node.body);
    case 'BreakStatement': case 'ContinueStatement': case 'MetaProperty': return;
    case 'UnaryExpression': if (node.operator === 'typeof' && node.argument.type === 'Identifier') return; return here(node.argument);
    default: children(node).forEach(here);
  }
}

// window.name = … defines a global too, also as root.name inside (function (root) { … })(window).
const onWindow = n => (n.type === 'AssignmentExpression' && n.left.type === 'MemberExpression' && !n.left.computed && ['window', 'root'].includes(n.left.object.name)
  ? [n.left.property.name] : []).concat(children(n).flatMap(onWindow));

function check({scripts, handlers}) {
  const parse = code => acorn.parse(code, {ecmaVersion: 'latest', allowAwaitOutsideFunction: true, allowReturnOutsideFunction: true});
  const trees = scripts.map(parse);
  const page = new Set(trees.flatMap(t => [...lexical(t.body), ...vars(t), ...onWindow(t)]));
  const missing = new Set();
  trees.forEach(t => t.body.forEach(n => walk(n, [page, known], name => missing.add(name))));
  for (const code of handlers) {
    let tree;
    try { tree = parse(code); } catch { continue; }              // assembled from pieces: not whole code
    tree.body.forEach(n => walk(n, [page, known], name => missing.add(name)));
  }
  return [...missing].sort();
}

if (require('path').basename(process.argv[1] || '') === 'undefined_names.js') {
  const pages = JSON.parse(require('fs').readFileSync(0, 'utf8')), out = {};
  for (const [path, page] of Object.entries(pages)) { const names = check(page); if (names.length) out[path] = names; }
  console.log(JSON.stringify(out));
}
