(function () {
  'use strict';

  var BLOCK_TAGS = {
    address: 1, article: 1, aside: 1, blockquote: 1, br: 1, dd: 1, div: 1,
    dl: 1, dt: 1, fieldset: 1, figcaption: 1, figure: 1, footer: 1, form: 1,
    h1: 1, h2: 1, h3: 1, h4: 1, h5: 1, h6: 1, header: 1, hr: 1, li: 1,
    main: 1, nav: 1, ol: 1, p: 1, pre: 1, section: 1, table: 1, tbody: 1,
    td: 1, tfoot: 1, th: 1, thead: 1, tr: 1, ul: 1
  };
  var VOID_TAGS = {
    area: 1, base: 1, br: 1, col: 1, embed: 1, hr: 1, img: 1, input: 1,
    link: 1, meta: 1, param: 1, source: 1, track: 1, wbr: 1
  };
  var JS_TYPES = {
    '': 1,
    'text/javascript': 1,
    'application/javascript': 1,
    'application/ecmascript': 1,
    'text/ecmascript': 1
  };

  var documentNode = null;
  var documentElement = null;
  var headElement = null;
  var bodyElement = null;
  var locationValue = null;
  var timerQueue = [];
  var timerId = 0;
  var scriptCount = 0;
  var nodeCount = 0;
  var MAX_TIMERS = 1024;
  var MAX_SCRIPTS = 256;
  var interactiveMode = false;
  var channelRegistry = null;
  var pendingDownloads = [];
  var pendingOpened = [];

  function isText(node) {
    return node && node.nodeType === 3;
  }

  function htmlEscape(value) {
    var text = String(value);
    if (text.indexOf('&') < 0 && text.indexOf('<') < 0 && text.indexOf('>') < 0) return text;
    return text.replace(/[&<>]/g, function (ch) {
      return ch === '&' ? '&amp;' : ch === '<' ? '&lt;' : '&gt;';
    });
  }

  function attrEscape(value) {
    var text = String(value);
    if (text.indexOf('&') < 0 && text.indexOf('<') < 0 && text.indexOf('>') < 0 && text.indexOf('"') < 0) return text;
    return text.replace(/[&<>"]/g, function (ch) {
      return ch === '&' ? '&amp;' : ch === '<' ? '&lt;' : ch === '>' ? '&gt;' : '&quot;';
    });
  }

  function TextNode(data, parent) {
    this.nodeType = 3;
    this.nodeName = '#text';
    this.tagName = '#text';
    this.data = String(data);
    this.parentNode = parent || null;
    this.childNodes = [];
  }

  function Element(tag, attrs, parent) {
    this.nodeType = 1;
    this._tag = String(tag || 'div').toLowerCase();
    this.attributes = attrs || {};
    this.childNodes = [];
    this.parentNode = parent || null;
    this.__order = ++nodeCount;
  }

  Object.defineProperty(Element.prototype, 'tagName', {
    get: function () { return this._tag.toUpperCase(); }
  });
  Object.defineProperty(Element.prototype, 'nodeName', {
    get: function () { return this._tag.toUpperCase(); }
  });

  Object.defineProperty(Element.prototype, 'id', {
    get: function () { return this.getAttribute('id') || ''; },
    set: function (value) { this.setAttribute('id', value); }
  });
  Object.defineProperty(Element.prototype, 'className', {
    get: function () { return this.getAttribute('class') || ''; },
    set: function (value) { this.setAttribute('class', value); }
  });
  function reflectProperty(property, attribute) {
    Object.defineProperty(Element.prototype, property, {
      get: function () { var value = this.getAttribute(attribute); return value === null ? '' : value; },
      set: function (value) { this.setAttribute(attribute, String(value)); }
    });
  }
  reflectProperty('href', 'href');
  reflectProperty('download', 'download');
  reflectProperty('target', 'target');
  reflectProperty('rel', 'rel');
  reflectProperty('src', 'src');
  reflectProperty('name', 'name');
  reflectProperty('type', 'type');
  reflectProperty('placeholder', 'placeholder');
  reflectProperty('action', 'action');
  reflectProperty('method', 'method');
  Object.defineProperty(Element.prototype, 'children', {
    get: function () {
      var out = [];
      for (var i = 0; i < this.childNodes.length; i++) {
        if (this.childNodes[i].nodeType === 1) out.push(this.childNodes[i]);
      }
      return out;
    }
  });
  Object.defineProperty(Element.prototype, 'firstChild', {
    get: function () { return this.childNodes.length ? this.childNodes[0] : null; }
  });
  Object.defineProperty(Element.prototype, 'lastChild', {
    get: function () { return this.childNodes.length ? this.childNodes[this.childNodes.length - 1] : null; }
  });
  Object.defineProperty(Element.prototype, 'parentElement', {
    get: function () { return this.parentNode && this.parentNode.nodeType === 1 ? this.parentNode : null; }
  });
  Object.defineProperty(Element.prototype, 'textContent', {
    get: function () { return textContentOf(this); },
    set: function (value) {
      this.childNodes = [];
      if (value !== null && value !== undefined && String(value) !== '') {
        var child = new TextNode(value, this);
        this.childNodes.push(child);
      }
    }
  });
  Object.defineProperty(Element.prototype, 'innerText', {
    get: function () { return renderText(this); },
    set: function (value) {
      this.childNodes = [];
      if (value !== null && value !== undefined && String(value) !== '') {
        var child = new TextNode(value, this);
        this.childNodes.push(child);
      }
    }
  });
  Object.defineProperty(Element.prototype, 'innerHTML', {
    get: function () { return innerHTMLOf(this); },
    set: function (value) { replaceInnerHTML(this, value); }
  });
  Object.defineProperty(Element.prototype, 'outerHTML', {
    get: function () { return serializeNode(this); }
  });
  Object.defineProperty(Element.prototype, 'classList', {
    get: function () { return classListFor(this); }
  });
  Object.defineProperty(Element.prototype, 'dataset', {
    get: function () { return datasetFor(this); }
  });

  Object.defineProperty(Element.prototype, 'hidden', {
    get: function () { return this.hasAttribute('hidden'); },
    set: function (value) {
      if (value) this.setAttribute('hidden', '');
      else this.removeAttribute('hidden');
    }
  });
  Object.defineProperty(Element.prototype, 'value', {
    get: function () {
      if (this.__value !== undefined) return this.__value;
      return this.hasAttribute('value') ? this.getAttribute('value') : '';
    },
    set: function (value) {
      this.__value = String(value === null || value === undefined ? '' : value);
    }
  });
  Object.defineProperty(Element.prototype, 'checked', {
    get: function () {
      return this.__checked !== undefined ? this.__checked : this.hasAttribute('checked');
    },
    set: function (value) { this.__checked = Boolean(value); }
  });
  Element.prototype.after = function () {
    var parent = this.parentNode;
    if (!parent) return;
    var index = parent.childNodes.indexOf(this);
    if (index < 0) return;
    for (var i = 0; i < arguments.length; i++) {
      var node = arguments[i];
      if (!node || typeof node !== 'object') node = new TextNode(String(node), parent);
      if (node.parentNode) node.parentNode.removeChild(node);
      node.parentNode = parent;
      parent.childNodes.splice(index + 1 + i, 0, node);
    }
  };
  Element.prototype.focus = function () {};
  Element.prototype.blur = function () {};

  function eventBag(node) {
    if (!node.__listeners) node.__listeners = Object.create(null);
    return node.__listeners;
  }
  function addListener(type, listener) {
    if (typeof listener !== 'function') return;
    var bag = eventBag(this);
    var list = bag[type] || (bag[type] = []);
    if (list.indexOf(listener) < 0) list.push(listener);
  }
  function removeListener(type, listener) {
    var bag = this.__listeners;
    if (!bag) return;
    var list = bag[type];
    if (!list) return;
    var index = list.indexOf(listener);
    if (index >= 0) list.splice(index, 1);
  }
  function makeEvent(type, target, bubbles) {
    return {
      type: type,
      target: target,
      currentTarget: target,
      bubbles: bubbles !== false,
      defaultPrevented: false,
      propagationStopped: false,
      preventDefault: function () { this.defaultPrevented = true; },
      stopPropagation: function () { this.propagationStopped = true; }
    };
  }
  function dispatchEventOn(node, event) {
    var path = [];
    var current = node;
    while (current) {
      path.push(current);
      current = current.parentNode;
    }
    if (documentNode && path.indexOf(documentNode) < 0) path.push(documentNode);
    for (var i = 0; i < path.length; i++) {
      var target = path[i];
      var bag = target.__listeners;
      if (!bag) continue;
      var list = bag[event.type];
      if (!list || !list.length) continue;
      var copy = list.slice();
      for (var j = 0; j < copy.length; j++) {
        event.currentTarget = target;
        copy[j].call(target, event);
      }
      if (event.propagationStopped || event.bubbles === false) break;
    }
    return !event.defaultPrevented;
  }
  Element.prototype.addEventListener = addListener;
  Element.prototype.removeEventListener = removeListener;
  Element.prototype.dispatchEvent = function (event) {
    return dispatchEventOn(this, event);
  };
  Element.prototype.closest = function (selector) {
    var node = this;
    while (node && node.nodeType === 1) {
      if (matchesCompound(node, selector)) return node;
      node = node.parentNode;
    }
    return null;
  };
  Element.prototype.click = function () {
    dispatchEventOn(this, makeEvent('click', this));
    if (this._tag === 'a') {
      var href = this.getAttribute('href');
      if (href !== null) {
        var record = {
          href: href,
          download: this.getAttribute('download'),
          target: this.getAttribute('target')
        };
        if (record.target === '_blank') pendingOpened.push(record);
        else if (record.download !== null) pendingDownloads.push(record);
      }
    }
  };

  Element.prototype.getAttribute = function (name) {
    var key = String(name).toLowerCase();
    return Object.prototype.hasOwnProperty.call(this.attributes, key) ? this.attributes[key] : null;
  };
  Element.prototype.setAttribute = function (name, value) {
    this.attributes[String(name).toLowerCase()] = String(value);
  };
  Element.prototype.hasAttribute = function (name) {
    return Object.prototype.hasOwnProperty.call(this.attributes, String(name).toLowerCase());
  };
  Element.prototype.removeAttribute = function (name) {
    delete this.attributes[String(name).toLowerCase()];
  };
  Element.prototype.appendChild = function (child) {
    if (child && child.parentNode) child.parentNode.removeChild(child);
    this.childNodes.push(child);
    child.parentNode = this;
    return child;
  };
  Element.prototype.insertBefore = function (child, reference) {
    var index = this.childNodes.indexOf(reference);
    if (index < 0) return this.appendChild(child);
    if (child.parentNode) child.parentNode.removeChild(child);
    this.childNodes.splice(index, 0, child);
    child.parentNode = this;
    return child;
  };
  Element.prototype.removeChild = function (child) {
    var index = this.childNodes.indexOf(child);
    if (index >= 0) this.childNodes.splice(index, 1);
    if (child) child.parentNode = null;
    return child;
  };
  Element.prototype.replaceChild = function (child, old) {
    var index = this.childNodes.indexOf(old);
    if (index < 0) return this.appendChild(child);
    if (child.parentNode) child.parentNode.removeChild(child);
    this.childNodes[index] = child;
    child.parentNode = this;
    old.parentNode = null;
    return old;
  };
  Element.prototype.remove = function () {
    if (this.parentNode) this.parentNode.removeChild(this);
  };
  Element.prototype.matches = function (selector) {
    return matchesCompound(this, selector);
  };
  Element.prototype.querySelector = function (selector) {
    var matches = queryAll(this, selector);
    return matches.length ? matches[0] : null;
  };
  Element.prototype.querySelectorAll = function (selector) {
    return queryAll(this, selector);
  };
  Element.prototype.getElementsByTagName = function (tag) {
    var wanted = String(tag).toLowerCase();
    var all = descendants(this);
    if (wanted === '*') return all.filter(function (node) { return node.nodeType === 1; });
    return all.filter(function (node) { return node.nodeType === 1 && node._tag === wanted; });
  };
  Element.prototype.getElementsByClassName = function (name) {
    var wanted = String(name);
    return descendants(this).filter(function (node) {
      if (node.nodeType !== 1) return false;
      var classes = (node.getAttribute('class') || '').split(/\s+/);
      return classes.indexOf(wanted) >= 0;
    });
  };

  function textContentOf(node) {
    if (node.nodeType === 3) return node.data;
    var out = '';
    if (node.childNodes) {
      for (var i = 0; i < node.childNodes.length; i++) out += textContentOf(node.childNodes[i]);
    }
    return out;
  }

  function renderText(node) {
    if (node.nodeType === 3) return node.data;
    var out = '';
    var block = node.nodeType === 1 && BLOCK_TAGS[node._tag] === 1;
    var children = node.childNodes;
    if (children) {
      for (var i = 0; i < children.length; i++) {
        var child = children[i];
        if (child.nodeType === 3) {
          out += child.data;
          continue;
        }
        var childBlock = child.nodeType === 1 && BLOCK_TAGS[child._tag] === 1;
        var before = out.length;
        out += renderText(child);
        if (childBlock && out.length > before && out.charAt(out.length - 1) !== '\n') {
          out += '\n';
        }
      }
    }
    if (block && out.length && out.charAt(out.length - 1) !== '\n') {
      out += '\n';
    }
    return out;
  }

  function innerHTMLOf(node) {
    var out = '';
    for (var i = 0; i < node.childNodes.length; i++) out += serializeNode(node.childNodes[i]);
    return out;
  }

  function serializeNode(node) {
    if (node.nodeType === 3) return htmlEscape(node.data);
    var out = '<' + node._tag;
    var keys = Object.keys(node.attributes);
    if (keys.length > 1) keys.sort();
    for (var i = 0; i < keys.length; i++) {
      out += ' ' + keys[i] + '="' + attrEscape(node.attributes[keys[i]]) + '"';
    }
    out += '>';
    if (VOID_TAGS[node._tag]) return out;
    for (var j = 0; j < node.childNodes.length; j++) {
      var child = node.childNodes[j];
      out += child.nodeType === 3 ? htmlEscape(child.data) : serializeNode(child);
    }
    return out + '</' + node._tag + '>';
  }

  function replaceInnerHTML(node, value) {
    var fragment = String(value === null || value === undefined ? '' : value);
    var raw = globalThis.__ob_parse_fragment(fragment);
    var parsed = JSON.parse(raw);
    if (parsed && parsed.__error) throw new Error(parsed.__error);
    var children = Array.isArray(parsed) ? parsed : [];
    node.childNodes = [];
    for (var i = 0; i < children.length; i++) {
      var child = buildNode(children[i], node);
      node.childNodes.push(child);
    }
  }

  function classListFor(element) {
    function values() {
      var raw = element.getAttribute('class') || '';
      return raw.split(/\s+/).filter(function (item) { return item.length > 0; });
    }
    function write(items) {
      element.setAttribute('class', items.join(' '));
    }
    return {
      add: function (name) {
        var items = values();
        if (items.indexOf(name) < 0) items.push(name);
        write(items);
      },
      remove: function (name) {
        write(values().filter(function (item) { return item !== name; }));
      },
      contains: function (name) { return values().indexOf(name) >= 0; },
      toggle: function (name, force) {
        var present = values().indexOf(name) >= 0;
        var wanted = force === undefined ? !present : Boolean(force);
        if (wanted && !present) this.add(name);
        if (!wanted && present) this.remove(name);
        return wanted;
      },
      toString: function () { return values().join(' '); }
    };
  }

  function datasetFor(element) {
    return new Proxy({}, {
      get: function (_target, key) {
        if (typeof key !== 'string') return undefined;
        var name = 'data-' + key.replace(/[A-Z]/g, function (letter) { return '-' + letter.toLowerCase(); });
        var value = element.getAttribute(name);
        return value === null ? undefined : value;
      },
      set: function (_target, key, value) {
        if (typeof key !== 'string') return false;
        var name = 'data-' + key.replace(/[A-Z]/g, function (letter) { return '-' + letter.toLowerCase(); });
        element.setAttribute(name, String(value));
        return true;
      },
      has: function (_target, key) { return typeof key === 'string' && element.hasAttribute('data-' + key); },
      deleteProperty: function (_target, key) {
        if (typeof key === 'string') element.removeAttribute('data-' + key);
        return true;
      }
    });
  }

  function buildNode(value, parent) {
    if (typeof value === 'string') return new TextNode(value, parent);
    if (!value || typeof value !== 'object') return new TextNode('', parent);
    var element = new Element(value[0] || 'div', value[1] || {}, parent);
    var children = value[2] || [];
    for (var i = 0; i < children.length; i++) {
      element.childNodes.push(buildNode(children[i], element));
    }
    return element;
  }

  function descendants(root) {
    var out = [];
    function visit(node) {
      if (node.childNodes) {
        for (var i = 0; i < node.childNodes.length; i++) {
          var child = node.childNodes[i];
          out.push(child);
          visit(child);
        }
      }
    }
    visit(root);
    return out;
  }

  function countDescendants(root) {
    var total = 0;
    var children = root.childNodes;
    if (!children) return 0;
    for (var i = 0; i < children.length; i++) total += 1 + countDescendants(children[i]);
    return total;
  }

  function findFirstByTag(root, tag) {
    var children = root.childNodes;
    if (!children) return null;
    for (var i = 0; i < children.length; i++) {
      var child = children[i];
      if (child.nodeType === 1 && child._tag === tag) return child;
      var nested = findFirstByTag(child, tag);
      if (nested) return nested;
    }
    return null;
  }

  function collectByTag(root, tag, out) {
    var children = root.childNodes;
    if (!children) return out;
    for (var i = 0; i < children.length; i++) {
      var child = children[i];
      if (child.nodeType === 1 && child._tag === tag) out.push(child);
      collectByTag(child, tag, out);
    }
    return out;
  }

  var selectorCache = null;

  function compileCached(text) {
    if (selectorCache === null) return compilePart(text);
    if (Object.prototype.hasOwnProperty.call(selectorCache, text)) return selectorCache[text];
    var compiled = compilePart(text);
    selectorCache[text] = compiled;
    return compiled;
  }

  function compilePart(text) {
    var nots = null;
    var notStart = text.indexOf(':not(');
    while (notStart >= 0) {
      var depth = 0;
      var notEnd = -1;
      for (var cursor = notStart + 5; cursor < text.length; cursor++) {
        var ch = text.charAt(cursor);
        if (ch === '(') depth++;
        else if (ch === ')') {
          if (depth === 0) { notEnd = cursor; break; }
          depth--;
        }
      }
      if (notEnd < 0) throw new Error('invalid :not selector: ' + text);
      var inner = text.slice(notStart + 5, notEnd);
      if (!inner) throw new Error('empty :not selector: ' + text);
      if (nots === null) nots = [];
      nots.push(compilePart(inner));
      text = text.slice(0, notStart) + text.slice(notEnd + 1);
      notStart = text.indexOf(':not(');
    }
    var checked = false;
    if (text.indexOf(':checked') >= 0) {
      checked = true;
      text = text.replace(/:checked/g, '');
    }
    if (/[>+~,:]/.test(text)) throw new Error('unsupported selector combinator: ' + text);
    var part = { tag: null, ids: null, classes: null, attrs: null, checked: checked, not: nots };
    var index = 0;
    var tagEnd = 0;
    while (tagEnd < text.length && '#.['.indexOf(text.charAt(tagEnd)) < 0) tagEnd++;
    if (tagEnd > 0) {
      var tag = text.slice(0, tagEnd).toLowerCase();
      if (tag !== '' && tag !== '*') part.tag = tag;
    }
    index = tagEnd;
    while (index < text.length) {
      var marker = text.charAt(index);
      if (marker === '#') {
        var idStart = index + 1;
        index = idStart;
        while (index < text.length && '#.['.indexOf(text.charAt(index)) < 0) index++;
        if (part.ids === null) part.ids = [];
        part.ids.push(text.slice(idStart, index));
      } else if (marker === '.') {
        var classStart = index + 1;
        index = classStart;
        while (index < text.length && '#.['.indexOf(text.charAt(index)) < 0) index++;
        if (part.classes === null) part.classes = [];
        part.classes.push(text.slice(classStart, index));
      } else if (marker === '[') {
        var close = text.indexOf(']', index + 1);
        if (close < 0) throw new Error('invalid attribute selector: ' + text);
        var body = text.slice(index + 1, close);
        var eq = body.indexOf('=');
        if (part.attrs === null) part.attrs = [];
        if (eq < 0) {
          part.attrs.push([body.trim().toLowerCase(), null]);
        } else {
          var name = body.slice(0, eq).trim().toLowerCase();
          var expected = body.slice(eq + 1).trim().replace(/^['"]|['"]$/g, '');
          part.attrs.push([name, expected]);
        }
        index = close + 1;
      } else {
        throw new Error('unsupported selector token: ' + marker);
      }
    }
    return part;
  }

  function matchPart(element, part) {
    if (part.checked && element.checked !== true) return false;
    if (part.not !== null) {
      for (var n = 0; n < part.not.length; n++) {
        if (matchPart(element, part.not[n])) return false;
      }
    }
    if (part.tag !== null && element._tag !== part.tag) return false;
    var attrs = element.attributes;
    if (part.ids !== null) {
      var id = Object.prototype.hasOwnProperty.call(attrs, 'id') ? attrs.id : null;
      for (var i = 0; i < part.ids.length; i++) {
        if (id !== part.ids[i]) return false;
      }
    }
    if (part.classes !== null) {
      var classValue = Object.prototype.hasOwnProperty.call(attrs, 'class') ? attrs.class : '';
      var classTokens = (classValue || '').split(/\s+/);
      for (var c = 0; c < part.classes.length; c++) {
        if (classTokens.indexOf(part.classes[c]) < 0) return false;
      }
    }
    if (part.attrs !== null) {
      for (var a = 0; a < part.attrs.length; a++) {
        var name = part.attrs[a][0];
        var expected = part.attrs[a][1];
        if (expected === null) {
          if (!Object.prototype.hasOwnProperty.call(attrs, name)) return false;
        } else if (!Object.prototype.hasOwnProperty.call(attrs, name) || attrs[name] !== expected) {
          return false;
        }
      }
    }
    return true;
  }

  function matchesCompound(element, part) {
    if (!element || element.nodeType !== 1) return false;
    var text = String(part).trim();
    if (!text || text === '*') return true;
    return matchPart(element, compileCached(text));
  }

  function collectMatches(node, part, state, seen, out) {
    var children = node.childNodes;
    if (!children) return;
    for (var i = 0; i < children.length; i++) {
      var child = children[i];
      if (child.nodeType === 3) continue;
      if (child.nodeType === 1) {
        if (state.compiled === null) state.compiled = compileCached(part);
        if ((seen === null || !seen[child.__order]) && matchPart(child, state.compiled)) {
          if (seen !== null) seen[child.__order] = true;
          out.push(child);
        }
      }
      if (child.childNodes && child.childNodes.length) collectMatches(child, part, state, seen, out);
    }
  }

  function queryAll(root, selector) {
    var text = String(selector || '').trim();
    if (!text) return [];
    var parts = text.split(/\s+/);
    var current = [root];
    for (var c = 0; c < parts.length; c++) {
      var next = [];
      var state = { compiled: null };
      var seen = current.length > 1 ? {} : null;
      for (var r = 0; r < current.length; r++) {
        collectMatches(current[r], parts[c], state, seen, next);
      }
      if (next.length > 1) next.sort(function (left, right) { return left.__order - right.__order; });
      current = next;
    }
    return current;
  }

  function makeLocation(href) {
    var parsed = String(href);
    var match = parsed.match(/^([a-zA-Z][a-zA-Z0-9+.-]*):\/\/([^\/?#]*)([^?#]*)(\?[^#]*)?(#.*)?$/);
    if (!match) {
      return { href: parsed, protocol: '', host: '', hostname: '', pathname: parsed, search: '', hash: '', origin: '' };
    }
    return {
      href: parsed,
      protocol: match[1] + ':',
      host: match[2],
      hostname: match[2].split(':')[0],
      pathname: match[3] || '/',
      search: match[4] || '',
      hash: match[5] || '',
      origin: match[1] + '://' + match[2]
    };
  }

  function makeDocument(rootValue, href) {
    var doc = {
      nodeType: 9,
      nodeName: '#document',
      childNodes: [],
      parentNode: null,
      readyState: 'loading',
      currentScript: null,
      location: makeLocation(href),
      documentElement: null,
      head: null,
      body: null
    };
    var children = Array.isArray(rootValue) ? (rootValue[2] || []) : [];
    for (var i = 0; i < children.length; i++) {
      var child = buildNode(children[i], doc);
      doc.childNodes.push(child);
      if (child.nodeType === 1 && child._tag === 'html' && !doc.documentElement) doc.documentElement = child;
    }
    doc.documentElement = doc.documentElement || findFirstByTag(doc, 'html');
    doc.head = doc.documentElement ? findFirstByTag(doc.documentElement, 'head') : null;
    doc.body = doc.documentElement ? findFirstByTag(doc.documentElement, 'body') : null;
    if (!doc.body) doc.body = findFirstByTag(doc, 'body');
    Object.defineProperty(doc, 'title', {
      get: function () {
        var title = findFirstByTag(doc, 'title');
        return title ? textContentOf(title).trim() : '';
      },
      set: function (value) {
        var title = findFirstByTag(doc, 'title');
        if (!title) {
          title = new Element('title', {}, doc.head || doc.documentElement || doc);
          (doc.head || doc.documentElement || doc).appendChild(title);
        }
        title.textContent = value;
      }
    });
    Object.defineProperty(doc, 'documentURI', { get: function () { return href; } });
    Object.defineProperty(doc, 'URL', { get: function () { return href; } });
    Object.defineProperty(doc, 'baseURI', { get: function () { return href; } });
    return doc;
  }

  function findElementById(root, wanted) {
    var children = root.childNodes;
    if (!children) return null;
    for (var i = 0; i < children.length; i++) {
      var child = children[i];
      if (child.nodeType === 1) {
        if (child.getAttribute('id') === wanted) return child;
        var nested = findElementById(child, wanted);
        if (nested) return nested;
      }
    }
    return null;
  }

  function attachDocumentMethods(doc) {
    doc.getElementById = function (id) {
      return findElementById(doc, String(id));
    };
    doc.querySelector = function (selector) {
      var values = queryAll(doc, selector);
      return values.length ? values[0] : null;
    };
    doc.querySelectorAll = function (selector) { return queryAll(doc, selector); };
    doc.getElementsByTagName = function (tag) {
      var wanted = String(tag).toLowerCase();
      return descendants(doc).filter(function (node) {
        return node.nodeType === 1 && (wanted === '*' || node._tag === wanted);
      });
    };
    doc.getElementsByClassName = function (name) {
      var wanted = String(name);
      return descendants(doc).filter(function (node) {
        return node.nodeType === 1 && (node.getAttribute('class') || '').split(/\s+/).indexOf(wanted) >= 0;
      });
    };
    doc.createElement = function (tag) { return new Element(tag, {}, null); };
    doc.createTextNode = function (value) { return new TextNode(value, null); };
    doc.createDocumentFragment = function () { return new Element('#fragment', {}, null); };
    doc.write = function () { throw new Error('document.write is not supported by the lightweight DOM'); };
    doc.writeln = function () { throw new Error('document.writeln is not supported by the lightweight DOM'); };
    doc.addEventListener = addListener;
    doc.removeEventListener = removeListener;
    doc.dispatchEvent = function (event) { return dispatchEventOn(doc, event); };
  }

  function valueThenable(value) {
    return {
      then: function (fulfilled, rejected) {
        try {
          var next = fulfilled ? fulfilled(value) : value;
          if (next && typeof next.then === 'function') return next;
          return valueThenable(next);
        } catch (error) {
          if (rejected) {
            var recovered = rejected(error);
            if (recovered && typeof recovered.then === 'function') return recovered;
            return valueThenable(recovered);
          }
          throw error;
        }
      },
      catch: function (rejected) {
        return valueThenable(value);
      },
      finally: function (callback) {
        if (callback) callback();
        return valueThenable(value);
      }
    };
  }

  function responseFor(payload) {
    return {
      ok: payload.status >= 200 && payload.status < 400,
      status: payload.status,
      statusText: '',
      url: payload.url,
      redirected: payload.url !== locationValue.href,
      headers: {
        get: function (name) {
          var headers = payload.headers || {};
          var key = String(name).toLowerCase();
          return Object.prototype.hasOwnProperty.call(headers, key) ? headers[key] : null;
        }
      },
      text: function () { return valueThenable(payload.body || ''); },
      json: function () { return valueThenable(JSON.parse(payload.body || 'null')); },
      clone: function () { return responseFor(payload); }
    };
  }

  function httpShim(method, url, body, headers) {
    var payload;
    if (typeof globalThis.__ob_fetch_ex === 'function') {
      var init = {
        method: String(method || 'GET').toUpperCase(),
        body: body === undefined || body === null ? '' : String(body),
        headers: headers || {}
      };
      payload = JSON.parse(globalThis.__ob_fetch_ex(String(url), locationValue.href, JSON.stringify(init)));
    } else {
      payload = JSON.parse(globalThis.__ob_fetch(String(url), locationValue.href));
    }
    if (payload && payload.__error) throw new Error(payload.__error);
    if (!payload.ok) throw new Error(payload.error || 'fetch failed');
    return payload;
  }

  function fetchShim(input, init) {
    var target = String(input && input.url ? input.url : input);
    var method = init && init.method ? init.method : 'GET';
    var body = init && init.body !== undefined && init.body !== null ? init.body : '';
    var headers = init && init.headers ? init.headers : {};
    var payload = httpShim(method, target, body, headers);
    return valueThenable(responseFor(payload));
  }

  function scheduleTimer(callback, delay) {
    var id = ++timerId;
    var wait = Number(delay);
    if (!isFinite(wait) || wait < 0) wait = 0;
    timerQueue.push({ id: id, callback: callback, due: Date.now() + wait, cancelled: false });
    return id;
  }

  function cancelTimer(id) {
    for (var i = 0; i < timerQueue.length; i++) {
      if (timerQueue[i].id === id) timerQueue[i].cancelled = true;
    }
  }

  function flushTimers() {
    var ran = 0;
    while (timerQueue.length && ran < MAX_TIMERS) {
      var entry = timerQueue.shift();
      ran++;
      if (!entry.cancelled && typeof entry.callback === 'function') entry.callback();
    }
    if (timerQueue.length) throw new Error('lightweight DOM timer limit exceeded');
  }

  function nextTimerDue() {
    var best = null;
    for (var i = 0; i < timerQueue.length; i++) {
      if (timerQueue[i].cancelled) continue;
      if (best === null || timerQueue[i].due < best) best = timerQueue[i].due;
    }
    return best;
  }

  function runDueTimers(now) {
    var kept = [];
    for (var k = 0; k < timerQueue.length; k++) {
      if (!timerQueue[k].cancelled) kept.push(timerQueue[k]);
    }
    timerQueue = kept;
    var ran = 0;
    while (ran < MAX_TIMERS) {
      var picked = -1;
      for (var i = 0; i < timerQueue.length; i++) {
        if (timerQueue[i].due <= now && (picked < 0 || timerQueue[i].due < timerQueue[picked].due)) picked = i;
      }
      if (picked < 0) break;
      var chosen = timerQueue.splice(picked, 1)[0];
      ran++;
      if (typeof chosen.callback === 'function') chosen.callback();
    }
    return ran;
  }

  function runScripts(doc) {
    var scripts = collectByTag(doc, 'script', []);
    for (var i = 0; i < scripts.length; i++) {
      if (scriptCount >= MAX_SCRIPTS) throw new Error('lightweight DOM script limit exceeded');
      var script = scripts[i];
      var type = (script.getAttribute('type') || '').trim().toLowerCase();
      if (type === 'module') throw new Error('module scripts are not supported by the lightweight DOM');
      if (!JS_TYPES[type]) continue;
      var code = '';
      var src = script.getAttribute('src');
      if (src) {
        var raw = globalThis.__ob_fetch(src, locationValue.href);
        var payload = JSON.parse(raw);
        if (payload && payload.__error) throw new Error(payload.__error);
        if (!payload.ok) throw new Error(payload.error || 'script fetch failed');
        code = payload.body || '';
      } else {
        code = textContentOf(script);
      }
      if (!code.trim()) continue;
      doc.currentScript = script;
      try {
        (0, eval)(code);
      } catch (error) {
        throw new Error('script ' + (i + 1) + ' failed: ' + error);
      }
      doc.currentScript = null;
      scriptCount++;
    }
    if (!interactiveMode) flushTimers();
    doc.readyState = 'complete';
  }

  function extract(selector, format) {
    var chosen = selector ? queryAll(documentNode, selector) : [];
    var domNodes = countDescendants(documentNode);
    if (format === 'json' && selector) {
      var simpleAttrs = true;
      var itemJson = '[';
      for (var item = 0; item < chosen.length; item++) {
        var node = chosen[item];
        var attrsSource = node.attributes || {};
        var keys = Object.keys(attrsSource);
        for (var ks = 0; ks < keys.length; ks++) {
          if (typeof attrsSource[keys[ks]] !== 'string') simpleAttrs = false;
        }
        if (!simpleAttrs) break;
        if (item > 0) itemJson += ',';
        var attrsJson = '{';
        var written = 0;
        for (var ka = 0; ka < keys.length; ka++) {
          if (keys[ka] === '__proto__') continue;
          if (written > 0) attrsJson += ',';
          attrsJson += JSON.stringify(keys[ka]) + ':' + JSON.stringify(attrsSource[keys[ka]]);
          written++;
        }
        attrsJson += '}';
        itemJson += '{"text":' + JSON.stringify(renderText(node).trim()) +
          ',"html":' + JSON.stringify(serializeNode(node)) +
          ',"attributes":' + attrsJson + '}';
      }
      if (simpleAttrs) {
        itemJson += ']';
        return '{"content":' + itemJson +
          ',"title":' + JSON.stringify(documentNode.title) +
          ',"scripts_executed":' + scriptCount +
          ',"dom_nodes":' + domNodes + '}';
      }
    }
    var content;
    if (format === 'json') {
      if (!selector) {
        content = renderText(bodyElement || documentElement || documentNode);
      } else {
        content = chosen.map(function (node) {
          var attrs = {};
          var keys = Object.keys(node.attributes || {});
          for (var i = 0; i < keys.length; i++) attrs[keys[i]] = node.attributes[keys[i]];
          return {
            text: renderText(node).trim(),
            html: serializeNode(node),
            attributes: attrs
          };
        });
      }
    } else if (format === 'html') {
      content = chosen.length ? serializeNode(chosen[0]) : (bodyElement ? serializeNode(bodyElement) : '');
    } else if (format === 'links') {
      content = queryAll(documentNode, 'a').map(function (node) {
        return {
          text: renderText(node).trim(),
          href: node.getAttribute('href') || '',
          title: node.getAttribute('title')
        };
      });
    } else {
      content = chosen.length ? renderText(chosen[0]) : renderText(bodyElement || documentElement || documentNode);
    }
    return JSON.stringify({
      content: content,
      title: documentNode.title,
      scripts_executed: scriptCount,
      dom_nodes: domNodes
    });
  }

  globalThis.__ob_lightweight = function (documentJSON, href, selector, format, waitFor) {
    selectorCache = Object.create(null);
    var rootValue = JSON.parse(documentJSON);
    if (rootValue && rootValue.__error) throw new Error(rootValue.__error);
    locationValue = makeLocation(href);
    documentNode = makeDocument(rootValue, href);
    attachDocumentMethods(documentNode);
    documentElement = documentNode.documentElement;
    headElement = documentNode.head;
    bodyElement = documentNode.body;
    globalThis.document = documentNode;
    globalThis.window = globalThis;
    globalThis.self = globalThis;
    globalThis.location = locationValue;
    globalThis.navigator = {
      userAgent: 'Mozilla/5.0 OpenBrowser-Lightweight-DOM/1',
      language: 'en-US',
      languages: ['en-US'],
      onLine: true
    };
    globalThis.console = {
      log: function () {},
      info: function () {},
      warn: function () {},
      error: function () {},
      debug: function () {}
    };
    globalThis.fetch = fetchShim;
    globalThis.setTimeout = function (callback, delay) {
      if (typeof callback !== 'function') return 0;
      return scheduleTimer(callback, delay);
    };
    globalThis.clearTimeout = function (id) { cancelTimer(id); };
    globalThis.setInterval = function () {
      throw new Error('setInterval is not supported by the lightweight DOM');
    };
    globalThis.clearInterval = function () {};
    globalThis.queueMicrotask = function (callback) {
      if (typeof callback === 'function') callback();
    };
    globalThis.requestAnimationFrame = function (callback) {
      if (typeof callback === 'function') callback(0);
      return ++timerId;
    };
    globalThis.cancelAnimationFrame = function () {};
    runScripts(documentNode);
    if (waitFor && !documentNode.querySelector(waitFor)) {
      var visible = bodyElement ? innerHTMLOf(bodyElement) : '';
      throw new Error(
        'wait_for selector not satisfied by the lightweight DOM: ' + waitFor +
        ' scripts=' + scriptCount + ' body=' + visible.slice(0, 1200)
      );
    }
    return extract(selector, format);
  };

  function BroadcastChannelShim(name) {
    this.name = String(name);
    this.onmessage = null;
    this.__listeners = [];
    if (channelRegistry) {
      if (!channelRegistry[this.name]) channelRegistry[this.name] = [];
      channelRegistry[this.name].push(this);
    }
  }
  BroadcastChannelShim.prototype.addEventListener = function (type, listener) {
    if (type === 'message' && typeof listener === 'function') this.__listeners.push(listener);
  };
  BroadcastChannelShim.prototype.removeEventListener = function (type, listener) {
    if (type !== 'message') return;
    var index = this.__listeners.indexOf(listener);
    if (index >= 0) this.__listeners.splice(index, 1);
  };
  BroadcastChannelShim.prototype.postMessage = function (data) {
    if (typeof globalThis.__ob_broadcast_post === 'function') {
      globalThis.__ob_broadcast_post(this.name, JSON.stringify(data === undefined ? null : data));
    }
  };
  BroadcastChannelShim.prototype.close = function () {};

  function XMLHttpRequestShim() {
    this.readyState = 0;
    this.status = 0;
    this.statusText = '';
    this.responseText = '';
    this.response = '';
    this._method = 'GET';
    this._url = '';
    this._async = true;
    this._headers = {};
    this.onreadystatechange = null;
    this.onload = null;
    this.onerror = null;
  }
  XMLHttpRequestShim.prototype.open = function (method, url, async) {
    this._method = String(method || 'GET').toUpperCase();
    this._url = String(url);
    this._async = async !== false;
    this.readyState = 1;
  };
  XMLHttpRequestShim.prototype.setRequestHeader = function (name, value) {
    this._headers[String(name)] = String(value);
  };
  XMLHttpRequestShim.prototype.send = function (body) {
    var payload = httpShim(this._method, this._url, body, this._headers);
    this.status = payload.status || 0;
    this.responseText = payload.body || '';
    this.response = this.responseText;
    this.readyState = 4;
    if (typeof this.onreadystatechange === 'function') this.onreadystatechange();
    if (typeof this.onload === 'function') this.onload();
  };
  XMLHttpRequestShim.prototype.getAllResponseHeaders = function () { return ''; };
  XMLHttpRequestShim.prototype.getResponseHeader = function () { return null; };

  function installInteractiveGlobals() {
    globalThis.document = documentNode;
    globalThis.window = globalThis;
    globalThis.self = globalThis;
    globalThis.location = locationValue;
    globalThis.navigator = {
      userAgent: 'Mozilla/5.0 OpenBrowser-Lightweight-DOM/1',
      language: 'en-US',
      languages: ['en-US'],
      onLine: true,
      sendBeacon: function (url, data) {
        try {
          httpShim('POST', url, data === undefined ? '' : data, { 'Content-Type': 'text/plain;charset=UTF-8' });
          return true;
        } catch (error) {
          return false;
        }
      }
    };
    globalThis.console = {
      log: function () {}, info: function () {}, warn: function () {},
      error: function () {}, debug: function () {}
    };
    globalThis.fetch = fetchShim;
    globalThis.setTimeout = function (callback, delay) {
      if (typeof callback !== 'function') return 0;
      return scheduleTimer(callback, delay);
    };
    globalThis.clearTimeout = function (id) { cancelTimer(id); };
    globalThis.setInterval = function () {
      throw new Error('setInterval is not supported by the lightweight DOM');
    };
    globalThis.clearInterval = function () {};
    globalThis.queueMicrotask = function (callback) {
      if (typeof callback === 'function') callback();
    };
    globalThis.requestAnimationFrame = function (callback) {
      if (typeof callback === 'function') callback(0);
      return ++timerId;
    };
    globalThis.cancelAnimationFrame = function () {};
    globalThis.addEventListener = addListener;
    globalThis.removeEventListener = removeListener;
    globalThis.dispatchEvent = function (event) { return dispatchEventOn(globalThis, event); };
    globalThis.opener = null;
    globalThis.XMLHttpRequest = XMLHttpRequestShim;
    globalThis.BroadcastChannel = BroadcastChannelShim;
    globalThis.localStorage = {
      getItem: function (key) {
        if (typeof globalThis.__ob_ls_get !== 'function') return null;
        var parsed = JSON.parse(globalThis.__ob_ls_get(String(key)));
        return parsed && parsed.found ? parsed.value : null;
      },
      setItem: function (key, value) {
        if (typeof globalThis.__ob_ls_set === 'function') globalThis.__ob_ls_set(String(key), String(value));
      },
      removeItem: function (key) {
        if (typeof globalThis.__ob_ls_set === 'function') globalThis.__ob_ls_set(String(key), '');
      },
      clear: function () {}
    };
  }

  globalThis.__ob_interactive_open = function (documentJSON, href, opener) {
    selectorCache = Object.create(null);
    channelRegistry = Object.create(null);
    pendingDownloads = [];
    pendingOpened = [];
    timerQueue = [];
    var rootValue = JSON.parse(documentJSON);
    if (rootValue && rootValue.__error) throw new Error(rootValue.__error);
    interactiveMode = true;
    locationValue = makeLocation(href);
    documentNode = makeDocument(rootValue, href);
    attachDocumentMethods(documentNode);
    documentElement = documentNode.documentElement;
    headElement = documentNode.head;
    bodyElement = documentNode.body;
    installInteractiveGlobals();
    globalThis.opener = opener ? { open: true } : null;
    runScripts(documentNode);
    return JSON.stringify({ ok: true, title: documentNode.title });
  };

  globalThis.__ob_timer_next_due = function () {
    return JSON.stringify({ due: nextTimerDue() });
  };

  globalThis.__ob_timer_run = function () {
    return JSON.stringify({ ran: runDueTimers(Date.now()) });
  };

  globalThis.__ob_interactive_deliver = function () {
    if (typeof globalThis.__ob_broadcast_poll !== 'function') return JSON.stringify({ delivered: 0 });
    var messages = JSON.parse(globalThis.__ob_broadcast_poll() || '[]');
    var delivered = 0;
    for (var i = 0; i < messages.length; i++) {
      var name = messages[i][0];
      var data = JSON.parse(messages[i][1]);
      var channels = channelRegistry && channelRegistry[name];
      if (!channels) continue;
      for (var c = 0; c < channels.length; c++) {
        var channel = channels[c];
        var event = makeEvent('message', channel, false);
        event.data = data;
        if (typeof channel.onmessage === 'function') channel.onmessage.call(channel, event);
        for (var j = 0; j < channel.__listeners.length; j++) channel.__listeners[j].call(channel, event);
        delivered++;
      }
    }
    return JSON.stringify({ delivered: delivered });
  };

  globalThis.__ob_interactive_pagehide = function () {
    dispatchEventOn(globalThis, makeEvent('pagehide', globalThis, false));
    return JSON.stringify({ ok: true });
  };

  function formDataPairs(form) {
    var pairs = [];
    var nodes = descendants(form);
    for (var i = 0; i < nodes.length; i++) {
      var node = nodes[i];
      if (node.nodeType !== 1) continue;
      if (node._tag !== 'input' && node._tag !== 'select' && node._tag !== 'textarea') continue;
      var name = node.getAttribute('name');
      if (!name) continue;
      var type = (node.getAttribute('type') || 'text').toLowerCase();
      if (type === 'submit' || type === 'button' || type === 'reset') continue;
      if (type === 'radio' || type === 'checkbox') {
        if (node.checked !== true) continue;
        var chosen = node.value === '' ? 'on' : node.value;
        pairs.push([name, chosen]);
      } else {
        pairs.push([name, node.value]);
      }
    }
    return pairs;
  }

  globalThis.__ob_interactive_step = function (stepJSON) {
    var step = JSON.parse(stepJSON);
    var op = step.op;
    if (op === 'fill') {
      var node = documentNode.querySelector(step.selector);
      if (!node) throw new Error('fill target not found: ' + step.selector);
      node.value = step.text;
      dispatchEventOn(node, makeEvent('input', node));
      dispatchEventOn(node, makeEvent('change', node));
      return JSON.stringify({ ok: true });
    }
    if (op === 'click') {
      var target = documentNode.querySelector(step.selector);
      if (!target) throw new Error('click target not found: ' + step.selector);
      var tag = target._tag;
      var type = (target.getAttribute('type') || '').toLowerCase();
      var outcome = { ok: true, action: 'none' };
      if (tag === 'input' && (type === 'radio' || type === 'checkbox')) {
        if (type === 'radio') {
          var group = target.getAttribute('name');
          if (group) {
            var all = documentNode.querySelectorAll('input[name="' + group + '"]');
            for (var i = 0; i < all.length; i++) all[i].checked = false;
          }
          target.checked = true;
        } else {
          target.checked = target.checked !== true;
        }
        dispatchEventOn(target, makeEvent('click', target));
        dispatchEventOn(target, makeEvent('input', target));
        dispatchEventOn(target, makeEvent('change', target));
      } else {
        target.click();
      }
      var isSubmit = (tag === 'button' && (type === '' || type === 'submit')) ||
        (tag === 'input' && type === 'submit');
      if (isSubmit) {
        var form = target;
        while (form && !(form.nodeType === 1 && form._tag === 'form')) form = form.parentNode;
        if (form) {
          var submitEvent = makeEvent('submit', form);
          dispatchEventOn(form, submitEvent);
          if (!submitEvent.defaultPrevented) {
            outcome.action = 'submit';
            outcome.method = (form.getAttribute('method') || 'get').toLowerCase();
            outcome.url = form.getAttribute('action') || locationValue.href;
            outcome.pairs = formDataPairs(form);
          } else {
            outcome.action = 'stayed';
            outcome.prevented = true;
          }
        }
      }
      if (pendingDownloads.length) outcome.downloads = pendingDownloads.splice(0);
      if (pendingOpened.length) outcome.opened = pendingOpened.splice(0);
      return JSON.stringify(outcome);
    }
    if (op === 'eval') {
      var value = (0, eval)(step.expr);
      return JSON.stringify({ ok: true, value: value === undefined ? null : value });
    }
    if (op === 'key') {
      var event = makeEvent('keydown', documentNode);
      event.key = step.key;
      dispatchEventOn(documentNode, event);
      return JSON.stringify({ ok: true });
    }
    throw new Error('unknown interactive op: ' + op);
  };
})();
