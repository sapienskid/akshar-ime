/**
 * Akshar IME - JS wrapper for easy website integration
 *
 * Drop-in Devanagari transliteration for any <input>, <textarea>, or contenteditable.
 *
 * Usage (ES Module):
 *   import { AksharIME } from './js/akshar-ime.js';
 *   await AksharIME.init({ modelUrl: '/data/akshar_wasm.model' });
 *   AksharIME.attach(document.querySelector('input'));
 *   // or auto-attach all [data-akshar] elements:
 *   AksharIME.autoAttach();
 *
 * Usage (script tag):
 *   <script type="module">
 *     import { AksharIME } from 'https://cdn.example.com/akshar-ime/js/akshar-ime.js';
 *   </script>
 *
 * All Roman -> Devanagari conversion runs locally in WASM (no server, no tracking).
 * Learned words persist in localStorage.
 */

import initWasm, { WasmEngine, createEngine, getVersion } from '../engine-wasm/pkg/akshar_ime.js';

// ----- public API -----
export const AksharIME = {
  version: null,
  engine: null,
  _ready: null,
  _readyResolve: null,
  _styleInjected: false,

  /**
   * Initialize the WASM engine.
   * @param {Object} opts
   * @param {string} opts.modelUrl - URL to akshar_wasm.model, the unified
   *   container (required). A bare translit_model.bin is still accepted.
   * @param {string} [opts.lexiconUrl] - Deprecated/ignored (unified container embeds lexicon).
   * @param {string} [opts.rerankerUrl] - Deprecated/ignored (unified container embeds weights).
   * @param {string} [opts.wasmUrl] - Override wasm pkg URL (default: auto)
   * @returns {Promise<WasmEngine>}
   */
  async init(opts = {}) {
    if (this.engine) return this.engine;
    if (this._ready) return this._ready;

    const modelUrl = opts.modelUrl || opts.model_url;
    if (!modelUrl) {
      throw new Error('AksharIME.init({ modelUrl }) is required. Example: AksharIME.init({ modelUrl: "/data/akshar_wasm.model" })');
    }

    this._ready = (async () => {
      // init wasm module first (loads .wasm file relative to pkg js)
      if (opts.wasmUrl) {
        await initWasm({ module_or_path: opts.wasmUrl });
      } else {
        await initWasm();
      }
      try { const { init_panic_hook } = await import('../engine-wasm/pkg/akshar_ime.js'); init_panic_hook(); } catch {}

      const engine = await createEngine(
        modelUrl,
        opts.lexiconUrl || opts.lexicon_url || null,
        opts.rerankerUrl || opts.reranker_url || null
      );

      if (opts.storage) {
        if (typeof opts.storage.get === 'function') {
          try {
            const saved = await opts.storage.get();
            if (saved) engine.importState(saved);
          } catch (e) {
            console.warn('[AksharIME] failed to restore state from custom storage:', e);
          }
        }
        if (typeof opts.storage.set === 'function') {
          engine.setSaveHandler((b64) => {
            try {
              const res = opts.storage.set(b64);
              if (res && typeof res.catch === 'function') {
                res.catch((e) => console.warn('[AksharIME] async storage.set failed:', e));
              }
            } catch (e) {
              console.warn('[AksharIME] failed to save state to custom storage:', e);
            }
          });
        }
      }

      this.engine = engine;
      this.version = getVersion();
      console.info(`[AksharIME] ready v${this.version} vocab=${engine.vocabSize()} learned=${engine.learnedCount()}`);
      return engine;
    })().catch((e) => {
      // Allow retrying init() after transient network/load errors.
      this._ready = null;
      throw e;
    });

    return this._ready;
  },

  /** Ensure engine is ready; throws if init() not called */
  ensureReady() {
    if (!this.engine) throw new Error('AksharIME not initialized. Call await AksharIME.init({ modelUrl }) first.');
    return this.engine;
  },

  /** Transliterate a single word (no UI) */
  transliterate(roman) {
    return this.ensureReady().transliterate(roman);
  },

  /** Get suggestions array */
  getSuggestions(prefix, count = 8) {
    return this.ensureReady().getSuggestions(prefix, count);
  },

  /**
   * Attach IME to an input/textarea/contenteditable element.
   * @param {HTMLElement} el
   * @param {Object} [opts]
   * @param {number} [opts.suggestions=5] - max suggestions
   * @param {string} [opts.triggerRegex] - regex for word boundary (default: last word)
   * @param {boolean} [opts.autoConfirmOnSpace=true]
   * @param {(roman:string, dev:string)=>void} [opts.onCommit] - callback
   * @returns {{destroy:()=>void}}
   */
  attach(el, opts = {}) {
    if (!el) throw new Error('attach() requires an element');
    const engine = this.ensureReady();
    const state = {
      el,
      opts: { suggestions: 5, autoConfirmOnSpace: true, ...opts },
      selected: 0,
      suggestions: [],
      lastWord: '',
      lastWordRange: null,
      blurTimer: null,
      lastInputAt: 0,
      rawMode: false,
    };

    this._injectStyles();

    // Create suggestion box (shared per element)
    const box = document.createElement('div');
    box.className = 'akshar-ime-box';
    box.style.display = 'none';
    document.body.appendChild(box);

    const getInputCaretRect = (target) => {
      const pos = target.selectionStart ?? target.value.length;
      const style = window.getComputedStyle(target);
      const mirror = document.createElement('div');
      const props = [
        'boxSizing', 'width', 'height', 'overflowX', 'overflowY',
        'borderTopWidth', 'borderRightWidth', 'borderBottomWidth', 'borderLeftWidth',
        'paddingTop', 'paddingRight', 'paddingBottom', 'paddingLeft',
        'fontStyle', 'fontVariant', 'fontWeight', 'fontStretch', 'fontSize',
        'fontSizeAdjust', 'lineHeight', 'fontFamily', 'textAlign', 'textTransform',
        'textIndent', 'textDecoration', 'letterSpacing', 'wordSpacing', 'tabSize',
      ];
      props.forEach((p) => { mirror.style[p] = style[p]; });
      mirror.style.position = 'absolute';
      mirror.style.visibility = 'hidden';
      mirror.style.pointerEvents = 'none';
      mirror.style.whiteSpace = target.tagName === 'INPUT' ? 'pre' : 'pre-wrap';
      mirror.style.wordWrap = 'break-word';
      const rect = target.getBoundingClientRect();
      mirror.style.left = `${rect.left + window.scrollX}px`;
      mirror.style.top = `${rect.top + window.scrollY}px`;
      mirror.textContent = target.value.slice(0, pos);
      const marker = document.createElement('span');
      marker.textContent = target.value.slice(pos) || '.';
      mirror.appendChild(marker);
      document.body.appendChild(mirror);
      const mRect = marker.getBoundingClientRect();
      const scrollLeft = target.scrollLeft || 0;
      const scrollTop = target.scrollTop || 0;
      document.body.removeChild(mirror);
      const left = Math.min(Math.max(rect.left, mRect.left - scrollLeft), rect.right - 20);
      const top = Math.min(Math.max(rect.top, mRect.bottom - scrollTop), rect.bottom);
      return { left: left + window.scrollX, top: top + window.scrollY + 4 };
    };

    const updatePosition = () => {
      if (el.tagName === 'INPUT' || el.tagName === 'TEXTAREA') {
        try {
          const pos = getInputCaretRect(el);
          box.style.left = `${pos.left}px`;
          box.style.top = `${pos.top}px`;
          box.style.minWidth = '160px';
        } catch {
          const r = el.getBoundingClientRect();
          box.style.left = `${r.left + window.scrollX}px`;
          box.style.top = `${r.bottom + window.scrollY + 4}px`;
          box.style.minWidth = `${Math.max(160, r.width * 0.6)}px`;
        }
      } else {
        // contenteditable: caret position
        const sel = window.getSelection();
        if (sel && sel.rangeCount) {
          const range = sel.getRangeAt(0).cloneRange();
          const rect = range.getBoundingClientRect();
          if (rect.width || rect.height) {
            box.style.left = `${rect.left + window.scrollX}px`;
            box.style.top = `${rect.bottom + window.scrollY + 4}px`;
          }
        }
      }
    };

    const render = () => {
      if (!state.suggestions.length) { box.style.display = 'none'; return; }
      box.innerHTML = '';
      state.suggestions.forEach((text, i) => {
        const item = document.createElement('div');
        item.className = 'akshar-ime-item' + (i === state.selected ? ' selected' : '');
        item.textContent = `${i + 1}. ${text}`;
        item.dataset.index = i;
        item.addEventListener('mousedown', (e) => {
          e.preventDefault();
          commit(i);
        });
        box.appendChild(item);
      });
      const romanHint = document.createElement('div');
      romanHint.className = 'akshar-ime-hint';
      romanHint.textContent = state.lastWord;
      box.appendChild(romanHint);
      box.style.display = 'block';
      updatePosition();
    };

    const hide = () => { box.style.display = 'none'; state.suggestions = []; };

    const getWordInfo = () => {
      if (el.tagName === 'INPUT' || el.tagName === 'TEXTAREA') {
        const val = el.value;
        const pos = el.selectionStart ?? val.length;
        const left = val.slice(0, pos);
        const m = left.match(/([a-zA-Z]+)$/);
        if (!m) return null;
        const word = m[1];
        return { word, start: pos - word.length, end: pos, value: val, pos };
      } else {
        // contenteditable
        const sel = window.getSelection();
        if (!sel || !sel.rangeCount) return null;
        const range = sel.getRangeAt(0);
        const text = range.startContainer.textContent || '';
        const offset = range.startOffset;
        const left = text.slice(0, offset);
        const m = left.match(/([a-zA-Z]+)$/);
        if (!m) return null;
        const word = m[1];
        return { word, start: offset - word.length, end: offset, text, range };
      }
    };

    const replaceRange = (start, end, insertText) => {
      if (el.tagName === 'INPUT' || el.tagName === 'TEXTAREA') {
        el.focus();
        el.setSelectionRange(start, end);
        // execCommand('insertText') preserves browser Ctrl+Z undo & React/framework input events.
        let inserted = false;
        try {
          inserted = document.execCommand('insertText', false, insertText);
        } catch {}
        if (!inserted) {
          if (typeof el.setRangeText === 'function') {
            el.setRangeText(insertText, start, end, 'end');
          } else {
            const val = el.value;
            el.value = val.slice(0, start) + insertText + val.slice(end);
            const newPos = start + insertText.length;
            el.setSelectionRange(newPos, newPos);
          }
          el.dispatchEvent(new Event('input', { bubbles: true }));
        }
        return true;
      }
      const sel = window.getSelection();
      if (!sel || !sel.rangeCount) return false;
      const range = sel.getRangeAt(0);
      const node = range.startContainer;
      if (!node || node.nodeType !== Node.TEXT_NODE) return false;
      const targetRange = document.createRange();
      targetRange.setStart(node, start);
      targetRange.setEnd(node, end);
      sel.removeAllRanges();
      sel.addRange(targetRange);
      let inserted = false;
      try {
        inserted = document.execCommand('insertText', false, insertText);
      } catch {}
      if (!inserted) {
        const text = node.textContent || '';
        node.textContent = text.slice(0, start) + insertText + text.slice(end);
        const r = document.createRange();
        r.setStart(node, start + insertText.length);
        r.collapse(true);
        sel.removeAllRanges();
        sel.addRange(r);
        el.dispatchEvent(new Event('input', { bubbles: true }));
      }
      return true;
    };

    const getLeftContextToken = () => {
      if (el.tagName === 'INPUT' || el.tagName === 'TEXTAREA') {
        const pos = el.selectionStart ?? el.value.length;
        return el.value.slice(0, pos).split(/\s+/).pop() || '';
      }
      const sel = window.getSelection();
      if (!sel || !sel.rangeCount) return '';
      const range = sel.getRangeAt(0);
      const text = range.startContainer.textContent || '';
      return text.slice(0, range.startOffset).split(/\s+/).pop() || '';
    };

    const isLiteralDotContext = (token) => {
      const t = token.toLowerCase();
      return (
        state.rawMode ||
        t.includes('://') ||
        t.startsWith('www.') ||
        t.includes('@') ||
        t.includes('#') ||
        t.includes('_') ||
        /\d$/.test(t) ||
        /^(?:a\.m|p\.m|e\.g|i\.e|dr|mr|mrs|etc|vs)$/i.test(t)
      );
    };

    const insertPurnabiram = (trailing = '') => {
      const purna = '।';
      const danda = '॥';
      if (el.tagName === 'INPUT' || el.tagName === 'TEXTAREA') {
        const pos = el.selectionStart ?? el.value.length;
        const prev = el.value.slice(pos - 1, pos);
        if (prev === purna) {
          replaceRange(pos - 1, pos, danda + trailing);
        } else if (prev === danda) {
          replaceRange(pos - 1, pos, '...' + trailing);
        } else {
          replaceRange(pos, pos, purna + trailing);
        }
      } else {
        const sel = window.getSelection();
        if (!sel || !sel.rangeCount) return;
        const range = sel.getRangeAt(0);
        const node = range.startContainer;
        if (!node || node.nodeType !== Node.TEXT_NODE) return;
        const offset = range.startOffset;
        const prev = (node.textContent || '').slice(offset - 1, offset);
        if (prev === purna) {
          replaceRange(offset - 1, offset, danda + trailing);
        } else if (prev === danda) {
          replaceRange(offset - 1, offset, '...' + trailing);
        } else {
          replaceRange(offset, offset, purna + trailing);
        }
      }
      if (typeof engine.setContextWord === 'function') engine.setContextWord('।');
    };

    const commit = (index, appendSpace = false, trailingText = '') => {
      const dev = state.suggestions[index];
      const roman = state.lastWord;
      if (!dev || !roman) return;
      const info = getWordInfo();
      if (!info) return;

      const insertText = (appendSpace ? dev + ' ' : dev) + trailingText;
      if (!replaceRange(info.start, info.end, insertText)) return;

      engine.confirm(roman.toLowerCase(), dev);
      if (trailingText.includes('।') || trailingText.includes('?') || trailingText.includes('!')) {
        if (typeof engine.setContextWord === 'function') engine.setContextWord('।');
      }
      if (state.opts.onCommit) state.opts.onCommit(roman, dev);
      hide();
      el.focus();
    };

    const onInput = () => {
      state.lastInputAt = Date.now();
      if (state.rawMode) { hide(); return; }
      const tok = getLeftContextToken();
      if (isLiteralDotContext(tok) && !/^[a-zA-Z]+$/.test(tok)) {
        hide();
        return;
      }
      const info = getWordInfo();
      if (!info || info.word.length < 1) { hide(); return; }
      state.lastWord = info.word;
      const lower = info.word.toLowerCase();
      const sugs = engine.getSuggestions(lower, state.opts.suggestions);
      if (!sugs.length) { hide(); return; }
      state.suggestions = sugs;
      state.selected = 0;
      render();
    };

    const onKeyDown = (e) => {
      // Toggle raw English pass-through mode via Alt+E (leaves browser shortcuts untouched).
      if (e.altKey && !e.ctrlKey && !e.metaKey && e.key.toLowerCase() === 'e') {
        e.preventDefault();
        state.rawMode = !state.rawMode;
        if (state.rawMode) hide();
        else onInput();
        return;
      }

      // Purna biram (।) and double danda (॥), bypassed in URLs/emails/decimals/raw mode.
      if (e.key === '.' || e.key === '|') {
        const tok = getLeftContextToken();
        if (e.key === '.' && isLiteralDotContext(tok)) {
          hide();
          return;
        }
        e.preventDefault();
        if (state.suggestions.length && box.style.display !== 'none') {
          commit(state.selected, false, '।');
        } else {
          insertPurnabiram();
        }
        return;
      }

      if (box.style.display === 'none' || !state.suggestions.length) {
        return;
      }
      if (e.key === 'ArrowDown') {
        e.preventDefault();
        state.selected = (state.selected + 1) % state.suggestions.length;
        render();
      } else if (e.key === 'ArrowUp') {
        e.preventDefault();
        state.selected = (state.selected - 1 + state.suggestions.length) % state.suggestions.length;
        render();
      } else if (e.key === 'Enter' && e.shiftKey) {
        // Shift+Enter commits raw Latin text unchanged.
        e.preventDefault();
        hide();
      } else if (e.key === 'Enter' || e.key === 'Tab') {
        e.preventDefault();
        commit(state.selected, false);
      } else if (e.key === 'Escape') {
        e.preventDefault();
        hide();
      } else if (e.key === ' ') {
        if (state.opts.autoConfirmOnSpace) {
          e.preventDefault();
          commit(state.selected, true);
        } else {
          hide();
        }
      } else if (/^[1-9]$/.test(e.key)) {
        const idx = parseInt(e.key, 10) - 1;
        if (idx < state.suggestions.length) {
          e.preventDefault();
          commit(idx, false);
        }
      }
    };

    const onBlur = () => {
      // delay hide to allow click on suggestion
      if (state.blurTimer) clearTimeout(state.blurTimer);
      state.blurTimer = setTimeout(() => {
        state.blurTimer = null;
        hide();
      }, 180);
    };

    const onFocus = () => {
      if (state.blurTimer) {
        clearTimeout(state.blurTimer);
        state.blurTimer = null;
      }
    };

    const onKeyUp = (e) => {
      // Only fire fallback when `input` didn't already run for this keystroke.
      if (e.key.length === 1 && /[a-zA-Z]/.test(e.key) && Date.now() - state.lastInputAt > 30) {
        onInput();
      }
    };

    el.addEventListener('input', onInput);
    el.addEventListener('keyup', onKeyUp);
    el.addEventListener('keydown', onKeyDown);
    el.addEventListener('blur', onBlur);
    el.addEventListener('focus', onFocus);
    el.addEventListener('click', onInput);

    // expose destroy
    const destroy = () => {
      if (state.blurTimer) {
        clearTimeout(state.blurTimer);
        state.blurTimer = null;
      }
      el.removeEventListener('input', onInput);
      el.removeEventListener('keyup', onKeyUp);
      el.removeEventListener('keydown', onKeyDown);
      el.removeEventListener('blur', onBlur);
      el.removeEventListener('focus', onFocus);
      el.removeEventListener('click', onInput);
      delete el.dataset.aksharAttached;
      box.remove();
    };

    // Mark element
    el.dataset.aksharAttached = '1';
    return { destroy, box, engine };
  },

  /**
   * Auto-attach to all elements matching selector (default: [data-akshar])
   * Waits for init() to complete.
   */
  autoAttach(selector = '[data-akshar]', opts = {}) {
    const els = document.querySelectorAll(selector);
    const handles = [];
    els.forEach(el => {
      if (el.dataset.aksharAttached) return;
      handles.push(this.attach(el, opts));
    });
    // Watch only newly added element nodes instead of rescanning the full DOM.
    const obs = new MutationObserver((mutations) => {
      for (const m of mutations) {
        for (const node of m.addedNodes) {
          if (node.nodeType !== Node.ELEMENT_NODE) continue;
          if (node.matches && node.matches(selector) && !node.dataset.aksharAttached) {
            handles.push(this.attach(node, opts));
          }
          if (node.querySelectorAll) {
            node.querySelectorAll(selector).forEach((el) => {
              if (!el.dataset.aksharAttached) handles.push(this.attach(el, opts));
            });
          }
        }
      }
    });
    obs.observe(document.body, { childList: true, subtree: true });
    return { handles, observer: obs };
  },

  _injectStyles() {
    if (this._styleInjected) return;
    this._styleInjected = true;
    const css = `
.akshar-ime-box {
  position: absolute;
  z-index: 999999;
  background: #fff;
  border: 1px solid #d1d5db;
  border-radius: 8px;
  box-shadow: 0 8px 24px rgba(0,0,0,0.12), 0 2px 6px rgba(0,0,0,0.08);
  padding: 4px;
  font-family: system-ui, -apple-system, sans-serif;
  max-width: 320px;
}
.akshar-ime-item {
  padding: 6px 10px;
  border-radius: 6px;
  cursor: pointer;
  font-size: 15px;
  line-height: 1.4;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}
.akshar-ime-item:hover { background: #f3f4f6; }
.akshar-ime-item.selected { background: #111827; color: #fff; }
.akshar-ime-hint {
  font-size: 11px;
  color: #9ca3af;
  padding: 4px 8px 2px;
  border-top: 1px solid #f3f4f6;
  margin-top: 4px;
  font-style: italic;
}
@media (prefers-color-scheme: dark) {
  .akshar-ime-box { background: #1f2937; border-color: #374151; }
  .akshar-ime-item:hover { background: #374151; }
  .akshar-ime-item.selected { background: #f9fafb; color: #111827; }
  .akshar-ime-hint { color: #6b7280; border-color: #374151; }
}
`;
    const style = document.createElement('style');
    style.textContent = css;
    document.head.appendChild(style);
  }
};

// Also expose globally for script-tag usage
if (typeof window !== 'undefined') window.AksharIME = AksharIME;
