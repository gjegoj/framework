(() => {
  "use strict";

  const SVG_NS = "http://www.w3.org/2000/svg";
  const ICONS = {
    sidebar: ['<rect x="3" y="4" width="18" height="16" rx="2"/>', '<path d="M9 4v16"/>'],
    search: ['<circle cx="11" cy="11" r="7"/>', '<path d="m20 20-3.5-3.5"/>'],
    close: ['<path d="M18 6 6 18"/>', '<path d="m6 6 12 12"/>'],
    chevron: ['<path d="m9 6 6 6-6 6"/>'],
    sun: [
      '<circle cx="12" cy="12" r="4"/>',
      '<path d="M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41M2 12h2M20 12h2M6.34 17.66l-1.41 1.41M19.07 4.93l-1.41 1.41"/>',
    ],
    moon: ['<path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79Z"/>'],
    asc: ['<path d="m7 15 5-5 5 5"/>'],
    desc: ['<path d="m7 9 5 5 5-5"/>'],
    prev: ['<path d="m15 18-6-6 6-6"/>'],
    next: ['<path d="m9 18 6-6-6-6"/>'],
    reset: ['<path d="M3 12a9 9 0 1 0 3-6.7L3 8"/>', '<path d="M3 3v5h5"/>'],
    copy: [
      '<rect x="9" y="9" width="13" height="13" rx="2"/>',
      '<path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/>',
    ],
    check: ['<path d="M20 6 9 17l-5-5"/>'],
    external: [
      '<path d="M15 3h6v6"/>',
      '<path d="M10 14 21 3"/>',
      '<path d="M18 13v6a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h6"/>',
    ],
  };

  function el(tag, attrs, ...children) {
    const node = document.createElement(tag);
    if (attrs) {
      for (const [k, v] of Object.entries(attrs)) {
        if (v === undefined || v === null || v === false) continue;
        if (k === "class") node.className = v;
        else if (k === "text") node.textContent = v;
        else if (k === "style" && typeof v === "object") {
          for (const [sk, sv] of Object.entries(v)) {
            if (sk.startsWith("--") || sk.includes("-")) node.style.setProperty(sk, sv);
            else node.style[sk] = sv;
          }
        } else if (k.startsWith("on") && typeof v === "function") {
          node.addEventListener(k.slice(2).toLowerCase(), v);
        } else {
          node.setAttribute(k, v === true ? "" : String(v));
        }
      }
    }
    for (const child of children) {
      if (child === null || child === undefined || child === false) continue;
      node.append(typeof child === "string" ? document.createTextNode(child) : child);
    }
    return node;
  }

  function icon(name, size = 15) {
    const svg = document.createElementNS(SVG_NS, "svg");
    svg.setAttribute("width", String(size));
    svg.setAttribute("height", String(size));
    svg.setAttribute("viewBox", "0 0 24 24");
    svg.setAttribute("fill", "none");
    svg.setAttribute("stroke", "currentColor");
    svg.setAttribute("stroke-width", "1.75");
    svg.setAttribute("stroke-linecap", "round");
    svg.setAttribute("stroke-linejoin", "round");
    svg.setAttribute("aria-hidden", "true");
    const paths = ICONS[name] || [];
    for (const raw of paths) {
      const holder = document.createElementNS(SVG_NS, "g");
      holder.innerHTML = raw;
      while (holder.firstChild) svg.append(holder.firstChild);
    }
    return svg;
  }

  function formatNumber(value) {
    if (typeof value !== "number" || !Number.isFinite(value)) return String(value);
    const abs = Math.abs(value);
    if ((abs > 0 && abs < 1e-3) || abs >= 1e6) return value.toExponential(2);
    const out = value.toFixed(3).replace(/\.?0+$/, "");
    return out === "-0" || out === "" ? "0" : out;
  }

  function formatConfidence(value) {
    if (typeof value !== "number" || !Number.isFinite(value)) return null;
    if (value >= 0 && value <= 1) return `${Math.round(value * 100)}%`;
    return formatNumber(value);
  }

  function isHttpUrl(value) {
    return typeof value === "string" && /^https?:\/\//i.test(value);
  }

  function execCopyFallback(text) {
    const staging = document.createElement("textarea");
    staging.value = text;
    staging.setAttribute("readonly", "");
    staging.style.position = "fixed";
    staging.style.opacity = "0";
    staging.style.pointerEvents = "none";
    document.body.append(staging);
    staging.select();
    let ok = false;
    try {
      ok = document.execCommand("copy");
    } catch (_err) {
      ok = false;
    }
    staging.remove();
    return ok;
  }

  function copyToClipboard(text, onSuccess) {
    if (navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
      navigator.clipboard.writeText(text).then(
        () => onSuccess(),
        () => {
          if (execCopyFallback(text)) onSuccess();
        }
      );
      return;
    }
    if (execCopyFallback(text)) onSuccess();
  }

  function createSourceAction(source, { compact = true } = {}) {
    if (!source) return null;
    if (isHttpUrl(source)) {
      return el(
        "a",
        {
          class: `source-btn${compact ? "" : " is-labeled"}`,
          href: source,
          target: "_blank",
          rel: "noopener noreferrer",
          title: `Open source: ${source}`,
          "aria-label": `Open source ${source}`,
          onClick: (ev) => ev.stopPropagation(),
          onKeydown: (ev) => ev.stopPropagation(),
        },
        icon("external", compact ? 12 : 13),
        compact ? null : el("span", { text: "Open URL" })
      );
    }

    let timer = null;
    const iconSize = compact ? 12 : 13;
    const labelSpan = compact ? null : el("span", { text: "Copy path" });
    const btn = el(
      "button",
      {
        class: `source-btn${compact ? "" : " is-labeled"}`,
        type: "button",
        title: `Copy path: ${source}`,
        "aria-label": `Copy path ${source}`,
        onClick: (ev) => {
          ev.stopPropagation();
          copyToClipboard(source, () => {
            btn.classList.add("is-copied");
            btn.innerHTML = "";
            btn.append(icon("check", iconSize));
            if (labelSpan) {
              labelSpan.textContent = "Copied";
              btn.append(labelSpan);
            }
            if (timer) clearTimeout(timer);
            timer = setTimeout(() => {
              btn.classList.remove("is-copied");
              btn.innerHTML = "";
              btn.append(icon("copy", iconSize));
              if (labelSpan) {
                labelSpan.textContent = "Copy path";
                btn.append(labelSpan);
              }
              timer = null;
            }, 1200);
          });
        },
        onKeydown: (ev) => ev.stopPropagation(),
      },
      icon("copy", iconSize),
      labelSpan
    );
    return btn;
  }

  function isTypingTarget(target) {
    if (!(target instanceof HTMLElement)) return false;
    const tag = target.tagName;
    return tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA" || target.isContentEditable;
  }

  function loadData() {
    const elData = document.getElementById("mlviz-data");
    if (!elData) return { title: "mlviz", sample_count: 0, groups: [], tags: [], metadata_schema: [], samples: [] };
    return JSON.parse(elData.textContent || "{}");
  }

  const data = loadData();
  const root = document.getElementById("mlviz-root");
  if (!root) return;

  // Build quick lookup tables once (zero re-parsing during interactions)
  const fieldInfo = new Map();
  const allLeafKeys = [];
  let hasAnyOverlays = false;
  for (const grp of data.groups) {
    for (const fld of grp.fields) {
      fieldInfo.set(fld.name, fld);
      if (fld.has_overlays) hasAnyOverlays = true;
      for (const leaf of fld.leaves) {
        allLeafKeys.push(leaf.key);
      }
    }
  }

  const numericMetaKeys = data.metadata_schema.filter((m) => m.type === "number" && m.min !== null && m.max !== null);
  const sampleSearchText = data.samples.map((s) => {
    const parts = [s.id || "", s.source || "", ...(s.tags || [])];
    for (const b of s.badges || []) parts.push(b.field, b.leaf, b.text);
    for (const o of s.overlays || []) parts.push(o.field, o.leaf);
    return parts.join(" ").toLowerCase();
  });

  // Viewer state
  const state = {
    theme: "dark",
    sidebarCollapsed: false,
    drawerOpen: false,
    density: "s",
    search: "",
    sortBy: "default",
    sortDir: "asc",
    maskOpacity: 0.85,
    activeTags: new Set(),
    leafVisible: new Map(allLeafKeys.map((k) => [k, true])),
    numericRanges: new Map(), // key -> { low, high, min, max }
    enumFilters: new Map(), // key -> string | null
    filteredOrder: data.samples.map((s) => s.index),
    lightboxPos: -1,
    lastCardFocus: null,
  };

  for (const m of numericMetaKeys) {
    state.numericRanges.set(m.key, { low: m.min, high: m.max, min: m.min, max: m.max });
  }

  // DOM registries for fast updates
  const cardByIndex = new Map();
  const groupCheckboxes = []; // { input, keys }
  const fieldCheckboxes = []; // { input, keys }
  const leafCheckboxes = new Map(); // key -> Set<HTMLInputElement>
  let lbLeafCheckboxes = []; // { key, input } for currently rendered lightbox sample
  const overlayEls = new Map(); // key -> Array<HTMLElement>
  const badgeEls = new Map(); // key -> Array<HTMLElement>

  function registerMapList(map, key, node) {
    let list = map.get(key);
    if (!list) {
      list = [];
      map.set(key, list);
    }
    list.push(node);
  }

  function registerCheckbox(key, input) {
    let set = leafCheckboxes.get(key);
    if (!set) {
      set = new Set();
      leafCheckboxes.set(key, set);
    }
    set.add(input);
  }

  // --- Controls references ---
  let countPill;
  let sortSelect;
  let sortDirBtn;
  let themeBtn;
  let searchInput;
  let searchClear;
  let opacitySlider;
  let opacityReadout;
  let resetBtn;
  let gridEl;
  let emptyEl;
  let dialogEl;
  let lbStageWrapEl;
  let lbStageEl;
  let lbPosEl;
  let lbPrevBtn;
  let lbNextBtn;
  let lbOpacitySlider;
  let lbOpacityReadout;
  let lbTitleEl;
  let lbDimsEl;
  let lbSourceEl;
  let lbSourceRowEl;
  let lbBodyEl;
  const tagPillEls = new Map();
  const enumPillEls = new Map();
  const rangeRefs = new Map();

  function isRangeNarrowed(r) {
    const eps = Math.max(1e-12, Math.abs(r.max - r.min) * 1e-6);
    return r.low > r.min + eps || r.high < r.max - eps;
  }

  function activeFilterCount() {
    let count = 0;
    if (state.search.trim()) count += 1;
    count += state.activeTags.size;
    for (const r of state.numericRanges.values()) if (isRangeNarrowed(r)) count += 1;
    for (const v of state.enumFilters.values()) if (v !== null) count += 1;
    return count;
  }

  function isLeafVisible(key) {
    return state.leafVisible.get(key) !== false;
  }

  function applyTheme(next) {
    state.theme = next;
    document.documentElement.setAttribute("data-theme", next);
    if (themeBtn) {
      themeBtn.innerHTML = "";
      themeBtn.append(icon(next === "dark" ? "sun" : "moon"));
      const label = next === "dark" ? "Switch to light theme" : "Switch to dark theme";
      themeBtn.setAttribute("aria-label", label);
      themeBtn.setAttribute("title", label);
    }
  }

  function applyDensity(size) {
    state.density = size;
    const minPx = size === "s" ? "220px" : size === "l" ? "400px" : "290px";
    document.documentElement.style.setProperty("--card-min", minPx);
    for (const btn of root.querySelectorAll(".seg-btn")) {
      btn.classList.toggle("is-active", btn.dataset.size === size);
      btn.setAttribute("aria-pressed", String(btn.dataset.size === size));
    }
  }

  function applyOpacity(val) {
    state.maskOpacity = val;
    document.documentElement.style.setProperty("--mask-opacity", String(val));
    const pct = `${Math.round(val * 100)}%`;
    if (opacitySlider) opacitySlider.value = String(Math.round(val * 100));
    if (opacityReadout) opacityReadout.textContent = pct;
    if (lbOpacitySlider) lbOpacitySlider.value = String(Math.round(val * 100));
    if (lbOpacityReadout) lbOpacityReadout.textContent = pct;
  }

  function syncTriState(input, keys) {
    let checked = 0;
    for (const k of keys) if (state.leafVisible.get(k) !== false) checked += 1;
    input.checked = checked === keys.length && keys.length > 0;
    input.indeterminate = checked > 0 && checked < keys.length;
  }

  function syncVisibility() {
    // Sync all checkboxes (sidebar + lightbox)
    for (const [key, set] of leafCheckboxes.entries()) {
      const checked = state.leafVisible.get(key) !== false;
      for (const cb of set) cb.checked = checked;
    }
    for (const item of lbLeafCheckboxes) {
      item.input.checked = state.leafVisible.get(item.key) !== false;
    }
    for (const entry of fieldCheckboxes) syncTriState(entry.input, entry.keys);
    for (const entry of groupCheckboxes) syncTriState(entry.input, entry.keys);

    // Sync overlay and badge nodes on cards
    for (const [key, nodes] of overlayEls.entries()) {
      const visible = isLeafVisible(key);
      for (const node of nodes) node.hidden = !visible;
    }
    for (const [key, nodes] of badgeEls.entries()) {
      const visible = isLeafVisible(key);
      for (const node of nodes) node.hidden = !visible;
    }

    // Hide empty field rows and group blocks cleanly on cards
    for (const card of cardByIndex.values()) {
      for (const row of card.querySelectorAll(".field-row")) {
        const hasVisible = Boolean(row.querySelector(".badge-chip:not([hidden])"));
        row.hidden = !hasVisible;
      }
      for (const block of card.querySelectorAll(".group-block")) {
        const hasVisible = Boolean(block.querySelector(".field-row:not([hidden])"));
        block.hidden = !hasVisible;
      }
    }

    // Sync lightbox overlays
    if (dialogEl && dialogEl.open && lbStageEl) {
      for (const img of lbStageEl.querySelectorAll(".stage-overlay")) {
        img.hidden = !isLeafVisible(img.dataset.key);
      }
    }
  }

  function setKeysVisible(keys, visible) {
    for (const k of keys) state.leafVisible.set(k, visible);
    syncVisibility();
  }

  function matchesFilters(sample) {
    const query = state.search.trim().toLowerCase();
    if (query && !sampleSearchText[sample.index].includes(query)) return false;

    for (const tag of state.activeTags) {
      if (!sample.tags || !sample.tags.includes(tag)) return false;
    }

    for (const [key, r] of state.numericRanges.entries()) {
      if (!isRangeNarrowed(r)) continue;
      const val = sample.metadata[key];
      if (typeof val !== "number" || !Number.isFinite(val)) return false;
      if (val < r.low || val > r.high) return false;
    }

    for (const [key, expected] of state.enumFilters.entries()) {
      if (expected === null) continue;
      if (!(key in sample.metadata)) return false;
      const val = sample.metadata[key];
      const strVal = typeof val === "boolean" ? (val ? "true" : "false") : val === null ? "" : String(val);
      if (strVal !== expected) return false;
    }

    return true;
  }

  function sortSamples(indices) {
    const dir = state.sortDir === "asc" ? 1 : -1;
    if (state.sortBy === "default") {
      return dir === 1 ? indices.slice() : indices.slice().reverse();
    }
    if (state.sortBy === "id") {
      return indices.slice().sort((a, b) => {
        const sa = data.samples[a].id || "";
        const sb = data.samples[b].id || "";
        return sa.localeCompare(sb, undefined, { numeric: true }) * dir;
      });
    }
    const key = state.sortBy;
    return indices.slice().sort((a, b) => {
      const va = data.samples[a].metadata[key];
      const vb = data.samples[b].metadata[key];
      const aValid = typeof va === "number" && Number.isFinite(va);
      const bValid = typeof vb === "number" && Number.isFinite(vb);
      if (!aValid && !bValid) return a - b;
      if (!aValid) return 1; // Always push missing / NaN to end
      if (!bValid) return -1;
      if (va !== vb) return (va - vb) * dir;
      return a - b;
    });
  }

  function updateGrid() {
    const matched = [];
    for (const s of data.samples) {
      if (matchesFilters(s)) matched.push(s.index);
    }
    const ordered = sortSamples(matched);
    state.filteredOrder = ordered;

    const visibleSet = new Set(ordered);
    for (const [idx, card] of cardByIndex.entries()) {
      card.hidden = !visibleSet.has(idx);
    }
    const frag = document.createDocumentFragment();
    for (const idx of ordered) frag.append(cardByIndex.get(idx));
    for (const [idx, card] of cardByIndex.entries()) {
      if (!visibleSet.has(idx)) frag.append(card);
    }
    gridEl.append(frag);

    const total = data.samples.length;
    countPill.textContent = ordered.length === total ? `${total} samples` : `Showing ${ordered.length} / ${total}`;
    emptyEl.hidden = ordered.length > 0;
    gridEl.hidden = ordered.length === 0;

    const filtersCount = activeFilterCount();
    if (resetBtn) {
      resetBtn.disabled = filtersCount === 0;
      resetBtn.textContent = filtersCount > 0 ? `Reset filters (${filtersCount})` : "Reset filters";
    }
    if (searchClear) searchClear.hidden = state.search.length === 0;

    if (dialogEl && dialogEl.open) {
      if (state.filteredOrder.length === 0) {
        closeLightbox();
      } else if (state.lightboxPos >= state.filteredOrder.length) {
        state.lightboxPos = state.filteredOrder.length - 1;
        renderLightbox();
      }
    }
  }

  function resetFilters() {
    state.search = "";
    if (searchInput) searchInput.value = "";
    state.activeTags.clear();
    for (const btn of tagPillEls.values()) {
      btn.classList.remove("is-active");
      btn.setAttribute("aria-pressed", "false");
    }
    for (const [key, r] of state.numericRanges.entries()) {
      r.low = r.min;
      r.high = r.max;
      const ref = rangeRefs.get(key);
      if (ref) {
        ref.lowInput.value = String(r.min);
        ref.highInput.value = String(r.max);
        ref.sync();
      }
    }
    for (const key of state.enumFilters.keys()) {
      state.enumFilters.set(key, null);
      const map = enumPillEls.get(key);
      if (map) {
        for (const [opt, btn] of map.entries()) {
          const active = opt === "__all__";
          btn.classList.toggle("is-active", active);
          btn.setAttribute("aria-pressed", String(active));
        }
      }
    }
    updateGrid();
  }

  // --- Build Topbar ---
  function buildTopbar() {
    const sidebarToggle = el(
      "button",
      {
        class: "icon-btn",
        type: "button",
        "aria-label": "Toggle sidebar",
        title: "Toggle sidebar",
        onClick: () => {
          if (window.matchMedia("(max-width: 860px)").matches) {
            state.drawerOpen = !state.drawerOpen;
            root.classList.toggle("drawer-open", state.drawerOpen);
          } else {
            state.sidebarCollapsed = !state.sidebarCollapsed;
            root.classList.toggle("sidebar-collapsed", state.sidebarCollapsed);
          }
        },
      },
      icon("sidebar")
    );

    countPill = el("span", { class: "count-pill", "aria-live": "polite", text: `${data.samples.length} samples` });

    const sortOptions = [
      el("option", { value: "default", text: "Default order" }),
      el("option", { value: "id", text: "Sample ID" }),
    ];
    for (const m of numericMetaKeys) {
      sortOptions.push(el("option", { value: m.key, text: m.key }));
    }
    sortSelect = el(
      "select",
      {
        class: "select-input",
        "aria-label": "Sort samples",
        onChange: () => {
          state.sortBy = sortSelect.value;
          updateGrid();
        },
      },
      ...sortOptions
    );

    sortDirBtn = el(
      "button",
      {
        class: "icon-btn",
        type: "button",
        "aria-label": "Sort ascending",
        title: "Sort direction (ascending)",
        onClick: () => {
          state.sortDir = state.sortDir === "asc" ? "desc" : "asc";
          sortDirBtn.innerHTML = "";
          sortDirBtn.append(icon(state.sortDir === "asc" ? "asc" : "desc"));
          const msg = `Sort direction (${state.sortDir === "asc" ? "ascending" : "descending"})`;
          sortDirBtn.setAttribute("aria-label", msg);
          sortDirBtn.setAttribute("title", msg);
          updateGrid();
        },
      },
      icon("asc")
    );

    const densityControl = el(
      "div",
      { class: "segmented density-control", role: "group", "aria-label": "Card density" },
      ...["s", "m", "l"].map((size) =>
        el("button", {
          class: `seg-btn${size === "s" ? " is-active" : ""}`,
          type: "button",
          "data-size": size,
          "aria-pressed": String(size === "s"),
          title: `Card size ${size.toUpperCase()}`,
          text: size.toUpperCase(),
          onClick: () => applyDensity(size),
        })
      )
    );

    themeBtn = el(
      "button",
      {
        class: "icon-btn",
        type: "button",
        "aria-label": "Switch to light theme",
        title: "Switch to light theme",
        onClick: () => applyTheme(state.theme === "dark" ? "light" : "dark"),
      },
      icon("sun")
    );

    return el(
      "header",
      { class: "topbar" },
      el(
        "div",
        { class: "topbar-left" },
        sidebarToggle,
        el("h1", { class: "brand-title", text: data.title || "mlviz", title: data.title || "mlviz" }),
        countPill
      ),
      el(
        "div",
        { class: "topbar-right" },
        el("div", { class: "sort-group" }, sortSelect, sortDirBtn),
        el("span", { class: "toolbar-divider" }),
        densityControl,
        themeBtn
      )
    );
  }

  // --- Build Sidebar ---
  function buildTreeBranch(title, keys, childrenNodes, options = {}) {
    const isExpanded = Boolean(options.expanded);
    const childWrap = el("div", { class: "tree-children", hidden: !isExpanded }, ...childrenNodes);
    const caretBtn = el(
      "button",
      {
        class: "tree-caret",
        type: "button",
        "aria-expanded": String(isExpanded),
        "aria-label": `Toggle ${title}`,
        onClick: () => {
          const next = caretBtn.getAttribute("aria-expanded") !== "true";
          caretBtn.setAttribute("aria-expanded", String(next));
          childWrap.hidden = !next;
        },
      },
      icon("chevron", 13)
    );
    const check = el("input", {
      class: "tree-check",
      type: "checkbox",
      checked: true,
      "aria-label": `Show ${title}`,
      onChange: () => setKeysVisible(keys, check.checked),
    });
    const row = el(
      "div",
      { class: `tree-row${options.isGroup ? " is-group" : ""}` },
      caretBtn,
      check,
      el("span", {
        class: "tree-title",
        text: title,
        title,
        onClick: () => {
          const next = caretBtn.getAttribute("aria-expanded") !== "true";
          caretBtn.setAttribute("aria-expanded", String(next));
          childWrap.hidden = !next;
        },
      }),
      options.kindTag ? el("span", { class: "tree-kind-tag", text: options.kindTag }) : null
    );
    if (options.isGroup) groupCheckboxes.push({ input: check, keys });
    else fieldCheckboxes.push({ input: check, keys });
    return el("div", { class: "tree-node" }, row, childWrap);
  }

  function buildLeafRow(leaf) {
    const check = el("input", {
      class: "tree-check",
      type: "checkbox",
      checked: true,
      onChange: () => {
        state.leafVisible.set(leaf.key, check.checked);
        syncVisibility();
      },
    });
    registerCheckbox(leaf.key, check);
    const swatch = el("span", {
      class: `leaf-swatch${leaf.kind === "mask" ? " is-mask" : ""}`,
      style: { backgroundColor: leaf.kind === "mask" ? `${leaf.color}55` : leaf.color, color: leaf.color },
    });
    return el(
      "label",
      { class: "tree-row", title: leaf.leaf },
      check,
      swatch,
      el("span", { class: "tree-title", text: leaf.leaf }),
      el("span", { class: "tree-count", text: String(leaf.count) })
    );
  }

  function buildRangeControl(meta) {
    const min = meta.min;
    const max = meta.max;
    const r = state.numericRanges.get(meta.key);
    const boundsText = el("span", { class: "meta-filter-bounds", text: `${formatNumber(min)} – ${formatNumber(max)}` });
    if (min === max) {
      return el(
        "div",
        { class: "meta-filter" },
        el("div", { class: "meta-filter-head" }, el("span", { class: "meta-filter-name", text: meta.key }), boundsText),
        el("div", { class: "meta-filter-note", text: "Constant value across all samples" })
      );
    }

    const span = max - min;
    const step = span / 200;
    const fill = el("div", { class: "dual-fill" });
    const lowInput = el("input", {
      class: "dual-input",
      type: "range",
      min: String(min),
      max: String(max),
      step: String(step),
      value: String(min),
      "aria-label": `${meta.key} minimum`,
    });
    const highInput = el("input", {
      class: "dual-input",
      type: "range",
      min: String(min),
      max: String(max),
      step: String(step),
      value: String(max),
      "aria-label": `${meta.key} maximum`,
    });

    function syncVisual() {
      const lowPct = ((r.low - min) / span) * 100;
      const highPct = ((r.high - min) / span) * 100;
      fill.style.left = `${lowPct}%`;
      fill.style.width = `${Math.max(0, highPct - lowPct)}%`;
      boundsText.textContent = `${formatNumber(r.low)} – ${formatNumber(r.high)}`;
    }

    lowInput.addEventListener("input", () => {
      const v = Number(lowInput.value);
      r.low = Math.min(v, r.high);
      lowInput.value = String(r.low);
      syncVisual();
      updateGrid();
    });

    highInput.addEventListener("input", () => {
      const v = Number(highInput.value);
      r.high = Math.max(v, r.low);
      highInput.value = String(r.high);
      syncVisual();
      updateGrid();
    });

    syncVisual();
    rangeRefs.set(meta.key, { lowInput, highInput, sync: syncVisual });

    return el(
      "div",
      { class: "meta-filter" },
      el("div", { class: "meta-filter-head" }, el("span", { class: "meta-filter-name", text: meta.key }), boundsText),
      el("div", { class: "dual-range" }, el("div", { class: "dual-track" }, fill), lowInput, highInput),
      meta.has_non_finite
        ? el("div", { class: "meta-filter-note", text: "Includes NaN/Inf (hidden only when narrowed)" })
        : null
    );
  }

  function buildEnumControl(meta) {
    state.enumFilters.set(meta.key, null);
    const pillMap = new Map();
    enumPillEls.set(meta.key, pillMap);

    function setChoice(opt) {
      state.enumFilters.set(meta.key, opt === "__all__" ? null : opt);
      for (const [k, btn] of pillMap.entries()) {
        const active = k === opt;
        btn.classList.toggle("is-active", active);
        btn.setAttribute("aria-pressed", String(active));
      }
      updateGrid();
    }

    const opts = ["__all__", ...meta.options];
    const pills = opts.map((opt) => {
      const label = opt === "__all__" ? "All" : opt;
      const btn = el("button", {
        class: `filter-pill${opt === "__all__" ? " is-active" : ""}`,
        type: "button",
        "aria-pressed": String(opt === "__all__"),
        text: label,
        onClick: () => setChoice(opt),
      });
      pillMap.set(opt, btn);
      return btn;
    });

    return el(
      "div",
      { class: "meta-filter" },
      el("span", { class: "meta-filter-name", text: meta.key }),
      el("div", { class: "pill-list" }, ...pills)
    );
  }

  function buildSidebar() {
    const sections = [];

    // Search
    searchInput = el("input", {
      class: "search-input",
      type: "search",
      placeholder: "Search ID, tags, labels…",
      "aria-label": "Search samples",
      onInput: () => {
        state.search = searchInput.value;
        updateGrid();
      },
    });
    searchClear = el(
      "button",
      {
        class: "search-clear",
        type: "button",
        hidden: true,
        "aria-label": "Clear search",
        onClick: () => {
          state.search = "";
          searchInput.value = "";
          searchInput.focus();
          updateGrid();
        },
      },
      icon("close", 13)
    );
    sections.push(
      el(
        "section",
        { class: "sidebar-section" },
        el("div", { class: "search-wrap" }, el("span", { class: "search-icon" }, icon("search", 14)), searchInput, searchClear)
      )
    );

    // Layers
    if (data.groups.length > 0) {
      const layerChildren = [];
      if (hasAnyOverlays) {
        opacityReadout = el("span", { class: "opacity-value mono", text: "85%" });
        opacitySlider = el("input", {
          class: "opacity-slider",
          type: "range",
          min: "0",
          max: "100",
          value: "85",
          "aria-label": "Mask opacity",
          onInput: () => applyOpacity(Number(opacitySlider.value) / 100),
        });
        layerChildren.push(
          el("div", { class: "opacity-row" }, el("span", { text: "Opacity" }), opacitySlider, opacityReadout)
        );
      }

      const treeNodes = [];
      for (const grp of data.groups) {
        if (grp.group === null) {
          const fld = grp.fields[0];
          const keys = fld.leaves.map((l) => l.key);
          treeNodes.push(
            buildTreeBranch(
              fld.name,
              keys,
              fld.leaves.map((l) => buildLeafRow(l)),
              { expanded: false, kindTag: fld.has_overlays ? "mask" : null }
            )
          );
        } else {
          const groupKeys = [];
          const fieldNodes = grp.fields.map((fld) => {
            const keys = fld.leaves.map((l) => l.key);
            groupKeys.push(...keys);
            return buildTreeBranch(
              fld.short_label,
              keys,
              fld.leaves.map((l) => buildLeafRow(l)),
              { expanded: false, kindTag: fld.has_overlays ? "mask" : null }
            );
          });
          treeNodes.push(buildTreeBranch(grp.group, groupKeys, fieldNodes, { expanded: false, isGroup: true }));
        }
      }
      layerChildren.push(el("div", { class: "layer-tree" }, ...treeNodes));
      sections.push(
        el("section", { class: "sidebar-section" }, el("h2", { class: "section-heading", text: "Layers" }), ...layerChildren)
      );
    }

    // Tags
    if (data.tags.length > 0) {
      const pills = data.tags.map((tag) => {
        const btn = el(
          "button",
          {
            class: "filter-pill",
            type: "button",
            "aria-pressed": "false",
            onClick: () => {
              if (state.activeTags.has(tag.name)) state.activeTags.delete(tag.name);
              else state.activeTags.add(tag.name);
              const active = state.activeTags.has(tag.name);
              btn.classList.toggle("is-active", active);
              btn.setAttribute("aria-pressed", String(active));
              updateGrid();
            },
          },
          el("span", { text: tag.name }),
          el("span", { class: "pill-count", text: String(tag.count) })
        );
        tagPillEls.set(tag.name, btn);
        return btn;
      });
      sections.push(
        el(
          "section",
          { class: "sidebar-section" },
          el("h2", { class: "section-heading", text: "Tags" }),
          el("div", { class: "pill-list" }, ...pills)
        )
      );
    }

    // Metadata Filters
    const filterControls = [];
    for (const meta of data.metadata_schema) {
      if (meta.type === "number" && meta.min !== null && meta.max !== null) {
        filterControls.push(buildRangeControl(meta));
      } else if ((meta.type === "boolean" || meta.type === "string") && Array.isArray(meta.options)) {
        filterControls.push(buildEnumControl(meta));
      }
    }
    if (filterControls.length > 0) {
      sections.push(
        el(
          "section",
          { class: "sidebar-section" },
          el("h2", { class: "section-heading", text: "Metrics & Metadata" }),
          ...filterControls
        )
      );
    }

    // Reset button
    resetBtn = el("button", {
      class: "btn reset-btn",
      type: "button",
      disabled: true,
      text: "Reset filters",
      onClick: resetFilters,
    });
    const scrollArea = el("div", { class: "sidebar-scroll" }, ...sections);
    const resetFooter = el("div", { class: "reset-row" }, resetBtn);

    const backdrop = el("div", {
      class: "sidebar-backdrop",
      onClick: () => {
        state.drawerOpen = false;
        root.classList.remove("drawer-open");
      },
    });

    return [el("aside", { class: "sidebar", "aria-label": "Filters and layers" }, scrollArea, resetFooter), backdrop];
  }

  function tintTextDark(hex) {
    if (typeof hex !== "string" || !/^#[0-9a-f]{6}$/i.test(hex)) return "#eceff5";
    const r = Math.round(parseInt(hex.slice(1, 3), 16) * 0.35 + 255 * 0.65);
    const g = Math.round(parseInt(hex.slice(3, 5), 16) * 0.35 + 255 * 0.65);
    const b = Math.round(parseInt(hex.slice(5, 7), 16) * 0.35 + 255 * 0.65);
    return `rgb(${r}, ${g}, ${b})`;
  }

  // --- Build Card ---
  function createBadgeChip(badge) {
    const conf = formatConfidence(badge.confidence);
    const isEmpty = badge.kind === "empty";
    const isColored = badge.kind !== "regression" && !isEmpty;
    const style = isColored
      ? {
          "--chip-color": badge.color,
          "--chip-bg-dark": `${badge.color}24`,
          "--chip-border-dark": `${badge.color}55`,
          "--chip-ink-dark": tintTextDark(badge.color),
          "--chip-bg-light": `${badge.color}18`,
          "--chip-border-light": `${badge.color}48`,
          "--chip-ink-light": badge.ink || badge.color,
        }
      : null;
    const chip = el(
      "span",
      {
        class: `badge-chip${isColored ? " is-colored" : ""}${isEmpty ? " is-empty" : ""}`,
        style,
        title: conf ? `${badge.text} (${conf})` : badge.text,
      },
      isColored ? el("span", { class: "badge-dot", style: { backgroundColor: badge.color } }) : null,
      el("span", { class: "badge-text", text: badge.text }),
      conf ? el("span", { class: "badge-conf", text: conf }) : null
    );
    return chip;
  }

  function buildCard(sample) {
    const badgesByField = new Map();
    for (const b of sample.badges || []) {
      let arr = badgesByField.get(b.field);
      if (!arr) {
        arr = [];
        badgesByField.set(b.field, arr);
      }
      arr.push(b);
    }

    // Header
    const tags = sample.tags || [];
    const shownTags = tags.slice(0, 2).map((t) => el("span", { class: "tag-chip", text: t, title: t }));
    if (tags.length > 2) {
      shownTags.push(el("span", { class: "tag-more", text: `+${tags.length - 2}`, title: tags.slice(2).join(", ") }));
    }
    const header = el(
      "div",
      { class: "card-header" },
      el(
        "div",
        { class: "card-id-group" },
        el("span", { class: "card-id", text: sample.id, title: sample.id }),
        el(
          "div",
          { class: "card-meta-right" },
          el("span", { class: "card-dims", text: `${sample.width}×${sample.height}` }),
          createSourceAction(sample.source, { compact: true })
        )
      ),
      tags.length > 0 ? el("div", { class: "card-tags" }, ...shownTags) : null
    );

    // Media Stage (clean — zero badges over image)
    const overlays = (sample.overlays || []).map((ov) => {
      const img = el("img", {
        class: "stage-overlay",
        src: ov.uri,
        alt: "",
        "aria-hidden": "true",
        "data-key": ov.key,
      });
      registerMapList(overlayEls, ov.key, img);
      return img;
    });
    const stage = el(
      "div",
      { class: "stage", style: { aspectRatio: `${sample.width} / ${sample.height}` } },
      el("img", {
        src: sample.photo_uri,
        alt: sample.id,
        loading: "lazy",
        decoding: "async",
      }),
      ...overlays
    );

    // Card Body (grouped badges + compact metadata)
    const groupNodes = [];
    for (const grp of data.groups) {
      const rowNodes = [];
      for (const fld of grp.fields) {
        const list = badgesByField.get(fld.name);
        if (!list || list.length === 0) continue;
        const chips = list.map((b) => {
          const chip = createBadgeChip(b);
          registerMapList(badgeEls, b.key, chip);
          return chip;
        });
        rowNodes.push(
          el(
            "div",
            { class: `field-row${grp.group === null ? " is-standalone" : ""}` },
            el("span", { class: "field-name", text: grp.group === null ? fld.name : fld.short_label, title: fld.name }),
            el("div", { class: "badge-list" }, ...chips)
          )
        );
      }
      if (rowNodes.length > 0) {
        groupNodes.push(
          el(
            "div",
            { class: "group-block" },
            grp.group !== null ? el("span", { class: "group-label", text: grp.group }) : null,
            ...rowNodes
          )
        );
      }
    }

    const metaNodes = [];
    for (const meta of data.metadata_schema) {
      if (!(meta.key in sample.metadata)) continue;
      if (meta.type !== "number" && meta.type !== "boolean") continue;
      const val = sample.metadata[meta.key];
      const shown = sample.metadata_display[meta.key] ?? "";
      const valClass =
        meta.type === "boolean" ? `meta-v ${val ? "is-true" : "is-false"}` : "meta-v";
      metaNodes.push(
        el("span", { class: "meta-kv" }, el("span", { class: "meta-k", text: meta.key }), el("span", { class: valClass, text: shown }))
      );
    }

    const body = el(
      "div",
      { class: "card-body" },
      groupNodes.length > 0 ? el("div", { class: "field-groups" }, ...groupNodes) : null,
      metaNodes.length > 0 ? el("div", { class: "card-meta" }, ...metaNodes) : null
    );

    const card = el(
      "article",
      {
        class: "sample-card",
        tabindex: "0",
        role: "button",
        "aria-label": `Inspect sample ${sample.id}`,
        onClick: () => openLightbox(sample.index, card),
        onKeydown: (ev) => {
          if (ev.key === "Enter" || ev.key === " ") {
            ev.preventDefault();
            openLightbox(sample.index, card);
          }
        },
      },
      header,
      stage,
      body
    );

    cardByIndex.set(sample.index, card);
    return card;
  }

  // --- Lightbox ---
  function buildLightbox() {
    lbStageEl = el("div", { class: "lb-stage" });
    lbPrevBtn = el(
      "button",
      {
        class: "icon-btn",
        type: "button",
        "aria-label": "Previous sample",
        title: "Previous (←)",
        onClick: () => stepLightbox(-1),
      },
      icon("prev")
    );
    lbNextBtn = el(
      "button",
      {
        class: "icon-btn",
        type: "button",
        "aria-label": "Next sample",
        title: "Next (→)",
        onClick: () => stepLightbox(1),
      },
      icon("next")
    );
    lbPosEl = el("span", { class: "lb-position", text: "0 / 0" });

    let lbOpacityWrap = null;
    if (hasAnyOverlays) {
      lbOpacityReadout = el("span", { class: "opacity-value mono", text: "85%" });
      lbOpacitySlider = el("input", {
        class: "opacity-slider",
        type: "range",
        min: "0",
        max: "100",
        value: "85",
        "aria-label": "Mask opacity",
        onInput: () => applyOpacity(Number(lbOpacitySlider.value) / 100),
      });
      lbOpacityWrap = el("label", { class: "lb-opacity" }, el("span", { text: "Opacity" }), lbOpacitySlider, lbOpacityReadout);
    }

    lbTitleEl = el("h2", { class: "lb-title" });
    lbDimsEl = el("span", { class: "card-dims" });
    lbSourceEl = el("p", { class: "lb-source" });
    lbSourceRowEl = el("div", { class: "lb-source-row" });
    const closeBtn = el(
      "button",
      {
        class: "icon-btn",
        type: "button",
        "aria-label": "Close inspector",
        title: "Close (Esc)",
        onClick: closeLightbox,
      },
      icon("close")
    );
    lbBodyEl = el("div", { class: "lb-inspector-body" });

    lbStageWrapEl = el("div", { class: "lb-stage-wrap" }, lbStageEl);
    dialogEl = el(
      "dialog",
      { class: "lightbox", "aria-label": "Sample inspector" },
      el(
        "div",
        { class: "lb-main" },
        lbStageWrapEl,
        el(
          "div",
          { class: "lb-bar" },
          el("div", { class: "lb-nav" }, lbPrevBtn, lbPosEl, lbNextBtn),
          el("div", { class: "lb-controls" }, lbOpacityWrap)
        )
      ),
      el(
        "aside",
        { class: "lb-inspector" },
        el(
          "div",
          { class: "lb-inspector-head" },
          el(
            "div",
            { style: { minWidth: "0" } },
            el("div", { class: "lb-title-row" }, lbTitleEl, lbDimsEl),
            lbSourceRowEl
          ),
          closeBtn
        ),
        lbBodyEl
      )
    );

    dialogEl.addEventListener("close", () => {
      if (state.lastCardFocus && typeof state.lastCardFocus.focus === "function") {
        state.lastCardFocus.focus();
      }
      state.lastCardFocus = null;
      state.lightboxPos = -1;
    });

    dialogEl.addEventListener("click", (ev) => {
      if (ev.target === dialogEl) closeLightbox();
    });

    return dialogEl;
  }

  function fitLightboxStage(sample) {
    if (!lbStageWrapEl || !lbStageEl) return;
    const style = getComputedStyle(lbStageWrapEl);
    const padX = parseFloat(style.paddingLeft) + parseFloat(style.paddingRight);
    const padY = parseFloat(style.paddingTop) + parseFloat(style.paddingBottom);
    const availW = Math.max(80, lbStageWrapEl.clientWidth - padX);
    const availH = Math.max(80, lbStageWrapEl.clientHeight - padY);
    const scale = Math.min(availW / sample.width, availH / sample.height);
    lbStageEl.style.width = `${Math.max(1, Math.round(sample.width * scale))}px`;
    lbStageEl.style.height = `${Math.max(1, Math.round(sample.height * scale))}px`;
  }

  function openLightbox(sampleIndex, triggerEl) {
    const pos = state.filteredOrder.indexOf(sampleIndex);
    if (pos === -1) return;
    state.lastCardFocus = triggerEl || null;
    state.lightboxPos = pos;
    renderLightbox();
    if (!dialogEl.open) dialogEl.showModal();
    const sample = data.samples[state.filteredOrder[state.lightboxPos]];
    if (sample) fitLightboxStage(sample);
  }

  function closeLightbox() {
    if (dialogEl && dialogEl.open) dialogEl.close();
  }

  function stepLightbox(delta) {
    const total = state.filteredOrder.length;
    if (total === 0) return;
    state.lightboxPos = (state.lightboxPos + delta + total) % total;
    renderLightbox();
  }

  function renderLightbox() {
    const total = state.filteredOrder.length;
    const sampleIndex = state.filteredOrder[state.lightboxPos];
    const sample = data.samples[sampleIndex];
    if (!sample) return;

    lbTitleEl.textContent = sample.id;
    lbDimsEl.textContent = `${sample.width}×${sample.height}`;
    lbSourceRowEl.innerHTML = "";
    if (sample.source) {
      lbSourceEl.textContent = sample.source;
      lbSourceRowEl.append(lbSourceEl);
      const lbSourceAction = createSourceAction(sample.source, { compact: false });
      if (lbSourceAction) lbSourceRowEl.append(lbSourceAction);
      lbSourceRowEl.hidden = false;
    } else {
      lbSourceEl.textContent = "";
      lbSourceRowEl.hidden = true;
    }
    lbPosEl.textContent = `${state.lightboxPos + 1} / ${total}`;
    lbPrevBtn.disabled = total <= 1;
    lbNextBtn.disabled = total <= 1;

    // Stage
    lbStageEl.innerHTML = "";
    lbStageEl.style.aspectRatio = `${sample.width} / ${sample.height}`;
    lbStageEl.append(el("img", { src: sample.photo_uri, alt: sample.id }));
    for (const ov of sample.overlays || []) {
      lbStageEl.append(
        el("img", {
          class: "stage-overlay",
          src: ov.uri,
          alt: "",
          "aria-hidden": "true",
          "data-key": ov.key,
          hidden: !isLeafVisible(ov.key),
        })
      );
    }
    if (dialogEl && dialogEl.open) fitLightboxStage(sample);

    // Inspector body
    lbBodyEl.innerHTML = "";
    lbLeafCheckboxes = [];

    // Tags
    if (sample.tags && sample.tags.length > 0) {
      lbBodyEl.append(
        el(
          "section",
          { class: "inspector-section" },
          el("h3", { class: "inspector-heading", text: "Tags" }),
          el("div", { class: "pill-list" }, ...sample.tags.map((t) => el("span", { class: "tag-chip", text: t, style: { maxWidth: "none" } })))
        )
      );
    }

    // Overlay layers on this sample (bidirectionally synced)
    if (sample.overlays && sample.overlays.length > 0) {
      const layerToggles = sample.overlays.map((ov) => {
        const cb = el("input", {
          class: "tree-check",
          type: "checkbox",
          checked: state.leafVisible.get(ov.key) !== false,
          onChange: () => {
            state.leafVisible.set(ov.key, cb.checked);
            syncVisibility();
          },
        });
        lbLeafCheckboxes.push({ key: ov.key, input: cb });
        return el(
          "label",
          { class: "inspector-layer-toggle" },
          cb,
          el("span", { class: "leaf-swatch is-mask", style: { backgroundColor: `${ov.color}55`, color: ov.color } }),
          el("span", { class: "tree-title", text: `${ov.field} · ${ov.leaf}` })
        );
      });
      lbBodyEl.append(
        el("section", { class: "inspector-section" }, el("h3", { class: "inspector-heading", text: "Overlays" }), ...layerToggles)
      );
    }

    // Badges grouped by field
    const badgesByField = new Map();
    for (const b of sample.badges || []) {
      let arr = badgesByField.get(b.field);
      if (!arr) {
        arr = [];
        badgesByField.set(b.field, arr);
      }
      arr.push(b);
    }
    if (badgesByField.size > 0) {
      const groupNodes = [];
      for (const grp of data.groups) {
        const rowNodes = [];
        for (const fld of grp.fields) {
          const list = badgesByField.get(fld.name);
          if (!list || list.length === 0) continue;
          rowNodes.push(
            el(
              "div",
              { class: `inspector-row${grp.group === null ? " is-standalone" : ""}` },
              el("span", {
                class: "inspector-row-label",
                text: grp.group === null ? fld.name : fld.short_label,
                title: fld.name,
              }),
              el("div", { class: "inspector-badge-list" }, ...list.map(createBadgeChip))
            )
          );
        }
        if (rowNodes.length > 0) {
          groupNodes.push(
            el(
              "div",
              { class: "inspector-group" },
              grp.group !== null ? el("span", { class: "inspector-group-label", text: grp.group }) : null,
              ...rowNodes
            )
          );
        }
      }
      if (groupNodes.length > 0) {
        lbBodyEl.append(
          el("section", { class: "inspector-section" }, el("h3", { class: "inspector-heading", text: "Labels" }), ...groupNodes)
        );
      }
    }

    // Full metadata table
    const metaKeys = Object.keys(sample.metadata);
    if (metaKeys.length > 0) {
      const rows = metaKeys.map((k) => {
        const val = sample.metadata[k];
        const shown = sample.metadata_display[k] ?? "";
        const valCls = typeof val === "boolean" ? (val ? "is-true" : "is-false") : "";
        return el("tr", null, el("td", { text: k }), el("td", { class: valCls, text: shown }));
      });
      lbBodyEl.append(
        el(
          "section",
          { class: "inspector-section" },
          el("h3", { class: "inspector-heading", text: "Metadata" }),
          el("table", { class: "meta-table" }, el("tbody", null, ...rows))
        )
      );
    }
  }

  // --- Global Keyboard Shortcuts ---
  document.addEventListener("keydown", (ev) => {
    if (isTypingTarget(ev.target)) return;
    if (dialogEl && dialogEl.open) {
      if (ev.key === "ArrowLeft") {
        ev.preventDefault();
        stepLightbox(-1);
      } else if (ev.key === "ArrowRight") {
        ev.preventDefault();
        stepLightbox(1);
      }
    }
  });

  window.addEventListener("resize", () => {
    if (dialogEl && dialogEl.open && state.lightboxPos >= 0) {
      const sample = data.samples[state.filteredOrder[state.lightboxPos]];
      if (sample) fitLightboxStage(sample);
    }
  });

  // --- Mount App ---
  gridEl = el("div", { class: "sample-grid" }, ...data.samples.map(buildCard));
  emptyEl = el(
    "div",
    { class: "empty-state", hidden: true },
    el("h2", { class: "empty-title", text: data.samples.length === 0 ? "No samples in dataset" : "No matching samples" }),
    el("p", {
      class: "empty-desc",
      text:
        data.samples.length === 0
          ? "Add samples to the dataset and re-render to inspect them here."
          : "Adjust your search query, tags, or metric filters to bring samples back into view.",
    }),
    data.samples.length > 0
      ? el("button", { class: "btn btn-primary", type: "button", text: "Reset all filters", onClick: resetFilters })
      : null
  );

  const [sidebarEl, backdropEl] = buildSidebar();
  root.append(buildTopbar(), sidebarEl, backdropEl, el("main", { class: "main-area" }, gridEl, emptyEl), buildLightbox());

  applyTheme("dark");
  applyDensity("s");
  if (hasAnyOverlays) applyOpacity(0.85);
  syncVisibility();
  updateGrid();
})();
