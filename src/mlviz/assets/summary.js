/* mlviz standalone dataset summary — pure DOM construction, zero innerHTML, zero external requests */
(function () {
  "use strict";

  const SVG_NS = "http://www.w3.org/2000/svg";
  const DATA = JSON.parse(document.getElementById("mlviz-summary-data").textContent);

  const state = {
    sourceIndex: null, // null = all sources; integer = index into DATA.sources
    tab: "overview",
    theme: "dark",
    search: new Map(),
    sort: new Map(),
  };

  function ownGet(obj, key) {
    return obj && Object.prototype.hasOwnProperty.call(obj, key) ? obj[key] : undefined;
  }

  function el(tag, attrs, children) {
    const node = document.createElement(tag);
    if (attrs) {
      for (const [k, v] of Object.entries(attrs)) {
        if (v === undefined || v === null || v === false) continue;
        if (k === "class") node.className = v;
        else if (k === "text") node.textContent = v;
        else if (k === "style" && typeof v === "object") {
          for (const [sk, sv] of Object.entries(v)) {
            if (sv === undefined || sv === null) continue;
            if (sk.startsWith("--") || sk.includes("-")) node.style.setProperty(sk, String(sv));
            else node.style[sk] = String(sv);
          }
        } else if (k.startsWith("on") && typeof v === "function") {
          node.addEventListener(k.slice(2).toLowerCase(), v);
        } else if (v === true) {
          node.setAttribute(k, "");
        } else {
          node.setAttribute(k, String(v));
        }
      }
    }
    if (children) {
      for (const child of Array.isArray(children) ? children : [children]) {
        if (child === null || child === undefined || child === false) continue;
        node.appendChild(typeof child === "string" ? document.createTextNode(child) : child);
      }
    }
    return node;
  }

  function svgEl(tag, attrs, children) {
    const node = document.createElementNS(SVG_NS, tag);
    if (attrs) {
      for (const [k, v] of Object.entries(attrs)) {
        if (v === undefined || v === null) continue;
        node.setAttribute(k, String(v));
      }
    }
    if (children) {
      for (const child of Array.isArray(children) ? children : [children]) {
        if (child === null || child === undefined || child === false) continue;
        node.appendChild(typeof child === "string" ? document.createTextNode(child) : child);
      }
    }
    return node;
  }

  function fmtInt(n) {
    if (n === null || n === undefined) return "—";
    if (n >= 1e6) return (n / 1e6).toFixed(2) + "M";
    return Math.round(n).toLocaleString("en-US");
  }

  function fmtNum(v) {
    if (v === null || v === undefined || !Number.isFinite(v)) return "—";
    const abs = Math.abs(v);
    if (abs > 0 && (abs < 1e-3 || abs >= 1e5)) return v.toExponential(2);
    const s = v.toFixed(3).replace(/\.?0+$/, "");
    return s === "-0" || s === "" ? "0" : s;
  }

  function fmtPct(num, den) {
    if (!den || den <= 0) return "0.0%";
    return ((num / den) * 100).toFixed(1) + "%";
  }

  function countPctNodes(count, den) {
    return [fmtInt(count), el("span", { class: "val-pct", text: `(${fmtPct(count, den)})` })];
  }

  function activeSlice() {
    if (state.sourceIndex !== null && DATA.sources[state.sourceIndex]) {
      return DATA.sources[state.sourceIndex].slice;
    }
    return DATA.overall;
  }

  function activeSplits(slice) {
    return DATA.split_order.filter((s) => Object.prototype.hasOwnProperty.call(slice.splits, s));
  }

  function buildTaskTabs() {
    const groupCounts = new Map();
    for (const meta of DATA.tasks) {
      if (meta.kind === "numeric" && meta.group) {
        groupCounts.set(meta.group, (groupCounts.get(meta.group) || 0) + 1);
      }
    }
    const tabs = [];
    const numericGroups = new Map();
    for (const meta of DATA.tasks) {
      const shouldGroup = meta.kind === "numeric" && meta.group && (groupCounts.get(meta.group) || 0) >= 2;
      if (shouldGroup) {
        if (!numericGroups.has(meta.group)) {
          const entry = { id: `group:${meta.group}`, label: meta.group, kind: "numeric", metas: [] };
          numericGroups.set(meta.group, entry);
          tabs.push(entry);
        }
        numericGroups.get(meta.group).metas.push(meta);
      } else {
        tabs.push({ id: `task:${meta.name}`, label: meta.name, kind: meta.kind, metas: [meta] });
      }
    }
    return tabs;
  }

  const TASK_TABS = buildTaskTabs();

  function tabOverview(tab, slice, splits) {
    if (tab.metas.length === 1) {
      return ownGet(slice.overviews, tab.metas[0].name) || { kind: tab.kind, severity: "ok", details: "—", alerts: [] };
    }
    let totalMissing = 0;
    for (const meta of tab.metas) {
      const perSplit = ownGet(slice.tasks, meta.name) || {};
      for (const s of splits) {
        const entry = ownGet(perSplit, s);
        if (entry) totalMissing += entry.missing || 0;
      }
    }
    const alerts = totalMissing > 0 ? [{ text: `${fmtInt(totalMissing)} missing`, level: "warn" }] : [];
    return {
      kind: `numeric ×${tab.metas.length}`,
      severity: alerts.length ? "warn" : "ok",
      details: tab.metas.map((m) => m.short_label).join(", "),
      alerts,
    };
  }

  function computeCategorySummary(meta, slice, splits) {
    const perSplit = ownGet(slice.tasks, meta.name) || {};
    const active = splits.filter((s) => ownGet(perSplit, s));
    const classes = meta.classes || [];
    const totalMissing = active.reduce((acc, s) => acc + (ownGet(perSplit, s).missing || 0), 0);
    const classTotals = new Map();
    let zeroClasses = 0;
    for (const c of classes) {
      const sum = active.reduce((acc, s) => acc + (ownGet(ownGet(perSplit, s).counts, c) || 0), 0);
      classTotals.set(c, sum);
      if (sum === 0) zeroClasses += 1;
    }
    const positiveTotals = Array.from(classTotals.values()).filter((v) => v > 0);
    const maxTotal = positiveTotals.length ? Math.max(...positiveTotals) : 0;
    const minTotal = positiveTotals.length ? Math.min(...positiveTotals) : 0;
    const imbalance = minTotal > 0 ? maxTotal / minTotal : null;
    const grandTotal = active.reduce((acc, s) => acc + (ownGet(perSplit, s).total || 0), 0);
    return { perSplit, active, classes, totalMissing, classTotals, zeroClasses, imbalance, grandTotal };
  }

  function selectTab(tabId) {
    state.tab = tabId;
    window.scrollTo({ top: 0, behavior: "auto" });
    render();
  }

  function themeIcon(isDark) {
    if (isDark) {
      return svgEl("svg", { width: 15, height: 15, viewBox: "0 0 24 24", fill: "none", stroke: "currentColor", "stroke-width": 1.8, "stroke-linecap": "round", "stroke-linejoin": "round", "aria-hidden": "true" }, [
        svgEl("circle", { cx: 12, cy: 12, r: 4 }),
        svgEl("path", { d: "M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41M2 12h2M20 12h2M6.34 17.66l-1.41 1.41M19.07 4.93l-1.41 1.41" }),
      ]);
    }
    return svgEl("svg", { width: 15, height: 15, viewBox: "0 0 24 24", fill: "none", stroke: "currentColor", "stroke-width": 1.8, "stroke-linecap": "round", "stroke-linejoin": "round", "aria-hidden": "true" }, [
      svgEl("path", { d: "M21 12.79A9 9 0 1 1 11.21 3a7 7 0 0 0 9.79 9.79z" }),
    ]);
  }

  function chevronIcon() {
    return svgEl("svg", { width: 14, height: 14, viewBox: "0 0 24 24", fill: "none", stroke: "currentColor", "stroke-width": 2, "stroke-linecap": "round", "stroke-linejoin": "round", "aria-hidden": "true" }, [
      svgEl("path", { d: "M9 18l6-6-6-6" }),
    ]);
  }

  function alertIcon(ok) {
    if (ok) {
      return svgEl("svg", { width: 15, height: 15, viewBox: "0 0 24 24", fill: "none", stroke: "currentColor", "stroke-width": 2, "stroke-linecap": "round", "stroke-linejoin": "round", "aria-hidden": "true" }, [
        svgEl("path", { d: "M20 6L9 17l-5-5" }),
      ]);
    }
    return svgEl("svg", { width: 15, height: 15, viewBox: "0 0 24 24", fill: "none", stroke: "currentColor", "stroke-width": 2, "stroke-linecap": "round", "stroke-linejoin": "round", "aria-hidden": "true" }, [
      svgEl("path", { d: "M12 9v4M12 17h.01" }),
      svgEl("path", { d: "M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z" }),
    ]);
  }

  function closeIcon() {
    return svgEl("svg", { width: 13, height: 13, viewBox: "0 0 24 24", fill: "none", stroke: "currentColor", "stroke-width": 2, "stroke-linecap": "round", "stroke-linejoin": "round", "aria-hidden": "true" }, [
      svgEl("path", { d: "M18 6L6 18M6 6l12 12" }),
    ]);
  }

  let tooltipNode = null;
  function showTooltip(text, ev) {
    if (!tooltipNode) {
      tooltipNode = el("div", { class: "tooltip", hidden: true });
      document.body.appendChild(tooltipNode);
    }
    tooltipNode.textContent = text;
    tooltipNode.hidden = false;
    const rect = tooltipNode.getBoundingClientRect();
    const x = Math.min(ev.clientX + 12, window.innerWidth - rect.width - 12);
    const y = Math.max(8, ev.clientY - rect.height - 10);
    tooltipNode.style.left = Math.max(8, x) + "px";
    tooltipNode.style.top = y + "px";
  }

  function hideTooltip() {
    if (tooltipNode) tooltipNode.hidden = true;
  }

  function splitLegend(splits) {
    return el("div", { class: "legend" }, splits.map((s) =>
      el("span", { class: "legend-item" }, [
        el("span", { class: "dot", style: { backgroundColor: DATA.split_colors[s] } }),
        s,
      ])
    ));
  }

  function alertChip(alert) {
    const cls = alert.level === "bad" ? "chip chip-bad" : alert.level === "warn" ? "chip chip-warn" : "chip chip-ok";
    return el("span", { class: cls, text: alert.text });
  }

  function buildChrome(slice, splits) {
    const controls = [];
    if (DATA.sources.length > 1) {
      const isFiltered = state.sourceIndex !== null;
      const sel = el("select", {
        class: "select-input",
        id: "source-filter",
        "data-filtered": isFiltered ? "true" : "false",
        "aria-label": "Filter by source",
        onchange: (ev) => {
          const val = ev.target.value;
          state.sourceIndex = val === "" ? null : Number(val);
          render();
        },
      }, [
        el("option", { value: "", selected: !isFiltered, text: `All sources (${DATA.sources.length})` }),
        ...DATA.sources.map((src, idx) =>
          el("option", { value: String(idx), selected: state.sourceIndex === idx, text: src.name })
        ),
      ]);
      const clearBtn = isFiltered
        ? el("button", {
          type: "button",
          class: "icon-btn",
          id: "source-clear",
          title: "Show all sources",
          "aria-label": "Show all sources",
          onclick: () => {
            state.sourceIndex = null;
            render();
          },
        }, [closeIcon()])
        : null;
      controls.push(el("div", { class: "control-group" }, [
        el("span", { class: "control-label", text: "Source" }),
        sel,
        clearBtn,
      ]));
    }

    const themeBtn = el("button", {
      type: "button",
      class: "icon-btn",
      id: "theme-toggle",
      title: state.theme === "dark" ? "Switch to light theme" : "Switch to dark theme",
      "aria-label": state.theme === "dark" ? "Switch to light theme" : "Switch to dark theme",
      onclick: () => {
        state.theme = state.theme === "dark" ? "light" : "dark";
        document.documentElement.setAttribute("data-theme", state.theme);
        render();
      },
    }, [themeIcon(state.theme === "dark")]);
    controls.push(themeBtn);

    const topbar = el("div", { class: "topbar" }, [
      el("div", { class: "topbar-left" }, [
        el("h1", { class: "brand-title", text: DATA.title }),
        el("span", { class: "meta-pill", id: "total-pill", text: `${fmtInt(slice.total_rows)} samples · ${splits.length} splits` }),
      ]),
      el("div", { class: "topbar-right" }, controls),
    ]);

    const tabButtons = [
      el("button", {
        type: "button",
        role: "tab",
        class: "tab-btn",
        "data-tab": "overview",
        "aria-selected": state.tab === "overview" ? "true" : "false",
        onclick: () => selectTab("overview"),
        text: "Overview",
      }),
      ...TASK_TABS.map((tab) => {
        const ov = tabOverview(tab, slice, splits);
        const dot = ov.severity === "bad"
          ? el("span", { class: "tab-dot tab-dot-bad", title: "Data leak detected" })
          : ov.severity === "warn"
            ? el("span", { class: "tab-dot tab-dot-warn", title: "Missing or unseen values" })
            : null;
        return el("button", {
          type: "button",
          role: "tab",
          class: "tab-btn",
          "data-tab": tab.id,
          "aria-selected": state.tab === tab.id ? "true" : "false",
          onclick: () => selectTab(tab.id),
        }, [tab.label, dot]);
      }),
    ];

    const tabbar = el("div", { class: "tabbar-wrap" }, [
      el("nav", { class: "tabbar", role: "tablist", "aria-label": "Dataset sections" }, tabButtons),
    ]);

    return el("header", { class: "chrome" }, [topbar, tabbar]);
  }

  function buildSplitsPanel(slice, splits) {
    const strip = el("div", { class: "split-strip" }, splits.map((s) => {
      const n = ownGet(slice.splits, s) || 0;
      return el("div", { class: "split-stat" }, [
        el("span", { class: "dot", style: { backgroundColor: DATA.split_colors[s] } }),
        el("span", { class: "control-label", text: s }),
        el("span", { class: "split-stat-value", text: fmtInt(n) }),
        el("span", { class: "split-stat-share", text: `(${fmtPct(n, slice.total_rows)})` }),
      ]);
    }));

    const bar = el("div", { class: "stacked-bar", role: "img", "aria-label": "Split distribution" }, splits.map((s) => {
      const n = ownGet(slice.splits, s) || 0;
      if (n <= 0) return null;
      const pct = slice.total_rows > 0 ? (n / slice.total_rows) * 100 : 0;
      return el("div", {
        class: "stacked-seg",
        style: { width: pct + "%", backgroundColor: DATA.split_colors[s] },
        onmousemove: (ev) => showTooltip(`${s}: ${fmtInt(n)} (${fmtPct(n, slice.total_rows)})`, ev),
        onmouseleave: hideTooltip,
      });
    }));

    return el("section", { class: "panel", id: "splits-panel" }, [
      el("div", { class: "panel-header" }, [
        el("h2", { class: "panel-title", text: "Splits" }),
        splitLegend(splits),
      ]),
      strip,
      bar,
    ]);
  }

  function buildSourcesPanel() {
    const rows = DATA.sources.map((src, idx) => {
      const isActive = state.sourceIndex === idx;
      const total = src.slice.total_rows;
      const splitCells = DATA.split_order.map((s) => {
        const val = ownGet(src.slice.splits, s) || 0;
        return el("td", { class: val === 0 ? "cell-warn" : "" }, countPctNodes(val, total));
      });
      const distBar = el("div", { class: "stacked-bar" }, DATA.split_order.map((s) => {
        const val = ownGet(src.slice.splits, s) || 0;
        if (val <= 0) return null;
        return el("div", {
          class: "stacked-seg",
          style: { width: (total > 0 ? (val / total) * 100 : 0) + "%", backgroundColor: DATA.split_colors[s] },
          onmousemove: (ev) => showTooltip(`${src.name} · ${s}: ${fmtInt(val)} (${fmtPct(val, total)})`, ev),
          onmouseleave: hideTooltip,
        });
      }));
      const toggle = () => {
        state.sourceIndex = state.sourceIndex === idx ? null : idx;
        render();
      };
      return el("tr", {
        class: "source-row",
        "data-source-index": String(idx),
        "data-source": src.name,
        "data-active": isActive ? "true" : "false",
        tabindex: "0",
        onclick: toggle,
        onkeydown: (ev) => {
          if (ev.key === "Enter" || ev.key === " ") {
            ev.preventDefault();
            toggle();
          }
        },
      }, [
        el("td", null, [
          el("span", { class: "entity-cell" }, [
            el("span", { class: "dot", style: { backgroundColor: src.color } }),
            src.name,
          ]),
        ]),
        ...splitCells,
        el("td", { text: fmtInt(total) }),
        el("td", { class: "source-dist-cell" }, [distBar]),
      ]);
    });

    return el("section", { class: "panel", id: "sources-panel" }, [
      el("div", { class: "panel-header" }, [
        el("h2", { class: "panel-title", text: "Sources" }),
        state.sourceIndex === null
          ? el("span", { class: "panel-hint", text: "Click a row to filter" })
          : el("button", {
            type: "button",
            class: "link-btn",
            id: "sources-reset",
            onclick: () => {
              state.sourceIndex = null;
              render();
            },
            text: "Show all sources",
          }),
      ]),
      el("div", { class: "table-wrap" }, [
        el("table", { class: "data-table", id: "source-matrix" }, [
          el("thead", null, [
            el("tr", null, [
              el("th", { text: "Source" }),
              ...DATA.split_order.map((s) => el("th", { text: s })),
              el("th", { text: "Total" }),
              el("th", { text: "Share" }),
            ]),
          ]),
          el("tbody", null, rows),
        ]),
      ]),
    ]);
  }

  function buildTasksPanel(slice, splits) {
    const taskRows = TASK_TABS.map((tab) => {
      const ov = tabOverview(tab, slice, splits);
      const statusNodes = ov.alerts.length
        ? ov.alerts.map(alertChip)
        : [el("span", { class: "status-ok-text", text: "OK" })];
      const openTab = () => selectTab(tab.id);
      return el("tr", {
        class: "task-row",
        "data-open-tab": tab.id,
        tabindex: "0",
        onclick: openTab,
        onkeydown: (ev) => {
          if (ev.key === "Enter" || ev.key === " ") {
            ev.preventDefault();
            openTab();
          }
        },
      }, [
        el("td", { class: "task-name-cell", text: tab.label }),
        el("td", { class: "align-left" }, [el("span", { class: "chip", text: ov.kind })]),
        el("td", { class: "align-left task-details-cell", text: ov.details }),
        el("td", { class: "task-status-cell" }, [el("span", { class: "status-chips" }, statusNodes)]),
        el("td", { class: "chevron-cell" }, [chevronIcon()]),
      ]);
    });

    return el("section", { class: "panel", id: "tasks-panel" }, [
      el("div", { class: "panel-header" }, [
        el("h2", { class: "panel-title", text: "Tasks" }),
        el("span", { class: "panel-hint", text: "Click a task to inspect" }),
      ]),
      el("div", { class: "table-wrap" }, [
        el("table", { class: "data-table", id: "tasks-summary-table" }, [
          el("thead", null, [
            el("tr", null, [
              el("th", { text: "Task" }),
              el("th", { class: "align-left", text: "Kind" }),
              el("th", { class: "align-left", text: "Details" }),
              el("th", { text: "Status" }),
              el("th", { "aria-label": "Open" }),
            ]),
          ]),
          el("tbody", null, taskRows),
        ]),
      ]),
    ]);
  }

  function buildOverviewTab(slice, splits) {
    const sections = [buildSplitsPanel(slice, splits)];
    if (DATA.sources.length > 1) sections.push(buildSourcesPanel());
    sections.push(buildTasksPanel(slice, splits));
    return sections;
  }

  function buildCategoryTab(meta, slice, splits) {
    const info = computeCategorySummary(meta, slice, splits);
    const { perSplit, active, classes, classTotals, imbalance, grandTotal } = info;
    const isCompact = classes.length >= 2 && classes.length <= 10 && meta.unit !== "labels";
    const ov = ownGet(slice.overviews, meta.name);

    const chips = [el("span", { class: "chip", text: meta.unit || "samples" })];
    if (imbalance !== null && imbalance >= 1.05) {
      chips.push(el("span", {
        class: "chip " + (imbalance >= 5 ? "chip-warn" : ""),
        text: `max/min ${imbalance.toFixed(1)}x`,
      }));
    }
    if (ov && ov.alerts) {
      for (const alert of ov.alerts) chips.push(alertChip(alert));
    }

    if (isCompact) {
      const stripRows = active.map((s) => {
        const entry = ownGet(perSplit, s);
        const sumCounts = classes.reduce((acc, c) => acc + (ownGet(entry.counts, c) || 0), 0);
        const bar = el("div", { class: "stacked-bar" }, classes.map((c) => {
          const val = ownGet(entry.counts, c) || 0;
          if (val <= 0) return null;
          return el("div", {
            class: "stacked-seg",
            style: { width: (sumCounts > 0 ? (val / sumCounts) * 100 : 0) + "%", backgroundColor: ownGet(meta.class_colors, c) },
            onmousemove: (ev) => showTooltip(`${s} · ${c}: ${fmtInt(val)} (${fmtPct(val, sumCounts)})`, ev),
            onmouseleave: hideTooltip,
          });
        }));
        return el("div", { class: "prop-strip-row" }, [
          el("span", { class: "prop-strip-label", text: s }),
          bar,
        ]);
      });

      const tableRows = classes.map((c) => {
        const totalC = classTotals.get(c) || 0;
        const isZero = totalC === 0;
        return el("tr", { class: isZero ? "row-zero" : "" }, [
          el("td", null, [
            el("span", { class: "entity-cell" }, [
              el("span", { class: "dot", style: { backgroundColor: ownGet(meta.class_colors, c) } }),
              c,
              isZero ? el("span", { class: "chip chip-warn", text: "0" }) : null,
            ]),
          ]),
          ...active.map((s) => {
            const entry = ownGet(perSplit, s);
            const val = ownGet(entry.counts, c) || 0;
            return el("td", { class: val === 0 ? "cell-warn" : "" }, countPctNodes(val, entry.total));
          }),
          el("td", null, countPctNodes(totalC, grandTotal)),
        ]);
      });

      return el("section", { class: "panel", "data-task": meta.name }, [
        el("div", { class: "panel-header" }, [
          el("div", { class: "panel-title-row" }, [
            el("h2", { class: "panel-title", text: meta.name }),
            ...chips,
          ]),
          el("div", { class: "prop-legend" }, classes.map((c) =>
            el("span", { class: "legend-item" }, [
              el("span", { class: "dot", style: { backgroundColor: ownGet(meta.class_colors, c) } }),
              c,
            ])
          )),
        ]),
        el("div", { class: "prop-strips" }, stripRows),
        el("div", { class: "table-wrap" }, [
          el("table", { class: "data-table" }, [
            el("thead", null, [
              el("tr", null, [
                el("th", { text: "Class" }),
                ...active.map((s) => el("th", { text: s })),
                el("th", { text: "Total" }),
              ]),
            ]),
            el("tbody", null, tableRows),
          ]),
        ]),
      ]);
    }

    const rowsContainer = el("div", { class: "cat-rows-body" });
    const sortBy = state.sort.get(meta.name) || "count_desc";

    const controls = [
      el("input", {
        type: "search",
        class: "search-input",
        placeholder: "Filter classes…",
        value: state.search.get(meta.name) || "",
        "aria-label": `Filter classes in ${meta.name}`,
        oninput: (ev) => {
          state.search.set(meta.name, ev.target.value);
          updateCategoryRows(rowsContainer, meta, perSplit, active, classTotals);
        },
      }),
      el("select", {
        class: "select-input",
        "aria-label": `Sort classes in ${meta.name}`,
        onchange: (ev) => {
          state.sort.set(meta.name, ev.target.value);
          updateCategoryRows(rowsContainer, meta, perSplit, active, classTotals);
        },
      }, [
        el("option", { value: "count_desc", selected: sortBy === "count_desc", text: "Count ↓" }),
        el("option", { value: "count_asc", selected: sortBy === "count_asc", text: "Count ↑" }),
        el("option", { value: "drift_desc", selected: sortBy === "drift_desc", text: "Split drift ↓" }),
        el("option", { value: "name", selected: sortBy === "name", text: "Name" }),
      ]),
    ];

    updateCategoryRows(rowsContainer, meta, perSplit, active, classTotals);

    return el("section", { class: "panel", "data-task": meta.name }, [
      el("div", { class: "panel-header" }, [
        el("div", { class: "panel-title-row" }, [
          el("h2", { class: "panel-title", text: meta.name }),
          ...chips,
        ]),
        el("div", { class: "task-controls" }, controls),
      ]),
      el("p", { class: "chart-caption", text: "Bars normalized by split share (%) so splits share one scale; labels show count (% of split)." }),
      el("div", { class: "cat-list" }, [
        el("div", { class: "cat-header" }, [
          el("span", { text: `Class (${classes.length})` }),
          splitLegend(active),
        ]),
        rowsContainer,
      ]),
    ]);
  }

  function classSplitDrift(className, perSplit, active) {
    if (active.length < 2) return 0;
    const shares = active.map((s) => {
      const entry = ownGet(perSplit, s);
      return entry.total > 0 ? (ownGet(entry.counts, className) || 0) / entry.total : 0;
    });
    return Math.max(...shares) - Math.min(...shares);
  }

  function updateCategoryRows(container, meta, perSplit, active, classTotals) {
    while (container.firstChild) container.removeChild(container.firstChild);
    const query = (state.search.get(meta.name) || "").trim().toLowerCase();
    const sortBy = state.sort.get(meta.name) || "count_desc";

    const filtered = (meta.classes || []).filter((c) => !query || c.toLowerCase().includes(query));
    filtered.sort((a, b) => {
      if (sortBy === "name") return a.localeCompare(b);
      if (sortBy === "count_asc") return (classTotals.get(a) || 0) - (classTotals.get(b) || 0) || a.localeCompare(b);
      if (sortBy === "drift_desc") {
        return classSplitDrift(b, perSplit, active) - classSplitDrift(a, perSplit, active) || a.localeCompare(b);
      }
      return (classTotals.get(b) || 0) - (classTotals.get(a) || 0) || a.localeCompare(b);
    });

    if (!filtered.length) {
      container.appendChild(el("div", { class: "empty-state", text: "No classes match filter." }));
      return;
    }

    let maxShare = 0;
    for (const c of filtered) {
      for (const s of active) {
        const entry = ownGet(perSplit, s);
        const share = entry.total > 0 ? (ownGet(entry.counts, c) || 0) / entry.total : 0;
        if (share > maxShare) maxShare = share;
      }
    }

    for (const c of filtered) {
      const isZero = (classTotals.get(c) || 0) === 0;
      const barLines = active.map((s) => {
        const entry = ownGet(perSplit, s);
        const count = ownGet(entry.counts, c) || 0;
        const share = entry.total > 0 ? count / entry.total : 0;
        const widthPct = maxShare > 0 ? (share / maxShare) * 100 : 0;
        return el("div", { class: "bar-line" }, [
          el("div", { class: "bar-track" }, [
            el("div", {
              class: "bar-fill",
              style: { width: widthPct + "%", backgroundColor: DATA.split_colors[s] },
              onmousemove: (ev) => showTooltip(`${c} · ${s}: ${fmtInt(count)} (${fmtPct(count, entry.total)})`, ev),
              onmouseleave: hideTooltip,
            }),
          ]),
          el("span", { class: "bar-val" }, countPctNodes(count, entry.total)),
        ]);
      });

      container.appendChild(el("div", { class: "cat-row", "data-zero": isZero ? "true" : "false" }, [
        el("div", { class: "cat-name", title: c }, [
          el("span", { class: "dot", style: { backgroundColor: ownGet(meta.class_colors, c) } }),
          el("span", { class: "cat-name-text", text: c }),
          isZero ? el("span", { class: "chip chip-warn", text: "0" }) : null,
        ]),
        el("div", { class: "cat-bars" }, barLines),
      ]));
    }
  }

  function edgesEqual(a, b) {
    if (a.length !== b.length) return false;
    for (let i = 0; i < a.length; i++) {
      if (Math.abs(a[i] - b[i]) > 1e-9) return false;
    }
    return true;
  }

  function buildHistogramSvg(seriesList, opts) {
    const withHist = seriesList.filter((item) => item.hist && item.hist.length > 0 && item.binEdges && item.binEdges.length === item.hist.length + 1);
    const boxStats = opts.boxStats || [];
    if (!withHist.length && !boxStats.length) {
      return el("div", { class: "empty-state", text: "No finite values." });
    }

    let gMin = Infinity;
    let gMax = -Infinity;
    let maxShare = 0;
    for (const item of boxStats) {
      gMin = Math.min(gMin, item.min);
      gMax = Math.max(gMax, item.max);
    }
    for (const item of withHist) {
      gMin = Math.min(gMin, item.binEdges[0]);
      gMax = Math.max(gMax, item.binEdges[item.binEdges.length - 1]);
      const den = item.denominator || 1;
      for (const h of item.hist) maxShare = Math.max(maxShare, h / den);
    }

    const constant = gMin === gMax;
    const xMin = constant ? gMin - 0.5 : gMin;
    const xMax = constant ? gMax + 0.5 : gMax;
    const span = xMax - xMin || 1;

    const W = opts.width || 760;
    const padL = opts.padL || 62;
    const padR = opts.padR || 20;
    const plotW = W - padL - padR;
    const xOf = (val) => padL + ((val - xMin) / span) * plotW;

    const boxTop = 14;
    const rowH = 26;
    const boxH = boxStats.length ? boxStats.length * rowH : 0;
    const histTop = boxStats.length ? boxTop + boxH + 22 : 12;
    const histH = opts.histH || 104;
    const totalH = histTop + histH + 26;
    const gridTop = boxStats.length ? boxTop : histTop;

    const svg = svgEl("svg", {
      class: "chart-svg",
      viewBox: `0 0 ${W} ${totalH}`,
      role: "img",
      "aria-label": opts.ariaLabel || "Distribution chart",
    });

    const ticks = constant ? [gMin] : [0, 0.25, 0.5, 0.75, 1].map((t) => xMin + t * span);
    for (const tv of ticks) {
      const tx = xOf(tv);
      svg.appendChild(svgEl("line", { x1: tx, y1: gridTop, x2: tx, y2: histTop + histH, stroke: "var(--grid-line)", "stroke-width": 1 }));
      svg.appendChild(svgEl("text", { x: tx, y: histTop + histH + 17, fill: "var(--text-muted)", "font-size": 10.5, "text-anchor": "middle", "font-family": "var(--font-mono)" }, fmtNum(tv)));
    }

    boxStats.forEach((st, idx) => {
      const cy = boxTop + idx * rowH + rowH / 2;
      svg.appendChild(svgEl("text", { x: padL - 10, y: cy + 4, fill: "var(--text-secondary)", "font-size": 11.5, "text-anchor": "end" }, st.name));
      const x0 = xOf(st.min);
      const x25 = xOf(st.q25);
      const x50 = xOf(st.median);
      const x75 = xOf(st.q75);
      const x100 = xOf(st.max);
      const xMean = xOf(st.mean);

      svg.appendChild(svgEl("line", { x1: x0, y1: cy, x2: x100, y2: cy, stroke: st.color, "stroke-width": 1.6, opacity: 0.75 }));
      svg.appendChild(svgEl("line", { x1: x0, y1: cy - 5, x2: x0, y2: cy + 5, stroke: st.color, "stroke-width": 1.6 }));
      svg.appendChild(svgEl("line", { x1: x100, y1: cy - 5, x2: x100, y2: cy + 5, stroke: st.color, "stroke-width": 1.6 }));

      const rect = svgEl("rect", {
        x: x25,
        y: cy - 8,
        width: Math.max(2, x75 - x25),
        height: 16,
        rx: 2,
        fill: st.color,
        "fill-opacity": 0.28,
        stroke: st.color,
        "stroke-width": 1.5,
      });
      rect.addEventListener("mousemove", (ev) =>
        showTooltip(`${st.name}: min ${fmtNum(st.min)} · Q25 ${fmtNum(st.q25)} · med ${fmtNum(st.median)} · Q75 ${fmtNum(st.q75)} · max ${fmtNum(st.max)} · mean ${fmtNum(st.mean)}`, ev)
      );
      rect.addEventListener("mouseleave", hideTooltip);
      svg.appendChild(rect);

      svg.appendChild(svgEl("line", { x1: x50, y1: cy - 8, x2: x50, y2: cy + 8, stroke: st.color, "stroke-width": 2.4 }));
      svg.appendChild(svgEl("circle", { cx: xMean, cy: cy, r: 3.3, fill: "var(--bg-surface)", stroke: st.color, "stroke-width": 1.8 }));
    });

    svg.appendChild(svgEl("line", { x1: padL, y1: histTop + histH, x2: W - padR, y2: histTop + histH, stroke: "var(--border-strong)", "stroke-width": 1 }));
    svg.appendChild(svgEl("text", { x: padL - 10, y: histTop + histH / 2 + 4, fill: "var(--text-muted)", "font-size": 10.5, "text-anchor": "end" }, "share"));
    if (maxShare > 0) {
      svg.appendChild(svgEl("text", { x: padL - 10, y: histTop + 8, fill: "var(--text-muted)", "font-size": 10, "text-anchor": "end", "font-family": "var(--font-mono)" }, (maxShare * 100).toFixed(0) + "%"));
    }

    const aligned = withHist.length <= 1 || withHist.every((item) => edgesEqual(item.binEdges, withHist[0].binEdges));
    const groupCount = aligned ? withHist.length : 1;

    withHist.forEach((item, sIdx) => {
      const den = item.denominator || 1;
      for (let i = 0; i < item.hist.length; i++) {
        const count = item.hist[i];
        if (count <= 0) continue;
        const lo = item.binEdges[i];
        const hi = item.binEdges[i + 1];
        const bh = maxShare > 0 ? Math.max(2, (count / den / maxShare) * (histH - 4)) : 0;
        let bx;
        let bw;
        if (lo === hi) {
          bw = Math.min(28, plotW / (groupCount * 2));
          bx = xOf(lo) - (groupCount * bw) / 2 + (aligned ? sIdx * bw : 0);
        } else {
          const fullW = Math.max(2, xOf(hi) - xOf(lo));
          bw = aligned ? Math.max(1.5, fullW / groupCount - 0.6) : fullW;
          bx = aligned ? xOf(lo) + (fullW / groupCount) * sIdx : xOf(lo);
        }
        const bar = svgEl("rect", {
          x: bx,
          y: histTop + histH - bh,
          width: bw,
          height: bh,
          rx: 1.5,
          fill: item.color,
          "fill-opacity": aligned ? 0.72 : 0.45,
        });
        const isLast = i === item.hist.length - 1;
        const rangeLabel = lo === hi ? fmtNum(lo) : `[${fmtNum(lo)}, ${fmtNum(hi)}${isLast ? "]" : ")"}`;
        bar.addEventListener("mousemove", (ev) =>
          showTooltip(opts.formatTooltip(item.name, rangeLabel, count, den), ev)
        );
        bar.addEventListener("mouseleave", hideTooltip);
        svg.appendChild(bar);
      }
    });

    return el("div", { class: "svg-wrap" }, [svg]);
  }

  function buildNumericTab(title, entries, slice, splits) {
    const blocks = entries.map((meta) => {
      const perSplit = ownGet(slice.tasks, meta.name) || {};
      const active = splits.filter((s) => ownGet(perSplit, s));
      const valid = active.filter((s) => ownGet(perSplit, s).count > 0 && ownGet(perSplit, s).min !== null);
      const showMissing = active.some((s) => (ownGet(perSplit, s).missing || 0) > 0);
      const headers = ["Split", "Count", ...(showMissing ? ["Missing"] : []), "Mean", "Std", "Min", "25%", "50%", "75%", "Max"];

      const tableRows = active.map((s) => {
        const st = ownGet(perSplit, s);
        return el("tr", null, [
          el("td", null, [
            el("span", { class: "entity-cell" }, [
              el("span", { class: "dot", style: { backgroundColor: DATA.split_colors[s] } }),
              s,
            ]),
          ]),
          el("td", { text: fmtInt(st.count) }),
          showMissing ? el("td", { class: st.missing > 0 ? "cell-warn" : "cell-muted", text: fmtInt(st.missing) }) : null,
          el("td", { text: fmtNum(st.mean) }),
          el("td", { text: fmtNum(st.std) }),
          el("td", { text: fmtNum(st.min) }),
          el("td", { text: fmtNum(st.q25) }),
          el("td", { text: fmtNum(st.median) }),
          el("td", { text: fmtNum(st.q75) }),
          el("td", { text: fmtNum(st.max) }),
        ]);
      });

      const subhead = entries.length > 1
        ? el("div", { class: "numeric-subhead" }, [el("h3", { class: "numeric-subhead-title", text: meta.short_label })])
        : null;

      const chart = buildHistogramSvg(
        valid.map((s) => {
          const st = ownGet(perSplit, s);
          return {
            name: s,
            color: DATA.split_colors[s],
            binEdges: st.bin_edges,
            hist: st.hist,
            denominator: st.count,
          };
        }),
        {
          boxStats: valid.map((s) => {
            const st = ownGet(perSplit, s);
            return { name: s, color: DATA.split_colors[s], min: st.min, q25: st.q25, median: st.median, q75: st.q75, max: st.max, mean: st.mean };
          }),
          ariaLabel: "Box plot and normalized histogram",
          formatTooltip: (name, rangeLabel, count, den) => `${name} ${rangeLabel}: ${fmtInt(count)} (${fmtPct(count, den)})`,
        }
      );

      return el("div", { class: "numeric-block" }, [
        subhead,
        chart,
        el("p", { class: "chart-caption", text: "Box: Q25–Q75 · bar: median · ring: mean · whiskers: min–max · histogram normalized by split share (%)" }),
        el("div", { class: "table-wrap" }, [
          el("table", { class: "data-table" }, [
            el("thead", null, [el("tr", null, headers.map((h) => el("th", { text: h })))]),
            el("tbody", null, tableRows),
          ]),
        ]),
      ]);
    });

    const totalMissing = entries.reduce((acc, meta) => {
      const perSplit = ownGet(slice.tasks, meta.name) || {};
      return acc + splits.reduce((sAcc, s) => {
        const entry = ownGet(perSplit, s);
        return sAcc + (entry ? entry.missing || 0 : 0);
      }, 0);
    }, 0);

    const chips = [el("span", { class: "chip", text: entries.length > 1 ? `${entries.length} outputs` : "numeric" })];
    if (totalMissing > 0) chips.push(el("span", { class: "chip chip-warn", text: `${fmtInt(totalMissing)} missing` }));

    return el("section", { class: "panel", "data-task": title }, [
      el("div", { class: "panel-header" }, [
        el("div", { class: "panel-title-row" }, [
          el("h2", { class: "panel-title", text: title }),
          ...chips,
        ]),
        splitLegend(splits),
      ]),
      ...blocks,
    ]);
  }

  function buildIdentityTab(meta, slice, splits) {
    const perSplit = ownGet(slice.tasks, meta.name) || {};
    const active = splits.filter((s) => ownGet(perSplit, s));
    const ov = ownGet(slice.overviews, meta.name);
    const alert = ov && ov.alerts && ov.alerts.length ? ov.alerts[0] : null;

    let banner = null;
    if (alert) {
      const isOk = alert.level === "ok";
      banner = el("div", {
        class: `status-banner ${isOk ? "status-banner-ok" : "status-banner-bad"}`,
        id: "leak-banner",
      }, [
        el("span", { class: "status-banner-inner" }, [alertIcon(isOk), alert.text]),
      ]);
    }

    const rows = active.map((s) => {
      const st = ownGet(perSplit, s);
      const overlap = st.overlap_with_train;
      return el("tr", null, [
        el("td", null, [
          el("span", { class: "entity-cell" }, [
            el("span", { class: "dot", style: { backgroundColor: DATA.split_colors[s] } }),
            s,
          ]),
        ]),
        el("td", { text: fmtInt(st.rows) }),
        el("td", { text: fmtInt(st.unique_ids) }),
        el("td", { class: overlap > 0 ? "cell-bad" : overlap === 0 ? "cell-ok" : "cell-muted", text: overlap === null ? "—" : fmtInt(overlap) }),
        el("td", { text: `${fmtInt(st.per_id_min)} / ${fmtNum(st.per_id_median)} / ${fmtInt(st.per_id_max)}` }),
      ]);
    });

    const valid = active.filter((s) => ownGet(perSplit, s).unique_ids > 0 && ownGet(perSplit, s).hist.length > 0);
    const chart = valid.length
      ? buildHistogramSvg(
        valid.map((s) => {
          const st = ownGet(perSplit, s);
          return {
            name: s,
            color: DATA.split_colors[s],
            binEdges: st.bin_edges,
            hist: st.hist,
            denominator: st.unique_ids,
          };
        }),
        {
          width: 720,
          padL: 56,
          padR: 16,
          histH: 110,
          ariaLabel: "Samples per identity histogram",
          formatTooltip: (name, rangeLabel, count, den) => `${name} · ${rangeLabel} samples/ID: ${fmtInt(count)} IDs (${fmtPct(count, den)})`,
        }
      )
      : null;

    return el("section", { class: "panel", "data-task": meta.name }, [
      el("div", { class: "panel-header" }, [
        el("div", { class: "panel-title-row" }, [
          el("h2", { class: "panel-title", text: meta.name }),
          el("span", { class: "chip chip-accent", text: "open-set" }),
        ]),
        splitLegend(active),
      ]),
      banner,
      el("div", { class: "table-wrap" }, [
        el("table", { class: "data-table" }, [
          el("thead", null, [
            el("tr", null, ["Split", "Rows", "Unique IDs", "Train overlap", "Samples / ID (min / med / max)"].map((h) => el("th", { text: h }))),
          ]),
          el("tbody", null, rows),
        ]),
      ]),
      chart,
      el("p", { class: "chart-caption", text: "Histogram: samples per identity, normalized by unique IDs per split (%)" }),
    ]);
  }

  function render() {
    hideTooltip();
    const root = document.getElementById("mlviz-summary-root");
    while (root.firstChild) root.removeChild(root.firstChild);

    const slice = activeSlice();
    const splits = activeSplits(slice);
    root.appendChild(buildChrome(slice, splits));

    const content = el("main", { class: "content", role: "tabpanel" });
    if (state.tab === "overview") {
      for (const sec of buildOverviewTab(slice, splits)) content.appendChild(sec);
    } else {
      const tab = TASK_TABS.find((t) => t.id === state.tab);
      if (!tab) {
        state.tab = "overview";
        for (const sec of buildOverviewTab(slice, splits)) content.appendChild(sec);
      } else if (tab.kind === "category") {
        content.appendChild(buildCategoryTab(tab.metas[0], slice, splits));
      } else if (tab.kind === "numeric") {
        content.appendChild(buildNumericTab(tab.label, tab.metas, slice, splits));
      } else if (tab.kind === "identity") {
        content.appendChild(buildIdentityTab(tab.metas[0], slice, splits));
      }
    }

    root.appendChild(content);
  }

  render();
})();
