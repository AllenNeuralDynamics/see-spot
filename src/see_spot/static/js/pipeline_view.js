/*
 * "Pipeline result" mode of the bleed-through page.
 *
 * Shows a spim-blind-unmixing output folder: the alpha matrix with its
 * tile-bootstrap CIs and flags, and the harness dye-line plots of the
 * voxels the alphas were estimated from, made interactive.
 *
 * Layout and rules follow the package's QC figure (qc/dyelines.py
 * alpha_lines) so the page and the PNGs agree:
 *   - panel (i, j), j < i: x = channel j, y = channel i, values are raw
 *     intensity minus the block median (signed, never clipped);
 *   - a panel shows the voxels above p95 of channel i OR channel j in
 *     their block (the `bright` bitmask written by the package);
 *   - the x dye's ray is y = alpha[j->i] x, the y dye's ray is
 *     x = alpha[i->j] y, both from the origin;
 *   - colour = the nearer of the two rays, each axis in units of the
 *     block's std (pair_line_owner);
 *   - "after" = the exact linear inverse of the unit-diagonal mixing
 *     matrix built from alpha (no clamp), as linear_unmix.
 *
 * Two point sources share every control: the evidence blocks exported
 * by the package, and regions picked on the fused volume with the
 * existing picker, sampled server-side with the same rule.
 *
 * Self-contained closure. Reads the Diagnostics state through the
 * read-only hooks bleedthrough.js exposes on window.
 */
(function () {
    'use strict';

    /* ---------------- pure maths (exposed for tests) ---------------- */

    /**
     * Unit-diagonal mixing matrix from alphas: M[d][s] = alpha[s->d].
     * @param {object} alpha {"s->d": number|null}; null counts as 0.
     * @param {string[]} names Channel order.
     * @returns {number[][]} C x C matrix.
     */
    function mixing(alpha, names) {
        return names.map((d, r) => names.map((s, c) => {
            if (r === c) { return 1; }
            const a = alpha[s + '->' + d];
            return (a === null || a === undefined || !isFinite(a)) ? 0 : a;
        }));
    }

    /**
     * Inverse by Gauss-Jordan elimination with partial pivoting.
     * @param {number[][]} m Square matrix.
     * @returns {number[][]} Its inverse.
     * @throws {Error} When the matrix is singular.
     */
    function invert(m) {
        const n = m.length;
        const a = m.map((row, i) => row.concat(
            Array.from({ length: n }, (_, j) => (i === j ? 1 : 0))));
        for (let c = 0; c < n; c++) {
            let p = c;
            for (let r = c + 1; r < n; r++) {
                if (Math.abs(a[r][c]) > Math.abs(a[p][c])) { p = r; }
            }
            if (Math.abs(a[p][c]) < 1e-12) {
                throw new Error('mixing matrix is singular');
            }
            [a[c], a[p]] = [a[p], a[c]];
            const piv = a[c][c];
            for (let k = 0; k < 2 * n; k++) { a[c][k] /= piv; }
            for (let r = 0; r < n; r++) {
                if (r === c) { continue; }
                const f = a[r][c];
                if (f === 0) { continue; }
                for (let k = 0; k < 2 * n; k++) { a[r][k] -= f * a[c][k]; }
            }
        }
        return a.map((row) => row.slice(n));
    }

    /**
     * Apply a C x C matrix to every point.
     * @param {number[][]} m Matrix.
     * @param {Float32Array[]} v One array per channel.
     * @returns {Float32Array[]} m v, per channel.
     */
    function applyMatrix(m, v) {
        const n = v.length;
        const len = v[0].length;
        const out = v.map(() => new Float32Array(len));
        for (let r = 0; r < len; r++) {
            for (let d = 0; d < n; d++) {
                let s = 0;
                for (let c = 0; c < n; c++) { s += m[d][c] * v[c][r]; }
                out[d][r] = s;
            }
        }
        return out;
    }

    /**
     * Port of pair_line_owner (origin 0): is the y dye's ray nearer?
     * @param {number} xv x value.
     * @param {number} yv y value.
     * @param {number} sx x channel std (block).
     * @param {number} sy y channel std (block).
     * @param {number} axy x dye leaking into y.
     * @param {number} ayx y dye leaking into x.
     * @returns {boolean} True where the y dye owns the point.
     */
    function yOwns(xv, yv, sx, sy, axy, ayx) {
        const u0 = xv / sx;
        const u1 = yv / sy;
        const dist = (d0, d1) => {
            const n = Math.hypot(d0, d1);
            const e0 = d0 / n;
            const e1 = d1 / n;
            const along = u0 * e0 + u1 * e1;
            return along > 0 ? Math.abs(u0 * e1 - u1 * e0)
                : Math.hypot(u0, u1);
        };
        const fx = (a) => (isFinite(a) && a !== null ? a : 0);
        return dist(fx(ayx) / sx, 1 / sy) < dist(1 / sx, fx(axy) / sy);
    }

    /**
     * Pairs set to 0 by the "flagged = 0" view: the QC flag0 rule
     * (known co-location + colocalization flags, both directions,
     * minus any pair with a known leak).
     * @param {object} rec unmixing.json.
     * @returns {Set<string>} "s->d" pairs.
     */
    function flaggedPairs(rec) {
        const leaks = new Set(rec.known_leaks || []);
        const out = new Set();
        const flags = rec.flags || {};
        (flags.coloc_known || []).concat(flags.colocalization || [])
            .forEach((p) => {
                const [s, d] = p.replace('->', '-').split('-');
                if (leaks.has(s + '->' + d) || leaks.has(d + '->' + s)) {
                    return;
                }
                out.add(s + '->' + d);
                out.add(d + '->' + s);
            });
        return out;
    }

    /**
     * Alphas of a result as drawn: flagged pairs optionally at 0.
     * @param {object} rec unmixing.json.
     * @param {boolean} zeroFlagged Apply the flag0 rule.
     * @returns {object} {"s->d": number|null}.
     */
    function viewAlpha(rec, zeroFlagged) {
        const a = Object.assign({}, rec.alpha);
        if (zeroFlagged) {
            flaggedPairs(rec).forEach((p) => {
                if (p in a) { a[p] = 0; }
            });
        }
        return a;
    }

    /**
     * Rows a panel shows: bright in channel i or j, visible, strided.
     * @param {Uint8Array} bright Bitmask per row.
     * @param {Uint8Array} visible 1 where the row's block is shown.
     * @param {number} i Channel index.
     * @param {number} j Channel index.
     * @param {number} cap Most rows.
     * @returns {Int32Array} Row indices.
     */
    function panelRows(bright, visible, i, j, cap) {
        const mask = (1 << i) | (1 << j);
        let count = 0;
        for (let r = 0; r < bright.length; r++) {
            if (visible[r] && (bright[r] & mask)) { count += 1; }
        }
        // Even stride, not a random draw: toggling a filter does not
        // reshuffle the points that stay.
        const stride = Math.max(1, Math.ceil(count / cap));
        const out = new Int32Array(Math.ceil(count / stride));
        let seen = 0;
        let k = 0;
        for (let r = 0; r < bright.length; r++) {
            if (visible[r] && (bright[r] & mask)) {
                if (seen % stride === 0) { out[k++] = r; }
                seen += 1;
            }
        }
        return out.subarray(0, k);
    }

    window.seeSpotPipelineMath = {
        mixing, invert, applyMatrix, yOwns, flaggedPairs, viewAlpha,
        panelRows
    };

    /* ---------------- page ---------------- */

    document.addEventListener('DOMContentLoaded', function () {
        const el = (id) => document.getElementById(id);
        const panel = el('bt-pipe-panel');
        if (!panel) { return; }
        const API = '/api/bleedthrough/pipeline';
        const PALETTE = ['#1976D2', '#E64A19', '#388E3C', '#7B1FA2',
            '#00838F', '#C2185B', '#F9A825', '#455A64', '#6D4C41',
            '#5E35B1'];

        const P = {
            path: '',
            result: null,      // GET /pipeline payload
            method: '',
            source: 'evidence',
            data: { evidence: null, regions: null },
            after: false,
            zeroFlagged: false,
            colour: 'owner',
            spot: true,
            cap: 3000,
            hiddenBands: new Set(),
            tile: '',
            seriesRows: [],    // series index -> Int32Array of rows
            afterCache: null   // {key, v}
        };
        window.seeSpotPipelineState = P;

        let grid = null;
        let matrix = null;

        const toast = (msg, type) => {
            const node = document.createElement('div');
            node.textContent = msg;
            node.style.cssText = 'position:fixed;right:16px;bottom:16px;' +
                'z-index:9999;padding:9px 14px;border-radius:4px;' +
                'font-size:13px;color:#fff;background:' +
                (type === 'error' ? '#c62828' : '#2e7d32');
            document.body.appendChild(node);
            setTimeout(() => node.remove(), 4200);
        };
        const fmt = (a, d) => ((a === null || a === undefined || !isFinite(a))
            ? 'n/a' : (a >= 0 ? '+' : '') + a.toFixed(d === undefined ? 3 : d));
        const getJSON = (url, opts) => fetch(url, opts).then((r) =>
            r.json().then((d) => {
                if (!r.ok) { throw new Error(d.error || r.statusText); }
                return d;
            }));
        const q = (s) => encodeURIComponent(s);

        /* ---------- data ---------- */

        /**
         * Typed columns from a points payload.
         * @param {object} pts {channels, n, columns}.
         * @param {object[]} blocks Per-block records.
         * @param {string} source 'evidence' or 'regions'.
         * @returns {object} Columnar data set.
         */
        function toData(pts, blocks, source) {
            const c = pts.columns;
            const byId = new Map();
            blocks.forEach((b) => byId.set(b.block_id, b));
            return {
                source: source,
                names: pts.channels,
                n: pts.n,
                v: pts.channels.map((ch) => Float32Array.from(c['v_' + ch])),
                bright: Uint8Array.from(c.bright),
                block: Int32Array.from(c.block),
                z: Int32Array.from(c.z),
                y: Int32Array.from(c.y),
                x: Int32Array.from(c.x),
                blocks: byId
            };
        }

        function current() { return P.data[P.source]; }
        function rec() { return P.result.methods[P.method]; }

        function visibleMask(D) {
            const vis = new Uint8Array(D.n);
            for (let r = 0; r < D.n; r++) {
                const b = D.blocks.get(D.block[r]) || {};
                const bandOk = b.band === undefined ||
                    !P.hiddenBands.has(b.band);
                const tileOk = !P.tile || b.tile === P.tile;
                vis[r] = bandOk && tileOk ? 1 : 0;
            }
            return vis;
        }

        function shownValues(D) {
            if (!P.after) { return D.v; }
            const key = D.source + '|' + P.method + '|' + P.zeroFlagged;
            if (P.afterCache && P.afterCache.key === key) {
                return P.afterCache.v;
            }
            const M = mixing(viewAlpha(rec(), P.zeroFlagged), D.names);
            const v = applyMatrix(invert(M), D.v);
            P.afterCache = { key: key, v: v };
            return v;
        }

        /* ---------- load ---------- */

        function load() {
            // A path may hold several datasets (<root>/<dataset>/...):
            // list them, fill the dropdown, open the first.
            const path = el('bt-pipe-path').value.trim();
            if (!path) { toast('Type an output folder', 'error'); return; }
            const btn = el('bt-pipe-load');
            btn.disabled = true;
            el('bt-pipe-status').textContent = 'looking for results…';
            getJSON(API + '/datasets?path=' + q(path))
                .then((d) => {
                    const sel = el('bt-pipe-dataset');
                    sel.innerHTML = d.outputs.map((o) => '<option value="' +
                        o.root + '">' + o.dataset + '</option>').join('');
                    el('bt-pipe-dataset-wrap').style.display =
                        d.outputs.length > 1 ? 'block' : 'none';
                    return loadRoot(d.outputs[0].root);
                })
                .catch((e) => {
                    el('bt-pipe-status').textContent = '';
                    toast('Load failed: ' + e.message, 'error');
                })
                .finally(() => { btn.disabled = false; });
        }

        function loadRoot(root) {
            const btn = el('bt-pipe-load');
            btn.disabled = true;
            el('bt-pipe-status').textContent = 'loading result…';
            if (grid) { grid.clear(); }
            el('bt-pipe-voxel').style.display = 'none';
            return getJSON(API + '?path=' + q(root))
                .then((res) => {
                    P.path = res.root;
                    P.result = res;
                    el('bt-pipe-status').textContent = 'loading points…';
                    return getJSON(API + '/points?path=' + q(res.root));
                })
                .then((pts) => {
                    P.data.evidence = toData(
                        pts, P.result.manifest.blocks, 'evidence');
                    P.data.regions = null;
                    P.afterCache = null;
                    P.source = 'evidence';
                    const methods = Object.keys(P.result.methods);
                    P.method = methods.includes('lean') ? 'lean' : methods[0];
                    el('bt-pipe-method').innerHTML = methods.map((m) =>
                        '<option value="' + m + '"' +
                        (m === P.method ? ' selected' : '') + '>' + m +
                        '</option>').join('');
                    el('bt-pipe-status').textContent = P.result.root + ' · ' +
                        pts.n.toLocaleString() + ' points in ' +
                        P.result.manifest.blocks.length + ' blocks';
                    el('bt-pipe-controls').style.display = 'block';
                    fillFilters();
                    setSource('evidence');
                    renderAll();
                })
                .catch((e) => {
                    el('bt-pipe-status').textContent = '';
                    toast('Load failed: ' + e.message, 'error');
                })
                .finally(() => { btn.disabled = false; });
        }

        function fillFilters() {
            const D = current();
            const tiles = new Set();
            const bands = new Set();
            D.blocks.forEach((b) => {
                if (b.tile) { tiles.add(b.tile); }
                if (b.band !== undefined) { bands.add(b.band); }
            });
            el('bt-pipe-tile').innerHTML = '<option value="">all tiles (' +
                tiles.size + ')</option>' + Array.from(tiles).sort()
                .map((t) => '<option value="' + t + '">' + t + '</option>')
                .join('');
            el('bt-pipe-tile').style.display = tiles.size ? '' : 'none';
            P.tile = '';
            P.hiddenBands = new Set();
            el('bt-pipe-bands').innerHTML = Array.from(bands).sort()
                .map((b) => '<label style="margin-right:6px;">' +
                    '<input type="checkbox" data-band="' + b + '" checked> ' +
                    'band ' + b + '</label>').join('');
        }

        /* ---------- header, matrix, figures ---------- */

        function renderHeader() {
            const r = rec();
            const sel = r.selection || {};
            const f = r.flags || {};
            const pill = (t, cls) => '<span class="bt-pill' +
                (cls ? ' ' + cls : '') + '">' + t + '</span>';
            const parts = [
                '<b>' + r.dataset + '</b>',
                pill(r.method.name + ' ' + r.method.version),
                pill((sel.n_tiles || '?') + ' tiles · ' +
                    (sel.n_blocks || '?') + ' blocks · ' +
                    (sel.strata || '') + ' arm ' + (sel.arm || '')),
                pill('B ' + ((r.bootstrap || {}).B || '?') +
                    ' (unit tile)'),
                pill(r.created || '')
            ];
            if ((r.abstained || []).length) {
                parts.push(pill('abstained: ' + r.abstained.join(', '),
                    'warn'));
            }
            if ((f.insufficient || []).length) {
                parts.push(pill('insufficient: ' + f.insufficient.join(', '),
                    'warn'));
            }
            if ((f.colocalization || []).length) {
                parts.push(pill('colocalization flag: ' +
                    f.colocalization.join(', '), 'warn'));
            }
            el('bt-pipe-header').innerHTML = parts.join(' ') +
                '<div class="bt-note" style="width:100%;">' +
                (r.notes || '') + '</div>';
        }

        function renderMatrix() {
            const r = rec();
            const names = r.channels;
            const flagged = flaggedPairs(r);
            const known = new Set(r.known_leaks || []);
            const data = [];
            names.forEach((s, i) => names.forEach((d, j) => {
                if (i === j) { data.push([j, i, null, '—']); return; }
                const p = s + '->' + d;
                const a = r.alpha[p];
                const ci = (r.ci || {})[p];
                let label = fmt(a);
                if (ci && isFinite(ci.lo) && isFinite(ci.hi)) {
                    label += '\n[' + ci.lo.toFixed(3) + ', ' +
                        ci.hi.toFixed(3) + ']';
                }
                if (flagged.has(p)) { label += '\ncoloc'; }
                if (known.has(p)) { label += '\nknown leak'; }
                data.push([j, i, (a === null || a === undefined) ? null : a,
                    label]);
            }));
            if (!matrix) { matrix = echarts.init(el('bt-pipe-matrix')); }
            matrix.setOption({
                animation: false,
                tooltip: { formatter: (p) => names[p.value[1]] + ' → ' +
                    names[p.value[0]] + '<br>' +
                    String(p.value[3]).replace(/\n/g, '<br>') },
                grid: { left: 70, right: 90, top: 30, bottom: 50 },
                xAxis: { type: 'category', data: names, name: 'destination',
                    nameLocation: 'middle', nameGap: 28, position: 'bottom' },
                yAxis: { type: 'category', data: names, name: 'source',
                    nameLocation: 'middle', nameGap: 45, inverse: true },
                visualMap: { min: 0, max: 0.7, calculable: true, right: 0,
                    dimension: 2, precision: 2,
                    top: 'middle', itemHeight: 140,
                    inRange: { color: ['#ffffff', '#ffcc80', '#e65100'] } },
                series: [{
                    type: 'heatmap', data: data,
                    label: { show: true, fontSize: 10,
                        formatter: (p) => p.value[3] },
                    itemStyle: { borderColor: '#ddd', borderWidth: 1 }
                }]
            }, true);
        }

        function renderFigures() {
            const files = P.result.files || {};
            [['coverage', 'bt-pipe-cov'], ['alpha_summary', 'bt-pipe-sum']]
                .forEach(([key, id]) => {
                    const img = el(id);
                    if (files[key]) {
                        img.src = API + '/file?path=' + q(P.path) + '&rel=' +
                            q(files[key]);
                        img.parentNode.style.display = '';
                    } else {
                        img.parentNode.style.display = 'none';
                    }
                });
        }

        /* ---------- dye-line grid ---------- */

        function axisRanges(D, vals, vis) {
            return D.names.map((_, c) => {
                const xs = [];
                const bit = 1 << c;
                for (let r = 0; r < D.n; r++) {
                    if (vis[r] && (D.bright[r] & bit)) { xs.push(vals[c][r]); }
                }
                if (!xs.length) { return { low: -1, high: 1 }; }
                xs.sort((a, b) => a - b);
                const at = (f) => xs[Math.min(xs.length - 1,
                    Math.floor(f * xs.length))];
                return { low: Math.min(0, at(0.001)),
                    high: Math.max(at(0.999), 1) };
            });
        }

        function rayLines(k, a, end, horizontal, colour) {
            // Dark underlay + dye colour, as the QC figure strokes them.
            const pts = horizontal ? [[0, 0], [end, a * end]]
                : [[0, 0], [a * end, end]];
            return [
                { type: 'line', xAxisIndex: k, yAxisIndex: k, silent: true,
                    symbol: 'none', data: pts, z: 5,
                    lineStyle: { color: '#000', width: 3.6 } },
                { type: 'line', xAxisIndex: k, yAxisIndex: k, silent: true,
                    symbol: 'none', data: pts, z: 6,
                    lineStyle: { color: colour, width: 2.2 } }
            ];
        }

        function wedge(k, lo, hi, end, horizontal) {
            const p = horizontal
                ? [[0, 0], [end, lo * end], [end, hi * end]]
                : [[0, 0], [lo * end, end], [hi * end, end]];
            return {
                type: 'custom', xAxisIndex: k, yAxisIndex: k, silent: true,
                clip: true, data: [[0, 0]], z: 4,
                renderItem: (params, api) => ({
                    type: 'polygon',
                    shape: { points: p.map((xy) => api.coord(xy)) },
                    style: { fill: 'rgba(0, 0, 0, 0.12)' }
                })
            };
        }

        function colourGroups(D, rows, i, j, vals, a) {
            // -> [{name, colour, rows}] for one panel.
            const groups = new Map();
            const add = (key, colour, r) => {
                if (!groups.has(key)) {
                    groups.set(key, { name: key, colour: colour, rows: [] });
                }
                groups.get(key).rows.push(r);
            };
            const xs = D.names[j];
            const ys = D.names[i];
            rows.forEach((r) => {
                const b = D.blocks.get(D.block[r]) || {};
                if (P.colour === 'block') {
                    add('block ' + D.block[r],
                        PALETTE[D.block[r] % PALETTE.length], r);
                } else if (P.colour === 'band') {
                    const band = b.band === undefined ? 0 : b.band;
                    add('band ' + band, PALETTE[band % PALETTE.length], r);
                } else {
                    const sx = (b.std || {})[xs] || 1;
                    const sy = (b.std || {})[ys] || 1;
                    const own = yOwns(vals[j][r], vals[i][r], sx, sy,
                        a.xy, a.yx);
                    add(own ? ys : xs, window.seeSpotColor(own ? ys : xs), r);
                }
            });
            return Array.from(groups.values());
        }

        function buildGrid() {
            const D = current();
            const r = rec();
            const names = D.names;
            const n = names.length;
            const vals = shownValues(D);
            const vis = visibleMask(D);
            const ranges = axisRanges(D, vals, vis);
            const alpha = viewAlpha(r, P.zeroFlagged);
            const flagged = flaggedPairs(r);
            const ref = ((P.result.comparison || {}).reference || {}).alpha;
            const grids = [];
            const xAxes = [];
            const yAxes = [];
            const series = [];
            const texts = [];
            P.seriesRows = [];
            const cells = n - 1;
            const padX = 5;
            const padY = 4;
            const cw = (95 - padX) / cells;
            const ch = (92 - padY) / cells;
            let shown = 0;
            for (let i = 1; i < n; i++) {
                for (let j = 0; j < i; j++) {
                    const k = grids.length;
                    const left = padX + j * cw;
                    const top = padY + (i - 1) * ch;
                    // Title strip above each panel, then the plot.
                    grids.push({ left: left + '%', top: (top + 2.4) + '%',
                        width: (cw - 2.2) + '%', height: (ch - 6.2) + '%' });
                    const common = { gridIndex: k, splitLine: { show: false },
                        axisLabel: { fontSize: 9, color: '#888' } };
                    xAxes.push(Object.assign({ type: 'value',
                        min: Math.floor(ranges[j].low),
                        max: Math.ceil(ranges[j].high) }, common,
                        i === n - 1 ? { name: names[j], nameLocation: 'middle',
                            nameGap: 20, nameTextStyle: { fontWeight: 'bold',
                                color: window.seeSpotColor(names[j]) } } : {}));
                    yAxes.push(Object.assign({ type: 'value',
                        min: Math.floor(ranges[i].low),
                        max: Math.ceil(ranges[i].high) }, common,
                        j === 0 ? { name: names[i], nameLocation: 'middle',
                            nameGap: 34, nameTextStyle: { fontWeight: 'bold',
                                color: window.seeSpotColor(names[i]) } } : {}));
                    const pxy = names[j] + '->' + names[i];
                    const pyx = names[i] + '->' + names[j];
                    const a = { xy: P.after ? 0 : alpha[pxy],
                        yx: P.after ? 0 : alpha[pyx] };
                    const rows = panelRows(D.bright, vis, i, j, P.cap);
                    shown += rows.length;
                    colourGroups(D, rows, i, j, vals, a).forEach((g) => {
                        const flat = new Float32Array(g.rows.length * 2);
                        g.rows.forEach((row, m) => {
                            flat[2 * m] = vals[j][row];
                            flat[2 * m + 1] = vals[i][row];
                        });
                        P.seriesRows[series.length] = {
                            rows: g.rows, pair: [names[j], names[i]] };
                        series.push({ type: 'scatter', name: g.name,
                            xAxisIndex: k, yAxisIndex: k, symbolSize: 2.5,
                            large: true, largeThreshold: 1500,
                            dimensions: ['x', 'y'], data: flat,
                            itemStyle: { color: g.colour, opacity: 0.5 } });
                    });
                    const ci = r.ci || {};
                    if (!P.after) {
                        [[pxy, a.xy, ranges[j].high, true, names[j]],
                            [pyx, a.yx, ranges[i].high, false, names[i]]]
                            .forEach(([p, av, end, hor, dye]) => {
                                const c = ci[p];
                                if (c && isFinite(c.lo) && isFinite(c.hi) &&
                                        !(P.zeroFlagged && flagged.has(p))) {
                                    series.push(wedge(k, c.lo, c.hi, end, hor));
                                }
                                if (av !== null && av !== undefined &&
                                        isFinite(av)) {
                                    rayLines(k, av, end, hor,
                                        window.seeSpotColor(dye))
                                        .forEach((s) => series.push(s));
                                }
                                if (P.spot && ref && isFinite(ref[p])) {
                                    const e = end;
                                    series.push({ type: 'line', xAxisIndex: k,
                                        yAxisIndex: k, silent: true,
                                        symbol: 'none', z: 7,
                                        data: hor ? [[0, 0], [e, ref[p] * e]]
                                            : [[0, 0], [ref[p] * e, e]],
                                        lineStyle: { color: '#555',
                                            width: 1.3, type: 'dashed' } });
                                }
                            });
                    }
                    const mark = (p) => (flagged.has(p) ? ' coloc' : '');
                    texts.push({ left: (left + 0.5) + '%',
                        top: (top + 0.2) + '%',
                        text: names[j] + '→' + names[i] + ' ' +
                            fmt(alpha[pxy]) + mark(pxy) + '   ' + names[i] +
                            '→' + names[j] + ' ' + fmt(alpha[pyx]) + mark(pyx),
                        size: 10 });
                }
            }
            texts.push({ left: '0.5%', top: '97.5%', size: 10,
                text: (P.after ? 'after exact linear inverse (rays at 0)'
                    : 'before; rays = alpha from the origin, grey wedge = ' +
                      '95 % CI, dashed = spot matrix') +
                    ' · axes = raw − block median · voxels > p95 of either ' +
                    'channel · ' + shown.toLocaleString() + ' points shown' +
                    (D.source === 'regions' ? ' · INSPECT REGIONS (fused)' :
                        ' · evidence blocks') });
            const axisIdx = xAxes.map((_, idx) => idx);
            return {
                animation: false,
                grid: grids, xAxis: xAxes, yAxis: yAxes, series: series,
                dataZoom: [
                    { type: 'inside', xAxisIndex: axisIdx, filterMode: 'none' },
                    { type: 'inside', yAxisIndex: axisIdx, filterMode: 'none' }
                ],
                graphic: texts.map((t) => ({ type: 'text', left: t.left,
                    top: t.top, silent: true,
                    style: { text: t.text, fontSize: t.size, fill: '#333' } }))
            };
        }

        function renderGrid() {
            const D = current();
            const dom = el('bt-pipe-grid');
            if (!D) {
                if (grid) { grid.clear(); }
                el('bt-pipe-key').textContent = P.source === 'regions'
                    ? 'Place regions on the viewer, then "Sample picked ' +
                      'regions".' : '';
                return;
            }
            const n = D.names.length;
            dom.style.height = Math.max(420, 250 * (n - 1)) + 'px';
            if (!grid) {
                grid = echarts.init(dom);
                grid.on('click', (p) => {
                    const s = P.seriesRows[p.seriesIndex];
                    if (s && p.dataIndex !== undefined) {
                        showVoxel(s.rows[p.dataIndex], s.pair);
                    }
                });
            } else {
                grid.resize();
            }
            try {
                grid.setOption(buildGrid(), true);
            } catch (e) {
                toast(e.message, 'error');
            }
            el('bt-pipe-key').textContent = P.colour === 'owner'
                ? 'colour = nearer dye ray (std units of the block), as the ' +
                  'QC figures' : 'colour = ' + P.colour;
        }

        function showVoxel(row, pair) {
            const D = current();
            const b = D.blocks.get(D.block[row]) || {};
            const names = D.names;
            const vals = shownValues(D);
            const med = b.median || {};
            const line = names.map((c, k) => c + ' ' +
                D.v[k][row].toFixed(1) + (med[c] !== undefined
                    ? ' (raw ' + (D.v[k][row] + med[c]).toFixed(0) + ')' : '') +
                (P.after ? ' → ' + vals[k][row].toFixed(1) : '')).join('   ');
            const card = el('bt-pipe-voxel');
            card.style.display = 'block';
            card.innerHTML = '<b>Voxel</b> — ' + (b.name || 'block ' +
                D.block[row]) + (b.tile ? ' · tile ' + b.tile : '') +
                (b.band !== undefined ? ' · band ' + b.band : '') +
                ' · level-0 z=' + D.z[row] + ' y=' + D.y[row] + ' x=' +
                D.x[row] + '<div class="vals" style="font-family:monospace;' +
                'margin:6px 0;">' + line + '</div>' +
                '<button class="bt-btn" id="bt-pipe-ng" style="width:auto;' +
                'padding:6px 12px;">Open ' + (D.source === 'regions'
                    ? 'fused volume' : 'raw tile') +
                ' in Neuroglancer &#8599;</button>';
            el('bt-pipe-ng').addEventListener('click', function () {
                this.disabled = true;
                getJSON('/api/bleedthrough/ng-link', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({
                        zarr_paths: names.map((c) => (b.zarr || {})[c])
                            .filter(Boolean),
                        position: [D.z[row], D.y[row], D.x[row]],
                        channels: pair
                    })
                })
                    .then((d) => window.open(d.url, '_blank'))
                    .catch((e) => toast('Link failed: ' + e.message, 'error'))
                    .finally(() => { this.disabled = false; });
            });
        }

        function renderAll() {
            if (!P.result) { return; }
            el('bt-pipe').style.display = 'block';
            const ph = el('bt-placeholder');
            if (ph) { ph.style.display = 'none'; }
            renderHeader();
            renderMatrix();
            renderFigures();
            renderGrid();
        }

        /* ---------- inspect regions ---------- */

        function diagState() {
            return window.seeSpotBleedthroughState || { regions: [] };
        }

        function updateSampleButton() {
            const n = (diagState().regions || []).length;
            el('bt-pipe-sample').textContent =
                'Sample picked regions (' + n + ')';
            el('bt-pipe-sample').disabled = !n || !diagState().basePath;
        }

        function setSource(src) {
            P.source = src;
            panel.querySelectorAll('[data-src]').forEach((b) =>
                b.classList.toggle('active', b.dataset.src === src));
            const regions = src === 'regions';
            el('bt-pipe-sample').style.display = regions ? 'block' : 'none';
            el('bt-pipe-src-note').textContent = regions
                ? 'Regions placed with steps 1–3 on the fused volume, ' +
                  'sampled with the same rule. The fused volume is ' +
                  'stitched and blended, so a small mismatch with the ' +
                  'rays is a reason to check, not proof of a wrong alpha.'
                : 'The voxels the alphas were estimated from (selected ' +
                  'tiles x depth bands); Neuroglancer opens the raw tile.';
            updateSampleButton();
            if (current()) { fillFilters(); }
            P.afterCache = null;
            renderAll();
        }

        function pollJob(id) {
            return new Promise((resolve, reject) => {
                const tick = () => {
                    fetch('/api/bleedthrough/run-status?job_id=' + id)
                        .then((r) => r.json().then((d) => ({ ok: r.ok, d })))
                        .then(({ ok, d }) => {
                            if (!ok) { throw new Error(d.error || 'failed'); }
                            if (d.state === 'done') { resolve(d.result); return; }
                            el('bt-pipe-status').textContent =
                                (d.stage || '') + ' ' + (d.done || 0) + '/' +
                                (d.total || 0);
                            setTimeout(tick, 600);
                        })
                        .catch(reject);
                };
                tick();
            });
        }

        function sampleRegions() {
            const st = diagState();
            const size = window.seeSpotBleedthroughBlockSize
                ? window.seeSpotBleedthroughBlockSize() : [128, 128, 128];
            const btn = el('bt-pipe-sample');
            btn.disabled = true;
            getJSON(API + '/sample', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    base_path: st.basePath,
                    channels: rec().channels,
                    regions: st.regions,
                    block_size: size,
                    level: st.level || 0,
                    cap: 4000
                })
            })
                .then((d) => pollJob(d.job_id))
                .then((res) => {
                    P.data.regions = toData(res, res.blocks, 'regions');
                    el('bt-pipe-status').textContent = res.n.toLocaleString() +
                        ' points in ' + res.blocks.length + ' region(s)';
                    setSource('regions');
                })
                .catch((e) => toast('Sampling failed: ' + e.message, 'error'))
                .finally(updateSampleButton);
        }

        /* ---------- wiring ---------- */

        el('bt-pipe-load').addEventListener('click', load);
        el('bt-pipe-dataset').addEventListener('change', function () {
            loadRoot(this.value);
        });
        el('bt-pipe-path').addEventListener('keydown', (e) => {
            if (e.key === 'Enter') { load(); }
        });
        el('bt-pipe-method').addEventListener('change', function () {
            P.method = this.value;
            P.afterCache = null;
            renderAll();
        });
        panel.querySelectorAll('[data-src]').forEach((b) =>
            b.addEventListener('click', () => setSource(b.dataset.src)));
        el('bt-pipe-sample').addEventListener('click', sampleRegions);
        el('bt-pipe-view').querySelectorAll('[data-view]').forEach((b) =>
            b.addEventListener('click', function () {
                P.after = this.dataset.view === 'after';
                el('bt-pipe-view').querySelectorAll('[data-view]')
                    .forEach((x) => x.classList.toggle('active', x === this));
                renderGrid();
            }));
        el('bt-pipe-zero').addEventListener('change', function () {
            P.zeroFlagged = this.checked;
            renderGrid();
        });
        el('bt-pipe-colour').addEventListener('change', function () {
            P.colour = this.value;
            renderGrid();
        });
        el('bt-pipe-spot').addEventListener('change', function () {
            P.spot = this.checked;
            renderGrid();
        });
        el('bt-pipe-cap').addEventListener('change', function () {
            P.cap = parseInt(this.value, 10) || 3000;
            renderGrid();
        });
        el('bt-pipe-tile').addEventListener('change', function () {
            P.tile = this.value;
            renderGrid();
        });
        el('bt-pipe-bands').addEventListener('change', (e) => {
            const band = parseInt(e.target.dataset.band, 10);
            if (e.target.checked) { P.hiddenBands.delete(band); } else {
                P.hiddenBands.add(band);
            }
            renderGrid();
        });
        el('bt-pipe-zoom').addEventListener('click', () => {
            if (grid) {
                grid.dispatchAction({ type: 'dataZoom', start: 0, end: 100 });
            }
        });
        // Regions are placed in the Diagnostics closure; keep the count
        // on the button current without coupling the two scripts.
        setInterval(updateSampleButton, 1000);
        window.addEventListener('resize', () => {
            if (grid) { grid.resize(); }
            if (matrix) { matrix.resize(); }
        });
    });
}());
