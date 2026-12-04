/*
 * "Pipeline result" mode of the bleed-through page.
 *
 * Shows a spim-blind-unmixing output folder: the alpha matrix with its
 * tile-bootstrap CIs and flags, and the harness dye-line plots of the
 * voxels the alphas were estimated from, made interactive.
 *
 * Layout and rules follow the package's QC figure (qc/dyelines.py
 * alpha_lines) so the page and the PNGs agree:
 *   - panel (i, j), j < i: x = channel j, y = channel i. Default view:
 *     ONE block in real intensity (raw counts); the rays start at the
 *     block background (its per-channel median). "All blocks" view: raw
 *     intensity minus each block's median (signed, never clipped), rays
 *     from the origin;
 *   - points: a uniform sample of the voxels of each block whose rank
 *     (percentile in its block, channel i or j) is >= the slider value
 *     (default 0 = all voxels); at 95 this is the harness rule (above
 *     p95 of channel i OR j). Schema-1.0 exports hold p95 voxels only;
 *   - the x dye's ray is y = alpha[j->i] x, the y dye's ray is
 *     x = alpha[i->j] y, both from the origin;
 *   - colour = the nearer of the two rays, each axis in units of the
 *     block's std (pair_line_owner).
 *
 * Points = the evidence blocks exported by the package (viewer/). The
 * page only shows the package output; it estimates nothing.
 *
 * Self-contained closure. Opens the raw tiles and outlines the evidence
 * tiles through the hooks bleedthrough.js exposes on window.
 */
(function () {
    'use strict';

    /* ---------------- pure maths (exposed for tests) ---------------- */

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
     * Unit dye rays over all channels, in block-std units (std_nearest).
     * The ray of dye s = column s of the unit-diagonal mixing matrix
     * (A[s,s] = 1, A[d,s] = alpha[s->d], null -> 0), each channel divided
     * by its std, then scaled to length 1.
     * @param {object} alpha {"s->d": number|null}, as drawn.
     * @param {string[]} names Channel labels.
     * @param {number[]} std Block std per channel (names order).
     * @returns {number[][]} rays[s][c].
     */
    function dyeRays(alpha, names, std) {
        return names.map((s) => {
            const v = names.map((d, c) => {
                const a = s === d ? 1 : alpha[s + '->' + d];
                const av = (a !== null && isFinite(a)) ? a : 0;
                return av / (std[c] || 1);
            });
            const n = Math.hypot.apply(null, v) || 1;
            return v.map((x) => x / n);
        });
    }

    /**
     * Dye whose ray is nearest to a point over ALL channels (the
     * all-channel rule, prototype std_nearest): perpendicular distance to
     * each ray, or the distance to the origin for a point behind a ray.
     * Every point gets a dye (no grey, no unknown).
     * @param {number[]} u Point minus block background, in std units.
     * @param {number[][]} rays From dyeRays.
     * @returns {number} Dye index (names order).
     */
    function nearestDye(u, rays) {
        let uu = 0;
        for (let c = 0; c < u.length; c++) { uu += u[c] * u[c]; }
        let best = 0;
        let bestR = Infinity;
        for (let s = 0; s < rays.length; s++) {
            let along = 0;
            for (let c = 0; c < u.length; c++) { along += u[c] * rays[s][c]; }
            const r = along > 0 ? uu - along * along : uu;
            if (r < bestR) { bestR = r; best = s; }
        }
        return best;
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

    /**
     * Points per stratum for a uniform sample of the passing voxels.
     *
     * Each stratum (block x rank bin) holds a uniform sample of its
     * voxels; ``count`` voxels in the block, ``sampled`` rows stored,
     * ``pass`` stored rows that pass the panel's filter. Taking
     * n = s * count * pass / sampled from every stratum, with one s for
     * all, is a uniform sample of the passing voxels; s is as large as
     * the strata and ``cap`` allow.
     * @param {object[]} groups [{count, sampled, pass}].
     * @param {number} cap Most points in total.
     * @returns {number[]} Points to take per group.
     */
    function allocate(groups, cap) {
        let rate = Infinity;
        let total = 0;
        const w = groups.map((g) => {
            if (!(g.pass > 0 && g.sampled > 0 && g.count > 0)) { return 0; }
            rate = Math.min(rate, g.sampled / g.count);
            const x = g.count * g.pass / g.sampled;
            total += x;
            return x;
        });
        if (!total) { return groups.map(() => 0); }
        const s = Math.min(rate, cap / total);
        return groups.map((g, k) => Math.min(g.pass, Math.round(s * w[k])));
    }

    /**
     * Rows a panel shows with ranks (schema 1.1): rank of channel i or j
     * >= pct, visible, allocated with :func:`allocate`.
     * @param {object} D Data set (rank, bin, block, blocks).
     * @param {Uint8Array} visible 1 where the row's block is shown.
     * @param {number} i Channel index.
     * @param {number} j Channel index.
     * @param {number} pct Threshold, tenths of a percent (0-1000).
     * @param {number} cap Most rows.
     * @returns {Int32Array} Row indices.
     */
    function rankedRows(D, visible, i, j, pct, cap) {
        const groups = new Map();
        const ri = D.rank[i];
        const rj = D.rank[j];
        for (let r = 0; r < D.n; r++) {
            if (!visible[r]) { continue; }
            const key = D.block[r] * 16 + D.bin[r];
            let g = groups.get(key);
            if (!g) {
                const b = D.blocks.get(D.block[r]) || {};
                const counts = (b.bins || {}).counts || [];
                g = { count: counts[D.bin[r]] || 0, sampled: 0, pass: 0,
                    rows: [] };
                groups.set(key, g);
            }
            g.sampled += 1;
            if (Math.max(ri[r], rj[r]) >= pct) {
                g.pass += 1;
                g.rows.push(r);
            }
        }
        const list = Array.from(groups.values());
        const take = allocate(list, cap);
        let n = 0;
        take.forEach((k) => { n += k; });
        const out = new Int32Array(n);
        let k = 0;
        list.forEach((g, gi) => {
            for (let m = 0; m < take[gi]; m++) { out[k++] = g.rows[m]; }
        });
        return out.sort();
    }

    window.seeSpotPipelineMath = {
        yOwns, dyeRays, nearestDye, flaggedPairs, viewAlpha, panelRows,
        allocate, rankedRows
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
        // Position colours: viridis in 8 steps (dark = low, yellow = high;
        // readable with colour-vision deficiency).
        const POSITION_COLOURS = ['#440154', '#46327E', '#365C8D', '#277F8E',
            '#1FA187', '#4AC16D', '#A0DA39', '#FDE725'];
        // Colour option -> plain-language name of the coordinate.
        const POSITION = {
            z: 'depth in the tile (z, from the top of the tile)',
            y: 'position in the tile (y, from the tile edge)',
            x: 'position in the tile (x, from the tile edge)'
        };

        const P = {
            path: '',
            result: null,      // GET /pipeline payload
            method: '',
            data: null,        // evidence points (toData), or null
            zeroFlagged: false,
            colour: 'all',     // 'all' (all-channel rule) | 'owner' (pair)
            spot: false,
            ci: true,
            pct: 0,            // percentile threshold, tenths (0-1000)
            mode: 'block',     // 'block' (one, real intensity) | 'pooled'
            block: null,       // tile shown in 'block' mode (unitOf key)
            cap: 3000,
            posScale: null,    // {axis, lo, hi, um} of the shown points
            tile: '',
            seriesRows: []     // series index -> Int32Array of rows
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
         * @returns {object} Columnar data set.
         */
        function toData(pts, blocks) {
            const c = pts.columns;
            const byId = new Map();
            blocks.forEach((b) => byId.set(b.block_id, b));
            const hasRank = !!c.bin &&
                pts.channels.every((ch) => c['r_' + ch]);
            return {
                names: pts.channels,
                n: pts.n,
                v: pts.channels.map((ch) => Float32Array.from(c['v_' + ch])),
                rank: hasRank ? pts.channels.map((ch) =>
                    Uint16Array.from(c['r_' + ch])) : null,
                bin: hasRank ? Uint8Array.from(c.bin) : null,
                hasRank: hasRank,
                bright: Uint8Array.from(c.bright),
                block: Int32Array.from(c.block),
                z: Int32Array.from(c.z),
                y: Int32Array.from(c.y),
                x: Int32Array.from(c.x),
                blocks: byId
            };
        }

        function current() { return P.data; }
        function rec() { return P.result.methods[P.method]; }

        function visibleMask(D) {
            const vis = new Uint8Array(D.n);
            if (P.mode === 'block') {
                const ids = new Set(tileIds(D).blocks.get(P.block) || []);
                for (let r = 0; r < D.n; r++) {
                    vis[r] = ids.has(D.block[r]) ? 1 : 0;
                }
                return vis;
            }
            for (let r = 0; r < D.n; r++) {
                const b = D.blocks.get(D.block[r]) || {};
                vis[r] = !P.tile || b.tile === P.tile ? 1 : 0;
            }
            return vis;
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
                    P.path = root;
                    P.result = res;
                    el('bt-pipe-status').textContent = 'loading points…';
                    // The tile map first: the points (12 MB of JSON on
                    // s3) would slow its requests down on the server.
                    return openRawTiles(res).then(() => (res.has_points
                        ? getJSON(API + '/points?path=' + q(root)) : null));
                })
                .then((pts) => {
                    const res = P.result;
                    P.data = pts ? toData(pts, res.manifest.blocks) : null;
                    const methods = Object.keys(res.methods);
                    P.method = methods.includes('lean') ? 'lean' : methods[0];
                    el('bt-pipe-method').innerHTML = methods.map((m) =>
                        '<option value="' + m + '"' +
                        (m === P.method ? ' selected' : '') + '>' + m +
                        '</option>').join('');
                    el('bt-pipe-method-wrap').style.display =
                        methods.length > 1 ? '' : 'none';
                    el('bt-pipe-status').textContent = pts
                        ? pts.n.toLocaleString() + ' points in ' +
                          res.manifest.blocks.length + ' evidence blocks'
                        : 'rays only: this result has no viewer export';
                    el('bt-pipe-controls').style.display = 'block';
                    const ref = ((res.comparison || {}).reference || {}).alpha;
                    el('bt-pipe-spot-wrap').style.display = ref ? '' : 'none';
                    useConfig(res);
                    initView();
                    showGridTile();
                })
                .catch((e) => {
                    el('bt-pipe-status').textContent = '';
                    toast('Load failed: ' + e.message, 'error');
                })
                .finally(() => { btn.disabled = false; });
        }

        /**
         * Open the raw tiles the result was computed from (when no path
         * is set yet) and outline its evidence tiles. Called as soon as
         * the result arrives, so the tile map does not wait for the points.
         * @param {object} res GET /pipeline payload.
         * @returns {Promise<void>} Resolves when the tile map is shown (at
         *     once when no tiles are opened; never rejects).
         */
        function openRawTiles(res) {
            const first = Object.values(res.methods || {})[0] || {};
            const input = ((res.config || {}).input || first.input || '')
                .replace(/\/+$/, '');
            if (window.seeSpotBleedthroughMarkTiles) {
                window.seeSpotBleedthroughMarkTiles(
                    (first.selection || {}).tiles || []);
            }
            if (input && !diagState().basePath &&
                    window.seeSpotBleedthroughOpen) {
                // No slab yet: it would share the bandwidth with the
                // points; showGridTile opens a tile once the grid is drawn.
                return window.seeSpotBleedthroughOpen(input, { defer: true });
            }
            return Promise.resolve();
        }

        /**
         * Open in the slice viewer the tile the grid shows (else the first
         * evidence tile; else the first raw tile), after the grid is drawn.
         */
        function showGridTile() {
            if (!window.seeSpotBleedthroughShowTile ||
                    diagState().mode !== 'tiles') { return; }
            const D = current();
            const tiles = (rec().selection || {}).tiles || [];
            const shown = D && P.mode === 'block' && P.block &&
                !String(P.block).startsWith('block:') ? P.block : '';
            window.seeSpotBleedthroughShowTile(shown || tiles[0] || '');
        }

        /**
         * Outline the evidence tiles of the selected method; warn when the
         * tiles open in the viewer are not the result's input.
         * @param {object} res GET /pipeline payload.
         */
        function useConfig(res) {
            const r = rec();
            const st = diagState();
            const input = ((res.config || {}).input || r.input || '')
                .replace(/\/+$/, '');
            if (window.seeSpotBleedthroughMarkTiles) {
                window.seeSpotBleedthroughMarkTiles(
                    (r.selection || {}).tiles || []);
            }
            if (input && st.basePath &&
                    st.basePath.replace(/\/+$/, '') !== input) {
                toast('Note: this result was computed from ' + input +
                    ', not from the tiles open in the viewer', 'error');
            }
        }

        function fillFilters() {
            const D = current();
            const tiles = new Set();
            D.blocks.forEach((b) => {
                if (b.tile) { tiles.add(b.tile); }
            });
            el('bt-pipe-tile').innerHTML = '<option value="">all tiles (' +
                tiles.size + ')</option>' + Array.from(tiles).sort()
                .map((t) => '<option value="' + t + '">' + t + '</option>')
                .join('');
            el('bt-pipe-tile').style.display = tiles.size ? '' : 'none';
            P.tile = '';
        }

        /**
         * One label per block: "block 15 · Tile_X_0002_Y_0006 · band 3".
         * @param {object} D Data set.
         * @param {number} id Block id.
         * @returns {string} Label.
         */
        function blockLabel(D, id) {
            const b = D.blocks.get(id) || {};
            return 'block ' + id +
                (b.tile ? ' · ' + String(b.tile).replace(/_Z_\d+$/, '') : '') +
                (b.band !== undefined ? ' · depth band ' + b.band : '');
        }

        /**
         * The unit shown in 'one tile' mode for a block: its tile name
         * (a block without a tile stays one unit).
         * @param {object} D Data set.
         * @param {number} id Block id.
         * @returns {string} Unit key.
         */
        function unitOf(D, id) {
            const b = D.blocks.get(id) || {};
            return b.tile ? String(b.tile) : 'block:' + id;
        }

        /**
         * Label of a unit: the tile name ("Tile_X_0002_Y_0006").
         * @param {object} D Data set.
         * @param {string} key unitOf key.
         * @returns {string} Label.
         */
        function unitLabel(D, key) {
            return key.startsWith('block:')
                ? blockLabel(D, parseInt(key.slice(6), 10))
                : key.replace(/_Z_\d+$/, '');
        }

        /**
         * Tiles that hold points (in block order), and the default one:
         * the strongest signal (largest mean over its blocks of the sum
         * over channels of p99.9 / std).
         * @param {object} D Data set.
         * @returns {object} {ids: unit keys, best, blocks: key -> ids}.
         */
        function tileIds(D) {
            const seen = new Set(D.block);
            const blocks = new Map();
            Array.from(D.blocks.keys()).filter((id) => seen.has(id))
                .sort((a, b) => a - b).forEach((id) => {
                    const key = unitOf(D, id);
                    if (!blocks.has(key)) { blocks.set(key, []); }
                    blocks.get(key).push(id);
                });
            let best = null;
            let top = -Infinity;
            blocks.forEach((ids, key) => {
                const score = ids.reduce((acc, id) => {
                    const b = D.blocks.get(id);
                    return acc + D.names.reduce((s, c) => {
                        const hi = ((b.lims || {})[c] || [0, 0])[1];
                        const sd = (b.std || {})[c] || 1;
                        return s + hi / sd;
                    }, 0);
                }, 0) / ids.length;
                if (score > top) { top = score; best = key; }
            });
            return { ids: Array.from(blocks.keys()), best: best,
                blocks: blocks };
        }

        /**
         * Real intensity of one tile: each point gets its own block's
         * raw median back; the lines start at the tile background (the
         * mean of its blocks' medians).
         * @param {object} D Data set.
         * @returns {object} {byBlock: id -> [median per channel], o}.
         */
        function tileBackground(D) {
            const ids = tileIds(D).blocks.get(P.block) || [];
            const byBlock = new Map();
            ids.forEach((id) => {
                const med = (D.blocks.get(id) || {}).median || {};
                byBlock.set(id, D.names.map((c) =>
                    (isFinite(med[c]) ? med[c] : 0)));
            });
            const o = D.names.map((_, c) => (ids.length
                ? ids.reduce((acc, id) => acc + byBlock.get(id)[c], 0) /
                  ids.length : 0));
            return { byBlock: byBlock, o: o, n: ids.length };
        }

        /** Fill the tile selector; keep the shown tile if it still exists. */
        function fillBlocks() {
            const D = current();
            const sel = el('bt-pipe-block');
            if (!D) { sel.innerHTML = ''; return; }
            const { ids, best } = tileIds(D);
            if (!ids.includes(P.block)) { P.block = best; }
            sel.innerHTML = ids.map((key) => '<option value="' + key + '"' +
                (key === P.block ? ' selected' : '') + '>' +
                unitLabel(D, key) + '</option>').join('');
        }

        /** Show the controls of the current mode. */
        function applyMode() {
            const one = P.mode === 'block';
            el('bt-pipe-mode').querySelectorAll('[data-pmode]').forEach((b) =>
                b.classList.toggle('active', b.dataset.pmode === P.mode));
            el('bt-pipe-blocknav').style.display = one ? 'flex' : 'none';
            el('bt-pipe-tile').style.visibility = one ? 'hidden' : '';
        }

        /**
         * Step to the previous or next block.
         * @param {number} step -1 or +1.
         */
        function stepBlock(step) {
            const D = current();
            if (!D) { return; }
            const { ids } = tileIds(D);
            const k = ids.indexOf(P.block);
            P.block = ids[(k + step + ids.length) % ids.length];
            el('bt-pipe-block').value = P.block;
            renderGrid();
        }

        /* ---------- header, matrix, figures ---------- */

        /**
         * Dataset name of the raw data a result was computed from:
         * s3://bucket/<name>/image_radial_correction -> <name>.
         * @param {string} input unmixing.json / config.yaml input.
         * @returns {string} The name, or '' when there is none.
         */
        function sourceDataset(input) {
            const parts = String(input || '').replace(/\/+$/, '')
                .split('/').filter(Boolean);
            if (/^[a-z0-9]+:$/.test(parts[0] || '')) {   // s3: bucket name
                return parts[2] || parts[1] || '';
            }
            return parts.length > 1 ? parts[parts.length - 2]
                : (parts[0] || '');
        }

        /** Header: the name of the raw dataset the result comes from. */
        function renderHeader() {
            const r = rec();
            const name = sourceDataset(
                (P.result.config || {}).input || r.input) || r.dataset;
            el('bt-pipe-header').innerHTML = '<b class="bt-mono" ' +
                'style="font-size:15px;">' + name + '</b>';
        }

        function renderMatrix() {
            const r = rec();
            const names = r.channels;
            const flagged = flaggedPairs(r);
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

        /* ---------- dye-line grid ---------- */

        /**
         * Axis range per channel: p0.1-p99.9 of the shown values, always
         * holding the ray start (the origin, or the tile background).
         * @param {object} D Data set.
         * @param {Float32Array[]} vals Values per channel (background removed).
         * @param {Uint8Array} vis Visible rows.
         * @param {number[]} off Ray start per channel.
         * @param {function(number): number[]} shiftOf Row -> offset per
         *     channel added for display (the block median, or zeros).
         * @returns {object[]} {low, high} per channel.
         */
        function axisRanges(D, vals, vis, off, shiftOf) {
            return D.names.map((_, c) => {
                const xs = [];
                const bit = 1 << c;
                for (let r = 0; r < D.n; r++) {
                    if (!vis[r]) { continue; }
                    const ok = D.hasRank ? D.rank[c][r] >= P.pct
                        : (D.bright[r] & bit);
                    if (ok) { xs.push(vals[c][r] + shiftOf(r)[c]); }
                }
                if (!xs.length) { return { low: off[c] - 1, high: off[c] + 1 }; }
                xs.sort((a, b) => a - b);
                const at = (f) => xs[Math.min(xs.length - 1,
                    Math.floor(f * xs.length))];
                return { low: Math.min(off[c], at(0.001)),
                    high: Math.max(at(0.999), off[c] + 1) };
            });
        }

        /**
         * Ray end points from the start o = [x0, y0] to the panel edge.
         * @param {number[]} o Start (origin or block background).
         * @param {number} a Slope (alpha).
         * @param {number} end Axis maximum along the dye's own axis.
         * @param {boolean} horizontal x dye (y = a x) or y dye (x = a y).
         * @returns {number[][]} Two points.
         */
        function rayPoints(o, a, end, horizontal) {
            const L = horizontal ? end - o[0] : end - o[1];
            return horizontal ? [[o[0], o[1]], [o[0] + L, o[1] + a * L]]
                : [[o[0], o[1]], [o[0] + a * L, o[1] + L]];
        }

        function rayLines(k, a, end, horizontal, colour, o) {
            // Dark underlay + dye colour, as the QC figure strokes them.
            const pts = rayPoints(o, a, end, horizontal);
            return [
                { type: 'line', xAxisIndex: k, yAxisIndex: k, silent: true,
                    symbol: 'none', data: pts, z: 5,
                    lineStyle: { color: '#000', width: 3.6 } },
                { type: 'line', xAxisIndex: k, yAxisIndex: k, silent: true,
                    symbol: 'none', data: pts, z: 6,
                    lineStyle: { color: colour, width: 2.2 } }
            ];
        }

        function wedge(k, lo, hi, end, horizontal, o) {
            const p = [o].concat([rayPoints(o, lo, end, horizontal)[1],
                rayPoints(o, hi, end, horizontal)[1]]);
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

        /**
         * Level-0 voxel size of the tiles, in µm (z, y, x): the block
         * voxel of the result divided by 2 per pyramid level (the tile
         * pyramids halve z, y and x at each level).
         * @returns {number[]|null} [z, y, x] in µm, or null when unknown.
         */
        function voxelUm() {
            const res = P.result || {};
            const src = res.manifest || res.config || {};
            const um = src.block_voxel_um;
            if (!Array.isArray(um) || um.length !== 3 ||
                    !isFinite(src.level)) {
                return null;
            }
            return um.map((v) => v / Math.pow(2, src.level));
        }

        /**
         * Range of one coordinate over the shown points.
         * @param {object} D Data set (z, y, x: tile level-0 voxels).
         * @param {Uint8Array} vis Visible rows.
         * @param {string} axis 'z', 'y' or 'x'.
         * @returns {object} {axis, lo, hi, um} (um = µm per voxel or null).
         */
        function positionScale(D, vis, axis) {
            const c = D[axis];
            let lo = Infinity;
            let hi = -Infinity;
            for (let r = 0; r < D.n; r++) {
                if (vis[r]) {
                    if (c[r] < lo) { lo = c[r]; }
                    if (c[r] > hi) { hi = c[r]; }
                }
            }
            const um = voxelUm();
            return { axis: axis, lo: lo, hi: hi,
                um: um ? um['zyx'.indexOf(axis)] : null };
        }

        /**
         * Colour step (0-7) of one coordinate on the shown range.
         * @param {number} v Coordinate (voxels).
         * @param {object} s positionScale result.
         * @returns {number} Step index.
         */
        function positionStep(v, s) {
            const n = POSITION_COLOURS.length;
            const f = s.hi > s.lo ? (v - s.lo) / (s.hi - s.lo) : 0;
            return Math.min(n - 1, Math.max(0, Math.floor(f * n)));
        }

        /**
         * A coordinate as text: µm when the voxel size is known.
         * @param {number} v Coordinate (voxels).
         * @param {object} s positionScale result.
         * @returns {string} e.g. "38 µm" or "64 vox".
         */
        function positionText(v, s) {
            return s.um ? Math.round(v * s.um) + ' µm' : v + ' vox';
        }

        function ownerFinder(D, alpha) {
            // row -> dye index by the all-channel rule; rays per block
            // (block std), computed once per grid render.
            const names = D.names;
            const own = new Int16Array(D.block.length).fill(-1);
            const perBlock = new Map();
            const u = new Array(names.length);
            return (row) => {
                if (own[row] >= 0) { return own[row]; }
                const id = D.block[row];
                if (!perBlock.has(id)) {
                    const sd = (D.blocks.get(id) || {}).std || {};
                    const std = names.map((c) => sd[c] || 1);
                    perBlock.set(id, { std: std,
                        rays: dyeRays(alpha, names, std) });
                }
                const b = perBlock.get(id);
                for (let c = 0; c < names.length; c++) {
                    u[c] = D.v[c][row] / b.std[c];
                }
                own[row] = nearestDye(u, b.rays);
                return own[row];
            };
        }

        function colourGroups(D, rows, i, j, vals, a, ownerOf) {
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
                if (P.colour === 'all') {
                    const dye = D.names[ownerOf(r)];
                    add(dye, window.seeSpotColor(dye), r);
                } else if (P.colour === 'block') {
                    add('block ' + D.block[r],
                        PALETTE[D.block[r] % PALETTE.length], r);
                } else if (POSITION[P.colour] && P.posScale) {
                    const k = positionStep(D[P.colour][r], P.posScale);
                    add(P.colour + ' step ' + k, POSITION_COLOURS[k], r);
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

        /**
         * Panel title line, in plain words:
         * "594 → 561: 54.2 % (95 % CI 52.2–55.8 %)" (+ ⚑ when flagged).
         * @param {string} p "s->d".
         * @param {object} alpha Drawn alphas.
         * @param {object} r unmixing.json.
         * @param {Set<string>} flagged Flagged pairs.
         * @returns {string} One line.
         */
        function pairLine(p, alpha, r, flagged) {
            const [s, d] = p.split('->');
            const a = alpha[p];
            const c = (r.ci || {})[p];
            const pc = (x) => (100 * x).toFixed(1);
            let text = s + ' → ' + d + ': ';
            if (a === null || a === undefined || !isFinite(a)) {
                text += 'not estimated';
            } else {
                text += pc(a) + ' %';
                if (c && isFinite(c.lo) && isFinite(c.hi)) {
                    text += '  (95 % CI ' + pc(c.lo) + '–' + pc(c.hi) + ' %)';
                }
            }
            if (flagged.has(p)) { text += '  ⚑'; }
            return text;
        }

        function buildGrid() {
            const D = current();
            const r = rec();
            const names = D.names;
            const n = names.length;
            const vals = D.v;
            const vis = visibleMask(D);
            // Real intensity of one tile: each point gets its block's raw
            // median back; the lines start at the tile background.
            const tb = P.mode === 'block' ? tileBackground(D) : null;
            const off = tb ? tb.o : names.map(() => 0);
            const zero = names.map(() => 0);
            const shiftOf = (row) => (tb
                ? tb.byBlock.get(D.block[row]) || zero : zero);
            const ranges = axisRanges(D, vals, vis, off, shiftOf);
            P.posScale = POSITION[P.colour]
                ? positionScale(D, vis, P.colour) : null;
            const alpha = viewAlpha(r, P.zeroFlagged);
            const ownerOf = ownerFinder(D, alpha);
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
                    grids.push({ left: left + '%', top: (top + 3.4) + '%',
                        width: (cw - 2.2) + '%', height: (ch - 7.2) + '%' });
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
                    const a = { xy: alpha[pxy], yx: alpha[pyx] };
                    const rows = D.hasRank
                        ? rankedRows(D, vis, i, j, P.pct, P.cap)
                        : panelRows(D.bright, vis, i, j, P.cap);
                    shown += rows.length;
                    colourGroups(D, rows, i, j, vals, a, ownerOf).forEach((g) => {
                        const flat = new Float32Array(g.rows.length * 2);
                        g.rows.forEach((row, m) => {
                            const sh = shiftOf(row);
                            flat[2 * m] = vals[j][row] + sh[j];
                            flat[2 * m + 1] = vals[i][row] + sh[i];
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
                    const o = [off[j], off[i]];
                    if (P.mode === 'block') {   // the block background
                        P.seriesRows[series.length] = null;
                        series.push({ type: 'scatter', name: 'background',
                            xAxisIndex: k, yAxisIndex: k, z: 8,
                            symbolSize: 9, data: [o], silent: true,
                            itemStyle: { color: '#fff', borderColor: '#000',
                                borderWidth: 1.6 } });
                    }
                    [[pxy, a.xy, ranges[j].high, true, names[j]],
                        [pyx, a.yx, ranges[i].high, false, names[i]]]
                        .forEach(([p, av, end, hor, dye]) => {
                            const c = ci[p];
                            if (P.ci && c && isFinite(c.lo) &&
                                    isFinite(c.hi) &&
                                    !(P.zeroFlagged && flagged.has(p))) {
                                series.push(wedge(k, c.lo, c.hi, end, hor,
                                    o));
                            }
                            if (av !== null && av !== undefined &&
                                    isFinite(av)) {
                                rayLines(k, av, end, hor,
                                    window.seeSpotColor(dye), o)
                                    .forEach((s) => series.push(s));
                            }
                            if (P.spot && ref && isFinite(ref[p])) {
                                const e = end;
                                series.push({ type: 'line', xAxisIndex: k,
                                    yAxisIndex: k, silent: true,
                                    symbol: 'none', z: 7,
                                    data: rayPoints(o, ref[p], e, hor),
                                    lineStyle: { color: '#555',
                                        width: 1.3, type: 'dashed' } });
                            }
                        });
                    texts.push({ left: (left + 0.5) + '%', top: top + '%',
                        text: pairLine(pxy, alpha, r, flagged), size: 10 });
                    texts.push({ left: (left + 0.5) + '%',
                        top: (top + 1.5) + '%',
                        text: pairLine(pyx, alpha, r, flagged), size: 10 });
                }
            }
            texts.push({ left: '0.5%', top: '97.5%', size: 10,
                text: (P.mode === 'block' ? unitLabel(D, P.block) + ' · ' +
                        tb.n + ' block' + (tb.n === 1 ? '' : 's') +
                        ' · real intensity · ' : 'all blocks · intensity ' +
                        'minus each block background · ') + (D.hasRank
                    ? 'voxels with rank ≥ p' + (P.pct / 10).toFixed(1) +
                      ' in x or y (uniform sample)'
                    : 'voxels > p95 in x or y (export 1.0)') + ' · ' +
                    shown.toLocaleString() + ' points · evidence blocks' });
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
                el('bt-pipe-key').textContent = '';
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
            renderKey();
        }

        /** Legend of the grid: what every mark means. */
        function renderKey() {
            const r = rec();
            const ref = ((P.result.comparison || {}).reference || {}).alpha;
            const item = (svg, text) => '<span style="margin-right:16px;' +
                'white-space:nowrap;">' + '<svg width="26" height="12" ' +
                'style="vertical-align:middle;">' + svg + '</svg> ' + text +
                '</span>';
            const parts = [];
            parts.push(item('<line x1="1" y1="11" x2="25" y2="2" ' +
                'stroke="#000" stroke-width="3.6"/><line x1="1" y1="11" ' +
                'x2="25" y2="2" stroke="#1976D2" stroke-width="2.2"/>',
                'line = share of one dye that shows up in the other ' +
                'channel (line colour = the dye; title: share [95 % CI])'));
            if (P.mode === 'block') {
                parts.push(item('<circle cx="13" cy="6" r="4" ' +
                    'fill="#fff" stroke="#000" stroke-width="1.5"/>',
                    'background of the tile (mean of its blocks): ' +
                    'the lines start here'));
            }
            if (P.ci) {
                parts.push(item('<polygon points="1,11 25,0 25,7" ' +
                    'fill="rgba(0,0,0,0.12)"/>', 'grey wedge = 95 % CI ' +
                    '(bootstrap over tiles, B ' + ((r.bootstrap || {}).B ||
                        '?') + ')'));
            }
            if (P.spot && ref) {
                parts.push(item('<line x1="1" y1="11" x2="25" y2="2" ' +
                    'stroke="#555" stroke-width="1.3" ' +
                    'stroke-dasharray="4,3"/>', 'dashed = HCR spot ratio ' +
                    'matrix (' + String(((P.result.comparison || {})
                        .reference || {}).source || '').split('/')
                        .slice(-2).join('/') + ')'));
            }
            if (flaggedPairs(r).size) {
                parts.push(item('', '⚑ = flagged: the two dyes may label ' +
                    'the same structure, or the leak is real'));
            }
            const s = P.posScale;
            if (POSITION[P.colour] && s && isFinite(s.lo)) {
                const bar = POSITION_COLOURS.map((c) => '<span style="' +
                    'display:inline-block;width:14px;height:10px;' +
                    'vertical-align:middle;background:' + c + ';"></span>')
                    .join('');
                parts.push('<span style="white-space:nowrap;">points: ' +
                    'colour = ' + POSITION[P.colour] + ': ' +
                    positionText(s.lo, s) + ' ' + bar + ' ' +
                    positionText(s.hi, s) + ' (range of the points shown)' +
                    '</span>');
            } else {
                const chips = r.channels.map((c) => '<span style="' +
                    'white-space:nowrap;"><span style="display:inline-block;' +
                    'width:10px;height:10px;border-radius:50%;' +
                    'vertical-align:middle;background:' +
                    window.seeSpotColor(c) + ';"></span> ' + c + '</span>')
                    .join(' ');
                parts.push(item('', 'points: ' + (P.colour === 'all'
                    ? 'colour = the dye whose ray is nearest to the point ' +
                      'over all channels (axes in block std units); a dye ' +
                      'has the same colour in every panel'
                    : P.colour === 'owner'
                        ? 'colour = the nearer of the panel\'s two dye rays ' +
                          '(axes in block std units), as the QC figures'
                        : P.colour === 'block' ? 'colour = block (one colour ' +
                          'per block)' : 'colour = ' + P.colour)));
                if (P.colour === 'all' || P.colour === 'owner') {
                    parts.push('<span style="margin-right:16px;">' + chips +
                        '</span>');
                }
            }
            el('bt-pipe-key').innerHTML = parts.join('');
        }

        function showVoxel(row, pair) {
            const D = current();
            const b = D.blocks.get(D.block[row]) || {};
            const names = D.names;
            const med = b.median || {};
            const line = names.map((c, k) => c + ' ' +
                D.v[k][row].toFixed(1) + (med[c] !== undefined
                    ? ' (raw ' + (D.v[k][row] + med[c]).toFixed(0) + ')' : ''))
                .join('   ');
            const card = el('bt-pipe-voxel');
            card.style.display = 'block';
            card.innerHTML = '<b>Voxel</b> — ' + (b.name || 'block ' +
                D.block[row]) + (b.tile ? ' · tile ' + b.tile : '') +
                (b.band !== undefined ? ' · band ' + b.band : '') +
                ' · level-0 z=' + D.z[row] + ' y=' + D.y[row] + ' x=' +
                D.x[row] + '<div class="vals" style="font-family:monospace;' +
                'margin:6px 0;">' + line + '</div>' +
                '<button class="bt-btn" id="bt-pipe-ng" style="width:auto;' +
                'padding:6px 12px;">Open ' + (b.tile ? 'raw tile'
                    : 'fused volume') +
                ' in Neuroglancer &#8599;</button>';
            // Ask for the link now: its display range is read from S3
            // (~0.3-1 s), so it is usually ready when the button is
            // clicked and the tab opens at once.
            const link = getJSON('/api/bleedthrough/ng-link', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    zarr_paths: names.map((c) => (b.zarr || {})[c])
                        .filter(Boolean),
                    position: [D.z[row], D.y[row], D.x[row]],
                    channels: pair
                })
            });
            let url = null;
            let failed = null;
            link.then((d) => { url = d.url; }, (e) => { failed = e; });
            el('bt-pipe-ng').addEventListener('click', function () {
                if (url) { window.open(url, '_blank'); return; }
                if (failed) {
                    toast('Link failed: ' + failed.message, 'error');
                    return;
                }
                // Not ready yet: open the tab inside the click (a pop-up
                // blocker allows that) and point it at the link later.
                const tab = window.open('', '_blank');
                this.disabled = true;
                link.then((d) => {
                    if (tab) { tab.location = d.url; } else {
                        window.open(d.url, '_blank');
                    }
                })
                    .catch((e) => {
                        if (tab) { tab.close(); }
                        toast('Link failed: ' + e.message, 'error');
                    })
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
            renderGrid();
        }

        /** Raw-tile viewer state (read-only; set by bleedthrough.js). */
        function diagState() {
            return window.seeSpotBleedthroughState || {};
        }

        /** First draw after a load: filters, tile list, mode, figures. */
        function initView() {
            const D = current();
            const pct = el('bt-pipe-pct');
            pct.disabled = !!D && !D.hasRank;
            el('bt-pipe-pct-val').textContent = pct.disabled ? 'p95 (1.0)'
                : (P.pct / 10).toFixed(1);
            if (D) { fillFilters(); }
            fillBlocks();
            applyMode();
            renderAll();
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
            renderAll();
        });
        el('bt-pipe-mode').querySelectorAll('[data-pmode]').forEach((b) =>
            b.addEventListener('click', function () {
                P.mode = this.dataset.pmode;
                applyMode();
                renderGrid();
            }));
        el('bt-pipe-block').addEventListener('change', function () {
            P.block = this.value;
            renderGrid();
        });
        el('bt-pipe-prev').addEventListener('click', () => stepBlock(-1));
        el('bt-pipe-next').addEventListener('click', () => stepBlock(1));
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
        el('bt-pipe-ci').addEventListener('change', function () {
            P.ci = this.checked;
            renderGrid();
        });
        // A full redraw takes a few hundred ms at the default caps, so the
        // label follows the drag and the grid redraws when it pauses.
        let pctTimer = 0;
        el('bt-pipe-pct').addEventListener('input', function () {
            P.pct = parseInt(this.value, 10) || 0;
            el('bt-pipe-pct-val').textContent = (P.pct / 10).toFixed(1);
            clearTimeout(pctTimer);
            pctTimer = setTimeout(renderGrid, 150);
        });
        el('bt-pipe-cap').addEventListener('change', function () {
            P.cap = parseInt(this.value, 10) || 3000;
            renderGrid();
        });
        el('bt-pipe-tile').addEventListener('change', function () {
            P.tile = this.value;
            renderGrid();
        });
        el('bt-pipe-zoom').addEventListener('click', () => {
            if (grid) {
                grid.dispatchAction({ type: 'dataZoom', start: 0, end: 100 });
            }
        });
        window.addEventListener('resize', () => {
            if (grid) { grid.resize(); }
            if (matrix) { matrix.resize(); }
        });
    });
}());
