/*
 * Bleed-through page: raw tiles and the slice viewer.
 *
 * Standalone DOMContentLoaded closure, matching unmixed_spots.js. Channel
 * colours come from the shared colors.js. pipeline_view.js loads a
 * spim-blind-unmixing result and opens its raw tiles here through the
 * window.seeSpotBleedthrough* bridges below: a tile mosaic (evidence
 * tiles outlined) and a slice viewer (one channel or an overlay; scroll
 * to zoom, drag to move).
 */
document.addEventListener('DOMContentLoaded', function () {
    const el = (id) => document.getElementById(id);

    const detectStatus = el('bt-detect-status');
    const sliceSlider = el('bt-slice-slider');
    const sliceVal = el('bt-slice-val');
    const sliceAxis = el('bt-slice-axis');
    const viewChannel = el('bt-view-channel');
    const overlayToggle = el('bt-overlay');
    const overlayChs = el('bt-overlay-chs');
    const contrastSlider = el('bt-contrast-slider');
    const contrastVal = el('bt-contrast-val');
    const contrastReset = el('bt-contrast-reset');
    const viewerImg = el('bt-viewer-img');
    const viewerWrap = el('bt-viewer-wrap');
    const viewerHint = el('bt-viewer-hint');
    const viewerDims = el('bt-viewer-dims');
    const viewerBusy = el('bt-viewer-busy');
    const HINT = 'Scroll = zoom · drag = move';

    // Which axis each plane holds fixed, and which it shows (row, col).
    // Indices are into a [z, y, x] triple.
    const PLANES = {
        XY: { fixed: 0, row: 1, col: 2, label: 'Z' },
        ZY: { fixed: 2, row: 0, col: 1, label: 'X' },
        ZX: { fixed: 1, row: 0, col: 2, label: 'Y' }
    };
    // Viewer resolution: the coarsest level whose plane is at least
    // VIEW_TARGET_PX wide, read without decimation up to VIEW_MAX_PX.
    // A finer level decimated down costs 4x the chunk decoding per level
    // for the same picture (s3 tiles: level 1 /3 = 319 px took ~1.3 s per
    // channel; level 2 /1 = 477 px takes ~0.5 s).
    const VIEW_TARGET_PX = 320;
    const VIEW_MAX_PX = 640;
    // Slab payload budget: the depth shrinks when planes are larger.
    const SLAB_BUDGET_BYTES = 10e6;
    // Planes per request. Consecutive planes share chunks, so a slab
    // costs about what one plane costs; this is capped by payload, not
    // by read time.
    const DEFAULT_SLAB_DEPTH = 48;
    const MAX_SLABS = 6;
    const OVERLAY_CONTRAST = [50, 99.5];   // per channel: median -> black
    const PREFETCH_EDGE = 8;
    const HIST_BINS = 1024;
    // Fraction of the projection's range above the floor that counts as
    // imaged tissue rather than empty margin.
    const CONTENT_CUT = 0.06;
    const CONTENT_PAD = 0.03;
    // Only auto-crop when it saves a real amount of the frame.
    const AUTOFIT_MIN_GAIN = 0.9;
    // Whole-stack preload: coarser than a slab, but it removes slab
    // boundaries entirely once it lands.
    const VOLUME_TARGET_PX = 192;
    const VOLUME_BUDGET_BYTES = 24 * 1024 * 1024;
    // Zoom: a wheel notch scales by ZOOM_STEP; the zoomed window is read
    // at the coarsest level that still gives ZOOM_TARGET_PX pixels, so
    // the image gets sharper as you zoom in. ZOOM_MIN_VOX = smallest
    // window (level-0 voxels).
    const ZOOM_STEP = 1.25;
    const ZOOM_TARGET_PX = 512;
    const ZOOM_MIN_VOX = 48;
    const ZOOM_IDLE_MS = 250;
    const DRAG_PX = 4;
    // Quiet period before fetching a sharper slab.
    const SHARPEN_IDLE_MS = 500;
    let state = {
        basePath: '',
        mode: 'fused',         // 'fused' or 'tiles' (raw acquisition tiles)
        tiles: [],             // tiles mode: [{name, x, y, z, channels}]
        tile: '',              // tiles mode: the tile in the viewer
        tileGrid: null,        // tiles mode: {nx, ny, nz}
        markedTiles: new Set(),  // tiles outlined in the mosaic
        channels: [],          // [{name, zarr_path, shape_zyx}]
        levels: [],            // [{level, shape_zyx}]
        shape0: null,          // [z, y, x] at full resolution
        plane: 'XY',
        slice: 0,              // in LEVEL-0 voxels
        viewLevel: 0,
        contrast: [0.5, 99.5],   // display window, as percentiles
        slabs: new Map(),      // key -> {data, n, rows, cols, start, hist}
        overlay: false,        // several channels at once, each in its colour
        overlayOff: new Set(), // channels unticked in the overlay
        pending: new Map(),    // in-flight slab requests
        slabDepth: DEFAULT_SLAB_DEPTH,
        loadToken: 0,
        viewReady: false,
        viewDeferred: false,   // tiles detected, no slab read yet
        crop: null,            // {row0,row1,col0,col1} at view level
        zoomed: false,         // crop set by wheel/drag (not auto-fit)
        autoFitDone: false,
        volume: null,          // whole plane stack, low resolution
        volumeKey: null,
        volumeLoading: null,
        sharpenTimer: null,
        frame: null,           // reused ImageData
        lut: null              // reused value -> byte table
    };

    // Bridges for pipeline_view.js: the viewer state (base path, mode),
    // the evidence tiles to outline, and opening a result's raw tiles.
    window.seeSpotBleedthroughState = state;
    window.seeSpotBleedthroughMarkTiles = (names) => {
        state.markedTiles = new Set(names || []);
        renderMosaic();
    };
    // Resolves once the tile map image is loaded, so the page can hold
    // heavier requests until then. With {defer: true} no slab is read
    // until seeSpotBleedthroughShowTile names the tile to show.
    window.seeSpotBleedthroughOpen = (path, opts) => detect(path, opts);
    window.seeSpotBleedthroughShowTile = (name) => selectTile(
        name || state.tile);

    /* ---------------- helpers ---------------- */

    /**
     * Show a transient corner message. Mirrors the spots page helper.
     * @param {string} message Text to show.
     * @param {string} type One of 'error', 'success' or 'info'.
     */
    function toast(message, type) {
        const box = document.createElement('div');
        const palette = {
            error: ['#ffebee', '#c62828'],
            success: ['#e8f5e9', '#2e7d32'],
            info: ['#e3f2fd', '#1565c0']
        }[type] || ['#e3f2fd', '#1565c0'];
        Object.assign(box.style, {
            position: 'fixed', top: '60px', right: '20px', zIndex: 10000,
            padding: '10px 14px', borderRadius: '4px', fontSize: '13px',
            maxWidth: '380px', boxShadow: '0 2px 8px rgba(0,0,0,0.2)',
            backgroundColor: palette[0], color: palette[1]
        });
        box.textContent = message;
        document.body.appendChild(box);
        setTimeout(() => box.remove(), 6000);
    }

    /**
     * Pick the coarsest pyramid level still large enough to look at.
     * Mirrors zarr_reader.choose_preview_level so the client always
     * knows which level it is showing and can convert coordinates
     * without waiting for the server to tell it.
     * @param {string} plane Plane name.
     * @returns {number} Level index.
     */
    function chooseLevel(plane) {
        const spec = PLANES[plane];
        for (let i = state.levels.length - 1; i >= 0; i--) {
            const shape = state.levels[i].shape_zyx;
            if (Math.max(shape[spec.row], shape[spec.col]) >= VIEW_TARGET_PX) {
                return i;
            }
        }
        return 0;
    }

    /**
     * Ratio between full resolution and a level, per axis.
     * Levels here are anisotropic (z is not halved until level 3), so
     * a single 2**level factor would misplace every point.
     * @param {number} level Level index.
     * @returns {number[]} Multipliers for z, y and x.
     */
    function levelRatio(level) {
        const shape = state.levels[level].shape_zyx;
        return state.shape0.map((full, i) => full / shape[i]);
    }

    /* ---------------- channels + viewer ---------------- */

    /** Rebuild the slice slider for the current plane. */
    function buildSliceSlider() {
        const spec = PLANES[state.plane];
        const max = state.shape0[spec.fixed] - 1;
        state.slice = Math.min(state.slice, max);
        sliceAxis.textContent = spec.label;
        if (sliceSlider.noUiSlider) {
            sliceSlider.noUiSlider.destroy();
        }
        noUiSlider.create(sliceSlider, {
            start: [state.slice],
            connect: [true, false],
            step: 1,
            range: { min: 0, max: Math.max(max, 1) },
            format: {
                to: (v) => Math.round(v),
                from: (v) => Number(v)
            }
        });
        // 'update', not 'set': scrubbing is now local, so the image can
        // follow the handle instead of waiting for release.
        sliceSlider.noUiSlider.on('update', (values) => {
            state.slice = parseInt(values[0], 10);
            sliceVal.textContent = state.slice;
            showSlice();
        });
    }

    /**
     * The row/col window currently shown, in view-level voxels.
     *
     * Everything that converts between the canvas and the volume goes
     * through this, so cropping and zooming stay in step.
     * @returns {object} ``{row0, row1, col0, col1}``.
     */
    function viewBox() {
        const spec = PLANES[state.plane];
        const shape = state.levels[state.viewLevel].shape_zyx;
        return state.crop || {
            row0: 0, row1: shape[spec.row],
            col0: 0, col1: shape[spec.col]
        };
    }

    /**
     * Bounding box of actual signal in a slab, in view-level voxels.
     *
     * These volumes are a stitched mosaic inside a much larger bounding
     * box, so a lot of every plane is empty. Finding the imaged part
     * costs nothing here -- the slab is already in memory -- and lets
     * the next fetch spend its pixels on tissue.
     *
     * @param {object} rec Slab record.
     * @returns {object|null} ``{row0, row1, col0, col1}`` in level
     *     voxels, or null when nothing stands out from the background.
     */
    function contentBox(rec) {
        const planes = Math.min(rec.n, 6);
        const stepPlane = Math.max(1, Math.floor(rec.n / planes));
        const rows = rec.rows;
        const cols = rec.cols;
        const proj = new Uint16Array(rows * cols);
        for (let k = 0; k < rec.n; k += stepPlane) {
            const base = k * rows * cols;
            for (let i = 0; i < rows * cols; i++) {
                const v = rec.data[base + i];
                if (v > proj[i]) { proj[i] = v; }
            }
        }
        // Background is the flat floor of the projection; anything a
        // little above it counts as imaged.
        let lo = 65535;
        let hi = 0;
        for (let i = 0; i < proj.length; i++) {
            if (proj[i] < lo) { lo = proj[i]; }
            if (proj[i] > hi) { hi = proj[i]; }
        }
        if (hi <= lo) { return null; }
        const cut = lo + (hi - lo) * CONTENT_CUT;

        let r0 = rows, r1 = -1, c0 = cols, c1 = -1;
        for (let r = 0; r < rows; r++) {
            const base = r * cols;
            for (let c = 0; c < cols; c++) {
                if (proj[base + c] > cut) {
                    if (r < r0) { r0 = r; }
                    if (r > r1) { r1 = r; }
                    if (c < c0) { c0 = c; }
                    if (c > c1) { c1 = c; }
                }
            }
        }
        if (r1 < r0 || c1 < c0) { return null; }

        // Back to level voxels, through this slab's own decimation and
        // whatever crop produced it, plus a small margin.
        const box = viewBox();
        const scaleRow = (box.row1 - box.row0) / rows;
        const scaleCol = (box.col1 - box.col0) / cols;
        const padRow = (r1 - r0) * scaleRow * CONTENT_PAD;
        const padCol = (c1 - c0) * scaleCol * CONTENT_PAD;
        return {
            row0: Math.max(0, Math.round(box.row0 + r0 * scaleRow - padRow)),
            row1: Math.round(box.row0 + (r1 + 1) * scaleRow + padRow),
            col0: Math.max(0, Math.round(box.col0 + c0 * scaleCol - padCol)),
            col1: Math.round(box.col0 + (c1 + 1) * scaleCol + padCol)
        };
    }

    /**
     * Key for one cached slab.
     * @param {object} ch Channel record.
     * @param {number} start First plane index at the view level.
     * @returns {string} Cache key.
     */
    function slabKey(ch, start) {
        const b = viewBox();
        return [state.tile, ch.name, state.plane, state.viewLevel, start,
                b.row0, b.row1, b.col0, b.col1].join('|');
    }

    /**
     * First plane of the chunk-aligned slab containing an index.
     *
     * Snapping to the chunk grid is what keeps this cheap: a slab that
     * straddles two rows of chunks fetches twice as many as one that
     * sits inside a single row.
     * @param {number} pos Plane index at the view level.
     * @returns {number} Aligned start index.
     */
    function slabStart(pos) {
        return Math.floor(pos / state.slabDepth) * state.slabDepth;
    }

    /**
     * Fetch one slab, or return the cached copy.
     * @param {object} ch Channel record.
     * @param {number} start Aligned first plane index.
     * @returns {Promise<object>} Resolves to the cached slab record.
     */
    function fetchSlab(ch, start) {
        const key = slabKey(ch, start);
        const hit = state.slabs.get(key);
        if (hit) { return Promise.resolve(hit); }
        const pending = state.pending.get(key);
        if (pending) { return pending; }

        const url = '/api/bleedthrough/slab?zarr_path=' +
            encodeURIComponent(ch.zarr_path) +
            '&plane=' + state.plane +
            '&start=' + start +
            '&count=' + state.slabDepth +
            '&level=' + state.viewLevel +
            '&target_px=' + VIEW_MAX_PX +
            (state.crop
                ? '&crop=' + [state.crop.row0, state.crop.row1,
                              state.crop.col0, state.crop.col1].join(',')
                : '');

        const job = fetch(url)
            .then((r) => {
                if (!r.ok) { throw new Error('slab ' + r.status); }
                const dims = (r.headers.get('X-Slab-Shape') || '')
                    .split(',').map(Number);
                const step = parseInt(r.headers.get('X-Step'), 10) || 1;
                return r.arrayBuffer().then((buf) => ({
                    data: new Uint16Array(buf),
                    n: dims[0], rows: dims[1], cols: dims[2],
                    start: start, step: step,
                    hist: new Map()
                }));
            })
            .then((rec) => {
                state.slabs.set(key, rec);
                // Bound memory: a slab is a few MB and a session can
                // wander a long way through a volume.
                if (state.slabs.size > MAX_SLABS * overlayChannels().length) {
                    state.slabs.delete(state.slabs.keys().next().value);
                }
                state.pending.delete(key);
                return rec;
            })
            .catch((err) => {
                state.pending.delete(key);
                throw err;
            });
        state.pending.set(key, job);
        return job;
    }

    /**
     * Percentile bounds for one plane, from a cached histogram.
     *
     * The histogram is built once per plane; after that a contrast
     * change is two lookups, which is why the slider feels immediate.
     * @param {object} rec Slab record.
     * @param {number} index Plane index inside the slab.
     * @returns {number[]} The low and high intensity cut.
     */
    function planeBounds(rec, index) {
        let hist = rec.hist.get(index);
        if (!hist) {
            const bins = new Uint32Array(HIST_BINS);
            const len = rec.rows * rec.cols;
            const base = index * len;
            // Every 3rd pixel. Percentiles over 20k+ samples are
            // indistinguishable from percentiles over all of them, and
            // this runs on every new plane while scrubbing.
            const stride = 3;
            let max = 1;
            for (let i = 0; i < len; i += stride) {
                const v = rec.data[base + i];
                if (v > max) { max = v; }
            }
            const scale = (HIST_BINS - 1) / max;
            let total = 0;
            for (let i = 0; i < len; i += stride) {
                bins[(rec.data[base + i] * scale) | 0] += 1;
                total += 1;
            }
            hist = { bins: bins, max: max, total: total };
            rec.hist.set(index, hist);
        }
        const pick = (pct) => {
            const want = (pct / 100) * hist.total;
            let seen = 0;
            for (let b = 0; b < HIST_BINS; b++) {
                seen += hist.bins[b];
                if (seen >= want) {
                    return (b * hist.max) / (HIST_BINS - 1);
                }
            }
            return hist.max;
        };
        return [pick(state.contrast[0]), pick(state.contrast[1])];
    }

    /**
     * Paint one plane of a slab onto the canvas with the current window.
     * @param {object} rec Slab record.
     * @param {number} index Plane index inside the slab.
     */
    function paint(rec, index) {
        const [low, high] = planeBounds(rec, index);
        const span = Math.max(high - low, 1);
        const len = rec.rows * rec.cols;
        const base = index * len;
        const out = frameFor(rec);

        // A value -> byte table beats per-pixel arithmetic only when
        // there are more pixels than table entries. Building a 65k
        // table for a 24k-pixel preview plane costs more than it saves,
        // and the window moves on every plane while scrubbing.
        const hist = rec.hist.get(index);
        const lutSize = hist.max + 2;
        if (len > lutSize) {
            if (!state.lut || state.lut.length < lutSize) {
                state.lut = new Uint8Array(Math.max(lutSize, 4096));
            }
            const lut = state.lut;
            for (let v = 0; v < lutSize; v++) {
                const scaled = ((v - low) / span) * 255;
                lut[v] = scaled < 0 ? 0 : (scaled > 255 ? 255 : scaled);
            }
            for (let i = 0; i < len; i++) {
                const g = lut[rec.data[base + i]];
                const o = i << 2;
                out[o] = g;
                out[o + 1] = g;
                out[o + 2] = g;
            }
        } else {
            const gain = 255 / span;
            for (let i = 0; i < len; i++) {
                let g = (rec.data[base + i] - low) * gain;
                g = g < 0 ? 0 : (g > 255 ? 255 : g);
                const o = i << 2;
                out[o] = g;
                out[o + 1] = g;
                out[o + 2] = g;
            }
        }
        showFrame(rec);
    }

    /**
     * The canvas pixel buffer for a plane of this size (reused).
     * @param {object} rec Slab record (rows, cols).
     * @returns {Uint8ClampedArray} RGBA bytes; alpha already 255.
     */
    function frameFor(rec) {
        const ctx = viewerImg.getContext('2d');
        if (viewerImg.width !== rec.cols || viewerImg.height !== rec.rows) {
            viewerImg.width = rec.cols;
            viewerImg.height = rec.rows;
            state.frame = null;
        }
        // Reuse the pixel buffer across repaints; scrubbing allocates a
        // quarter-megabyte per frame otherwise.
        if (!state.frame) {
            state.frame = ctx.createImageData(rec.cols, rec.rows);
            state.frame.data.fill(255);   // alpha, written once
        }
        return state.frame.data;
    }

    /**
     * Put the frame on the canvas and update the size readout.
     * @param {object} rec Slab record that was painted.
     */
    function showFrame(rec) {
        viewerImg.getContext('2d').putImageData(state.frame, 0, 0);
        viewerImg.style.display = 'block';
        viewerImg.style.transform = '';   // end of a zoom/drag preview
        const shape = state.levels[state.viewLevel].shape_zyx;
        const spec = PLANES[state.plane];
        viewerDims.textContent = rec.cols + ' x ' + rec.rows +
            '  (L' + state.viewLevel + ' /' + rec.step + ' of ' +
            shape[spec.col] + 'x' + shape[spec.row] + ')';
    }

    /**
     * Channels drawn now: the ticked ones in overlay mode, else one.
     * @returns {object[]} Channel records.
     */
    function overlayChannels() {
        if (!state.overlay) { return [null]; }
        return state.channels.filter((c) => !state.overlayOff.has(c.name));
    }

    /**
     * '#RRGGBB' -> [r, g, b].
     * @param {string} hex CSS colour.
     * @returns {number[]} Three bytes.
     */
    function hexRgb(hex) {
        const n = parseInt(String(hex).replace('#', '').slice(0, 6), 16);
        return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
    }

    /**
     * Paint several channels of one plane, added in their dye colours.
     *
     * Each channel keeps its own contrast window (the same percentiles
     * of its own histogram), so a dim dye is as visible as a bright one.
     * @param {object[]} recs Slab records, one per channel (same grid).
     * @param {object[]} chs Channel records, same order.
     * @param {number} index Plane index inside the slabs.
     */
    function paintOverlay(recs, chs, index) {
        const rec0 = recs[0];
        const len = rec0.rows * rec0.cols;
        const out = frameFor(rec0);
        if (!state.acc || state.acc.length !== len * 3) {
            state.acc = new Float32Array(len * 3);
        }
        const acc = state.acc.fill(0);
        recs.forEach((rec, k) => {
            const [low, high] = planeBounds(rec, index);
            const gain = 1 / Math.max(high - low, 1);
            const [r, g, b] = hexRgb(overlayColour(chs, k));
            const base = index * len;
            for (let i = 0; i < len; i++) {
                let t = (rec.data[base + i] - low) * gain;
                if (t <= 0) { continue; }
                t = t > 1 ? 1 : t;
                const a = i * 3;
                acc[a] += t * r;
                acc[a + 1] += t * g;
                acc[a + 2] += t * b;
            }
        });
        for (let i = 0; i < len; i++) {   // the byte array clamps at 255
            const o = i << 2;
            const a = i * 3;
            out[o] = acc[a];
            out[o + 1] = acc[a + 1];
            out[o + 2] = acc[a + 2];
        }
        showFrame(rec0);
    }

    /**
     * Overlay mode of showSlice: fetch the slab of every ticked channel.
     * @param {object[]} chs Channel records to draw.
     */
    function showOverlay(chs) {
        const spec = PLANES[state.plane];
        const pos = Math.floor(
            state.slice / levelRatio(state.viewLevel)[spec.fixed]
        );
        const start = slabStart(pos);
        const draw = (recs) => {
            paintOverlay(recs, chs, Math.min(
                pos - start, ...recs.map((r) => r.n - 1)));
            viewerHint.textContent = HINT + ' · ' +
                'overlay of ' + chs.length + ' channels';
        };
        const cached = chs.map((c) => state.slabs.get(slabKey(c, start)));
        if (cached.every(Boolean)) {
            draw(cached);
            chs.forEach((c) => prefetchNeighbour(c, pos, start));
            return;
        }
        viewerBusy.style.display = 'block';
        viewerHint.textContent = 'Loading ' + chs.length + ' channels…';
        const token = ++state.loadToken;
        Promise.all(chs.map((c) => fetchSlab(c, start)))
            .then((loaded) => {
                if (token !== state.loadToken) { return; }
                draw(loaded);
                chs.forEach((c) => prefetchNeighbour(c, pos, start));
            })
            .catch(() => {
                if (token === state.loadToken) {
                    viewerHint.textContent = 'Could not load planes';
                }
            })
            .finally(() => {
                if (token === state.loadToken) {
                    viewerBusy.style.display = 'none';
                }
            });
    }

    /**
     * Colour of the k-th drawn channel: its dye colour, as in the matrix
     * and the dye-line grid (colors.js), scaled to full brightness so a
     * dark dye colour stays visible on black (same hue).
     * @param {object[]} chs Drawn channel records.
     * @param {number} k Index in chs.
     * @returns {string} CSS colour.
     */
    function overlayColour(chs, k) {
        const rgb = hexRgb(window.seeSpotColor(chs[k].name));
        const top = Math.max(rgb[0], rgb[1], rgb[2], 1);
        return '#' + rgb.map((v) => Math.round(v * 255 / top)
            .toString(16).padStart(2, '0')).join('');
    }

    /** Build the overlay channel ticks; a ticked label shows its colour. */
    function renderOverlayChannels() {
        const drawn = state.channels.filter(
            (c) => !state.overlayOff.has(c.name));
        overlayChs.innerHTML = state.channels.map((c) => {
            const k = drawn.indexOf(c);
            const colour = k < 0 ? '#999' : overlayColour(drawn, k);
            return '<label style="display:flex;align-items:center;gap:3px;' +
                'cursor:pointer;"><input type="checkbox" data-ch="' +
                c.name + '"' + (k < 0 ? '' : ' checked') + '>' +
                '<span style="background:#111;color:' + colour +
                ';font-weight:600;padding:0 3px;border-radius:3px;">' +
                c.name + '</span></label>';
        }).join('');
    }

    /**
     * Show the current slice, fetching its slab only if needed.
     *
     * Everything the viewer does interactively -- scrubbing Z, moving
     * the contrast handles -- is served from the slab already in
     * memory, so it costs a repaint rather than a request.
     */
    function showSlice() {
        if (!state.channels.length || !state.levels.length) { return; }
        // refreshView picks the view level; until it has, state.viewLevel
        // is still 0. A slab at full resolution spans thousands of
        // chunks and never returns, so never paint before it is set.
        if (!state.viewReady) { return; }
        if (state.overlay) {
            const chs = overlayChannels();
            if (chs.length) { showOverlay(chs); return; }
        }
        const ch = state.channels.find(
            (c) => c.name === viewChannel.value) || state.channels[0];
        const spec = PLANES[state.plane];
        const ratio = levelRatio(state.viewLevel);
        const pos = Math.floor(state.slice / ratio[spec.fixed]);
        const start = slabStart(pos);
        const rec = state.slabs.get(slabKey(ch, start));

        if (rec) {
            paint(rec, Math.min(pos - start, rec.n - 1));
            prefetchNeighbour(ch, pos, start);
            preloadVolume(ch);
            return;
        }
        // No sharp slab here yet, but the whole stack may already be
        // held coarsely; showing that beats showing nothing.
        if (state.volume && pos < state.volume.n) {
            paint(state.volume, pos);
            // Sharpen only once the slider settles. Firing per step
            // would launch a slab read for every position crossed, and
            // each one costs hundreds of megabytes server-side.
            clearTimeout(state.sharpenTimer);
            state.sharpenTimer = setTimeout(() => {
                const now = Math.floor(
                    state.slice / levelRatio(state.viewLevel)[spec.fixed]
                );
                const wanted = slabStart(now);
                fetchSlab(ch, wanted)
                    .then((loaded) => {
                        const latest = Math.floor(
                            state.slice /
                            levelRatio(state.viewLevel)[spec.fixed]
                        );
                        if (slabStart(latest) === wanted) {
                            paint(
                                loaded,
                                Math.min(latest - wanted, loaded.n - 1)
                            );
                        }
                    })
                    .catch(() => {});
            }, SHARPEN_IDLE_MS);
            return;
        }
        viewerBusy.style.display = 'block';
        viewerHint.textContent = 'Loading slab…';
        const token = ++state.loadToken;
        fetchSlab(ch, start)
            .then((loaded) => {
                if (token !== state.loadToken) { return; }
                paint(loaded, Math.min(pos - start, loaded.n - 1));
                viewerHint.textContent =
                    HINT + ' · ' + loaded.n +
                    ' planes cached';
                if (autoFit(loaded)) { return; }
                prefetchNeighbour(ch, pos, start);
                preloadVolume(ch);
            })
            .catch(() => {
                if (token === state.loadToken) {
                    viewerHint.textContent = 'Could not load planes';
                }
            })
            .finally(() => {
                if (token === state.loadToken) {
                    viewerBusy.style.display = 'none';
                }
            });
    }

    /**
     * Pull the whole plane stack at low resolution, in the background.
     *
     * The coarse levels are small enough to hold entirely, and once one
     * is in memory every Z is instant with no slab boundaries to cross.
     * Deliberately coarser than a slab: this is the always-available
     * fallback, and a cached slab still wins when there is one.
     *
     * @param {object} ch Channel record.
     */
    function preloadVolume(ch) {
        if (state.zoomed) { return; }   // fine levels: slabs only
        const spec = PLANES[state.plane];
        const lvl = state.levels[state.viewLevel];
        const box = viewBox();
        const planes = lvl.shape_zyx[spec.fixed];
        const step = Math.max(
            1,
            Math.ceil(
                Math.max(box.row1 - box.row0, box.col1 - box.col0) /
                VOLUME_TARGET_PX
            )
        );
        const rows = Math.ceil((box.row1 - box.row0) / step);
        const cols = Math.ceil((box.col1 - box.col0) / step);
        const bytes = planes * rows * cols * 2;
        if (bytes > VOLUME_BUDGET_BYTES) {
            return;   // too deep to hold; slabs remain the only source
        }

        const key = [state.tile, ch.name, state.plane, state.viewLevel,
                     box.row0, box.row1, box.col0, box.col1].join('|');
        if (state.volumeKey === key || state.volumeLoading === key) {
            return;
        }
        state.volumeLoading = key;

        const url = '/api/bleedthrough/slab?zarr_path=' +
            encodeURIComponent(ch.zarr_path) +
            '&plane=' + state.plane +
            '&start=0&count=' + planes +
            '&level=' + state.viewLevel +
            '&target_px=' + VOLUME_TARGET_PX +
            (state.crop
                ? '&crop=' + [state.crop.row0, state.crop.row1,
                              state.crop.col0, state.crop.col1].join(',')
                : '');

        fetch(url)
            .then((r) => {
                if (!r.ok) { throw new Error('volume ' + r.status); }
                const dims = (r.headers.get('X-Slab-Shape') || '')
                    .split(',').map(Number);
                const st = parseInt(r.headers.get('X-Step'), 10) || 1;
                return r.arrayBuffer().then((buf) => ({
                    data: new Uint16Array(buf),
                    n: dims[0], rows: dims[1], cols: dims[2],
                    start: 0, step: st, hist: new Map()
                }));
            })
            .then((rec) => {
                if (state.volumeLoading !== key) { return; }
                state.volume = rec;
                state.volumeKey = key;
                state.volumeLoading = null;
                viewerHint.textContent =
                    HINT + ' · all ' + rec.n +
                    ' planes cached';
            })
            .catch(() => { state.volumeLoading = null; });
    }

    /**
     * Crop to the imaged region once, after the first slab arrives.
     *
     * Only worth a refetch when the margin is actually large; a volume
     * that already fills its bounding box is left alone.
     *
     * @param {object} rec The slab just loaded.
     * @returns {boolean} True when a refetch was started.
     */
    function autoFit(rec) {
        if (state.autoFitDone || state.crop) { return false; }
        state.autoFitDone = true;
        const box = contentBox(rec);
        if (!box) { return false; }
        const view = viewBox();
        const area = (box.row1 - box.row0) * (box.col1 - box.col0);
        const whole = (view.row1 - view.row0) * (view.col1 - view.col0);
        if (area >= whole * AUTOFIT_MIN_GAIN) { return false; }
        state.crop = box;
        state.slabs.clear();
        state.pending.clear();
        state.loadToken += 1;
        showSlice();
        return true;
    }

    /**
     * Set or clear the crop and reload.
     * @param {object|null} box Crop in view-level voxels, or null.
     */
    function setCrop(box) {
        state.crop = box;
        state.slabs.clear();
        state.pending.clear();
        state.loadToken += 1;
        state.frame = null;
        state.volume = null;
        state.volumeKey = null;
        state.volumeLoading = null;
        showSlice();
    }

    /**
     * Warm the next slab when the slider nears the edge of this one.
     * @param {object} ch Channel record.
     * @param {number} pos Current plane index at the view level.
     * @param {number} start First index of the current slab.
     */
    function prefetchNeighbour(ch, pos, start) {
        const spec = PLANES[state.plane];
        const extent = state.levels[state.viewLevel].shape_zyx[spec.fixed];
        const within = pos - start;
        let next = null;
        if (within > state.slabDepth - PREFETCH_EDGE) {
            next = start + state.slabDepth;
        } else if (within < PREFETCH_EDGE && start > 0) {
            next = start - state.slabDepth;
        }
        if (next === null || next < 0 || next >= extent) { return; }
        if (state.slabs.has(slabKey(ch, next))) { return; }
        fetchSlab(ch, next).catch(() => {});
    }

    /**
     * Re-pick the view level, drop cached slabs and repaint.
     *
     * Called whenever the cached planes stop being the right ones: a
     * different plane orientation, level or channel.
     */
    function refreshView() {
        if (!state.levels.length || state.viewDeferred) { return; }
        state.viewLevel = chooseLevel(state.plane);
        state.crop = null;
        setSlabDepth();
        state.zoomed = false;
        state.slabs.clear();
        state.pending.clear();
        state.loadToken += 1;
        state.viewReady = true;
        // A new plane or level means a new content box.
        state.crop = null;
        state.autoFitDone = false;
        state.frame = null;
        state.volume = null;
        state.volumeKey = null;
        state.volumeLoading = null;
        setZoomToggle('fit');
        showSlice();
    }

    /**
     * Planes per slab at the view level. Slabs are cheapest inside one
     * row of chunks, so prefer the chunk depth along the fixed axis and
     * cap it for payload.
     */
    function setSlabDepth() {
        const spec = PLANES[state.plane];
        const lvl = state.levels[state.viewLevel];
        const chunk = (lvl.chunks_zyx && lvl.chunks_zyx[spec.fixed]) || 0;
        const box = state.crop || { row0: 0, row1: lvl.shape_zyx[spec.row],
            col0: 0, col1: lvl.shape_zyx[spec.col] };
        const side = Math.max(box.row1 - box.row0, box.col1 - box.col0);
        const px = side / Math.max(1, Math.ceil(side / VIEW_MAX_PX));
        const byBudget = Math.floor(SLAB_BUDGET_BYTES / (px * px * 2));
        state.slabDepth = Math.max(1, Math.min(
            chunk || DEFAULT_SLAB_DEPTH, DEFAULT_SLAB_DEPTH,
            Math.max(8, byBudget)));
    }

    /**
     * The shown window in level-0 voxels (rows and columns of the plane).
     * @returns {object} ``{r0, r1, c0, c1}``.
     */
    function viewBoxL0() {
        const spec = PLANES[state.plane];
        const box = viewBox();
        const ratio = levelRatio(state.viewLevel);
        return { r0: box.row0 * ratio[spec.row], r1: box.row1 * ratio[spec.row],
            c0: box.col0 * ratio[spec.col], c1: box.col1 * ratio[spec.col] };
    }

    /**
     * Show a window of the plane (level-0 voxels), read at the coarsest
     * level that still gives ZOOM_TARGET_PX pixels across it. A window
     * that covers the whole plane goes back to the fitted view.
     * @param {object} b ``{r0, r1, c0, c1}`` in level-0 voxels.
     */
    function showWindow(b) {
        const spec = PLANES[state.plane];
        const rows = state.shape0[spec.row];
        const cols = state.shape0[spec.col];
        const h = Math.min(rows, Math.max(ZOOM_MIN_VOX, b.r1 - b.r0));
        const w = Math.min(cols, Math.max(ZOOM_MIN_VOX, b.c1 - b.c0));
        if (h >= rows * 0.98 && w >= cols * 0.98) {
            refreshView();   // zoomed all the way out: fit again
            return;
        }
        const r0 = Math.min(Math.max(0, b.r0), rows - h);
        const c0 = Math.min(Math.max(0, b.c0), cols - w);
        let level = 0;
        for (let i = state.levels.length - 1; i >= 0; i--) {
            const ratio = levelRatio(i);
            if (Math.max(h / ratio[spec.row], w / ratio[spec.col]) >=
                    ZOOM_TARGET_PX) {
                level = i;
                break;
            }
        }
        const ratio = levelRatio(level);
        state.viewLevel = level;
        state.zoomed = true;
        state.autoFitDone = true;
        setZoomToggle('');
        state.crop = {
            row0: Math.floor(r0 / ratio[spec.row]),
            row1: Math.ceil((r0 + h) / ratio[spec.row]),
            col0: Math.floor(c0 / ratio[spec.col]),
            col1: Math.ceil((c0 + w) / ratio[spec.col])
        };
        setSlabDepth();
        setCrop(state.crop);
    }

    // Zoom (wheel, about the cursor) and move (drag, when zoomed in).
    // The canvas is scaled/moved with CSS at once as a preview; the
    // sharp window is fetched when the gesture settles.
    const gesture = { wheel: null, timer: null, drag: null };

    viewerWrap.addEventListener('wheel', function (event) {
        if (!state.shape0 || !viewerImg.clientWidth) { return; }
        event.preventDefault();
        if (!gesture.wheel) {
            const rect = viewerImg.getBoundingClientRect();
            const fr = (event.clientY - rect.top) / rect.height;
            const fc = (event.clientX - rect.left) / rect.width;
            if (fr < 0 || fr > 1 || fc < 0 || fc > 1) { return; }
            gesture.wheel = { fr: fr, fc: fc, f: 1, box: viewBoxL0() };
            viewerImg.style.transformOrigin = (fc * 100) + '% ' +
                (fr * 100) + '%';
        }
        const g = gesture.wheel;
        g.f *= event.deltaY < 0 ? ZOOM_STEP : 1 / ZOOM_STEP;
        viewerImg.style.transform = 'scale(' + g.f + ')';
        clearTimeout(gesture.timer);
        gesture.timer = setTimeout(() => {
            gesture.wheel = null;
            const b = g.box;
            const h = (b.r1 - b.r0) / g.f;
            const w = (b.c1 - b.c0) / g.f;
            const pr = b.r0 + g.fr * (b.r1 - b.r0);
            const pc = b.c0 + g.fc * (b.c1 - b.c0);
            showWindow({ r0: pr - g.fr * h, r1: pr - g.fr * h + h,
                c0: pc - g.fc * w, c1: pc - g.fc * w + w });
        }, ZOOM_IDLE_MS);
    }, { passive: false });

    viewerImg.addEventListener('mousedown', function (event) {
        if (event.button !== 0 || !state.zoomed) { return; }
        event.preventDefault();
        gesture.drag = { x: event.clientX, y: event.clientY, moved: false,
            rect: viewerImg.getBoundingClientRect(), box: viewBoxL0() };
    });
    window.addEventListener('mousemove', function (event) {
        const d = gesture.drag;
        if (!d) { return; }
        const dx = event.clientX - d.x;
        const dy = event.clientY - d.y;
        if (!d.moved && Math.hypot(dx, dy) < DRAG_PX) { return; }
        d.moved = true;
        viewerImg.style.cursor = 'grabbing';
        viewerImg.style.transformOrigin = '50% 50%';
        viewerImg.style.transform = 'translate(' + dx + 'px,' + dy + 'px)';
    });
    window.addEventListener('mouseup', function (event) {
        const d = gesture.drag;
        gesture.drag = null;
        if (!d || !d.moved) { return; }
        viewerImg.style.cursor = '';
        const b = d.box;
        const sr = (event.clientY - d.y) / d.rect.height * (b.r1 - b.r0);
        const sc = (event.clientX - d.x) / d.rect.width * (b.c1 - b.c0);
        showWindow({ r0: b.r0 - sr, r1: b.r1 - sr, c0: b.c0 - sc,
            c1: b.c1 - sc });
    });

    /* ---------------- detect ---------------- */

    /**
     * Load one volume's channels and pyramid into the viewer.
     * @param {object} data /detect or /tile-info payload.
     * @param {boolean} keepView Keep the shown channel (switching tiles
     *     of one dataset).
     * @param {boolean} defer Set up the channels and levels but read no
     *     slab (the page opens a tile later).
     */
    function applyVolume(data, keepView, defer) {
        const shown = keepView ? viewChannel.value : '';
        state.channels = data.channels;
        state.levels = data.levels;
        state.shape0 = data.shape_zyx;
        state.slice = Math.floor(data.shape_zyx[0] / 2);
        viewChannel.innerHTML = data.channels
            .map((c) => '<option>' + c.name + '</option>').join('');
        renderOverlayChannels();
        if (shown && data.channels.some((c) => c.name === shown)) {
            viewChannel.value = shown;
        } else if (data.channels.length > 1) {
            viewChannel.selectedIndex = 1;
        }
        const tag = el('bt-tile-tag');
        tag.style.display = state.mode === 'tiles' && !defer ? '' : 'none';
        tag.textContent = state.mode === 'tiles'
            ? 'tile ' + tileShort(state.tile) : '';
        // The new slider fires 'update' on creation; with the view still
        // marked ready that fetched a slab that refreshView then dropped
        // and fetched again (every tile open read its slab twice).
        state.viewReady = false;
        state.viewDeferred = !!defer;
        buildSliceSlider();
        if (defer) {
            viewerHint.textContent = 'The tile opens when the result is drawn';
            return;
        }
        refreshView();
    }

    /**
     * Short label of a tile name: "X4 Y5" (Z added when not 0).
     * @param {string} name e.g. "Tile_X_0004_Y_0005_Z_0000".
     * @returns {string} Label.
     */
    function tileShort(name) {
        const m = /X_(\d+)_Y_(\d+)_Z_(\d+)/i.exec(name || '');
        if (!m) { return name || ''; }
        const z = parseInt(m[3], 10);
        return 'X' + parseInt(m[1], 10) + ' Y' + parseInt(m[2], 10) +
            (z ? ' Z' + z : '');
    }

    /** Draw the raw-tile mosaic (tiles placed by their X/Y index). */
    function renderMosaic() {
        const box = el('bt-tiles-grid');
        if (state.mode !== 'tiles' || !state.tileGrid) {
            box.innerHTML = '';
            return;
        }
        const show = el('bt-tiles-show').checked;
        box.style.display = show ? 'grid' : 'none';
        const nx = state.tileGrid.nx;
        const cell = Math.max(28, Math.min(72, Math.floor(760 / nx)));
        box.style.gridTemplateColumns = 'repeat(' + nx + ', ' + cell + 'px)';
        const ch = viewChannel.value;
        // One atlas PNG for all tiles (coarsest level, middle z), cut
        // into cells with background offsets: one request, not one per
        // tile.
        const atlas = '/api/bleedthrough/tile-thumbs?base_path=' +
            encodeURIComponent(state.basePath) + '&channel=' +
            encodeURIComponent(ch);
        const wanted = state.tiles.map((t) => t.name + '|' + ch).join(',');
        if (box.dataset.key !== wanted) {
            // (Re)build the cells; thumbnails only when channel/tiles change.
            box.dataset.key = wanted;
            box.innerHTML = '';
            state.tiles.forEach((tile) => {
                const node = document.createElement('div');
                node.className = 'bt-tile';
                node.dataset.tile = tile.name;
                node.style.cssText = 'position:relative;cursor:pointer;' +
                    'width:' + cell + 'px;height:' + cell + 'px;' +
                    'background:#111;grid-column:' + (tile.x + 1) +
                    ';grid-row:' + (tile.y + 1) + ';';
                node.title = tile.name;
                if (tile.channels[ch]) {
                    node.style.backgroundImage = 'url("' + atlas + '")';
                    node.style.backgroundSize = (nx * cell) + 'px ' +
                        (state.tileGrid.ny * cell) + 'px';
                    node.style.backgroundPosition = (-tile.x * cell) +
                        'px ' + (-tile.y * cell) + 'px';
                }
                node.addEventListener('click', () => selectTile(tile.name));
                box.appendChild(node);
            });
        }
        box.querySelectorAll('.bt-tile').forEach((node) => {
            const name = node.dataset.tile;
            const on = name === state.tile && !state.viewDeferred;
            const marked = state.markedTiles.has(name);
            node.style.outline = on ? '3px solid #2196F3'
                : (marked ? '2px solid #FF9800' : 'none');
            node.style.outlineOffset = '-2px';
        });
        el('bt-tiles-note').innerHTML = 'click a tile to open it' +
            ' &middot; <span style="color:#2196F3;">&#9632;</span> open' +
            (state.markedTiles.size ? ' &middot; <span style="color:' +
                '#FF9800;">&#9632;</span> evidence tiles of the loaded ' +
                'result' : '') + ' &middot; raw tiles: no channel registration';
    }

    /**
     * Open one raw tile in the viewer (keeps the shown channel).
     * @param {string} name Tile name.
     */
    function selectTile(name) {
        if (state.mode !== 'tiles' || !name) { return; }
        if (name === state.tile && state.levels.length) {
            if (state.viewDeferred) {   // detected, never shown: show now
                state.viewDeferred = false;
                refreshView();
            }
            renderMosaic();
            return;
        }
        detectStatus.textContent = 'opening ' + tileShort(name) + '…';
        fetch('/api/bleedthrough/tile-info?base_path=' +
            encodeURIComponent(state.basePath) + '&tile=' +
            encodeURIComponent(name))
            .then((r) => r.json().then((d) => ({ ok: r.ok, d })))
            .then(({ ok, d }) => {
                if (!ok) { throw new Error(d.error || 'tile failed'); }
                state.tile = name;
                state.viewDeferred = false;
                applyVolume(d, true);
                detectStatus.textContent = 'tile ' + tileShort(name) +
                    ' · ' + d.shape_zyx.join(' x ');
                renderMosaic();
            })
            .catch((e) => toast('Tile failed: ' + e.message, 'error'));
    }

    /**
     * Wait for the tile map image (one atlas PNG) of the view channel.
     * @returns {Promise<void>} Resolves on load or error (never rejects).
     */
    function atlasLoaded() {
        if (state.mode !== 'tiles' || !el('bt-tiles-show').checked) {
            return Promise.resolve();
        }
        return new Promise((resolve) => {
            const img = new Image();
            img.onload = img.onerror = () => resolve();
            img.src = '/api/bleedthrough/tile-thumbs?base_path=' +
                encodeURIComponent(state.basePath) + '&channel=' +
                encodeURIComponent(viewChannel.value);
        });
    }

    /**
     * Detect the raw tiles (or a fused volume) at a path and show them.
     * @param {string} path Base path (a result's ``input``).
     * @param {object} [opts] ``{defer: true}``: in tile mode, read no slab
     *     until a tile is opened (see seeSpotBleedthroughShowTile).
     * @returns {Promise<void>} Resolves when the volume is shown and, in
     *     tile mode, the tile map image is loaded (never rejects).
     */
    function detect(path, opts) {
        const basePath = (path || '').trim();
        if (!basePath) { return Promise.resolve(); }
        detectStatus.textContent = 'Detecting channels…';
        return fetch('/api/bleedthrough/detect', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ base_path: basePath })
        })
            .then((response) => response.json().then((data) => ({
                ok: response.ok, data
            })))
            .then(({ ok, data }) => {
                if (!ok) {
                    detectStatus.textContent = data.error || 'Detection failed';
                    toast(data.error || 'Detection failed', 'error');
                    return;
                }
                const tiles = data.mode === 'tiles';
                // A repeated detect of the same folder keeps the open tile.
                const keep = tiles && basePath === state.basePath &&
                    state.tile && state.tile !== data.tile &&
                    data.tiles.some((t) => t.name === state.tile)
                    ? state.tile : '';
                state.basePath = basePath;
                state.mode = tiles ? 'tiles' : 'fused';
                state.tiles = tiles ? data.tiles : [];
                state.tileGrid = tiles ? data.grid : null;
                state.tile = tiles ? data.tile : '';
                applyVolume(data, false,
                    tiles && !keep && !!(opts || {}).defer);
                detectStatus.innerHTML = tiles
                    ? data.tiles.length + ' raw tiles (' + data.grid.nx +
                      ' &times; ' + data.grid.ny + ') &middot; ' +
                      data.channels.length + ' channels &middot; ' +
                      'tile ' + data.shape_zyx.join(' x ') +
                      (data.incomplete && data.incomplete.length
                          ? ' &middot; ' + data.incomplete.length +
                            ' incomplete skipped' : '')
                    : data.channels.length + ' channels &middot; ' +
                      data.shape_zyx.join(' x ') + ' &middot; ' +
                      data.levels.length + ' levels';
                el('bt-tiles').style.display = tiles ? 'block' : 'none';
                renderMosaic();
                if (keep) { selectTile(keep); }
                return atlasLoaded();
            })
            .catch((error) => {
                detectStatus.textContent = 'Detection failed';
                toast('Detection failed: ' + error.message, 'error');
            });
    }

    el('bt-tiles-show').addEventListener('change', renderMosaic);
    viewChannel.addEventListener('change', renderMosaic);

    /* ---------------- wiring ---------------- */

    document.querySelectorAll('#bt-viewer-bar .bt-toggle[data-plane]').forEach((node) => {
        node.addEventListener('click', function () {
            document.querySelectorAll('#bt-viewer-bar .bt-toggle[data-plane]')
                .forEach((n) => n.classList.remove('active'));
            this.classList.add('active');
            state.plane = this.dataset.plane;
            state.slice = Math.floor(
                state.shape0[PLANES[state.plane].fixed] / 2);
            buildSliceSlider();
            refreshView();
        });
    });

    // Contrast window. Percentiles rather than raw counts so one
    // setting behaves sensibly across channels with very different
    // brightness. Non-linear range: almost all the useful adjustment
    // lives in the top couple of percent, where the signal tail is.
    noUiSlider.create(contrastSlider, {
        start: state.contrast,
        connect: true,
        behaviour: 'drag',
        range: { min: 0, '70%': 95, max: 100 },
        format: {
            to: (v) => Math.round(v * 10) / 10,
            from: (v) => Number(v)
        }
    });
    sliderLabel();
    contrastSlider.noUiSlider.on('update', sliderLabel);
    // Windowing is local now, so follow the handle continuously.
    contrastSlider.noUiSlider.on('update', function (values) {
        state.contrast = [parseFloat(values[0]), parseFloat(values[1])];
        showSlice();
    });
    contrastReset.addEventListener('click', function () {
        contrastSlider.noUiSlider.set([0.5, 99.5]);
    });

    /**
     * Reflect the active zoom mode in the Fit/Full toggle.
     * @param {string} mode Either 'fit' or 'full'.
     */
    function setZoomToggle(mode) {
        document.querySelectorAll('[data-zoom]').forEach((node) => {
            node.classList.toggle('active', node.dataset.zoom === mode);
        });
    }

    document.querySelectorAll('[data-zoom]').forEach((node) => {
        node.addEventListener('click', function () {
            const full = this.dataset.zoom === 'full';
            refreshView();   // back to the overview level, no crop
            if (full) {
                state.autoFitDone = true;   // do not re-crop behind them
            }
            setZoomToggle(this.dataset.zoom);
        });
    });

    /** Write the current contrast window into its readout. */
    function sliderLabel() {
        const v = contrastSlider.noUiSlider.get();
        contrastVal.textContent = v[0] + '–' + v[1] + '%';
    }

    viewChannel.addEventListener('change', refreshView);
    overlayToggle.addEventListener('change', function () {
        state.overlay = this.checked;
        viewChannel.disabled = this.checked;
        overlayChs.style.display = this.checked ? 'inline-flex' : 'none';
        // Added channels: each background must start at black, or five
        // mid-grey backgrounds sum to a haze. The single view gets its
        // own window back.
        if (this.checked) {
            state.singleContrast = state.contrast.slice();
            contrastSlider.noUiSlider.set(OVERLAY_CONTRAST);
        } else {
            contrastSlider.noUiSlider.set(state.singleContrast || [0.5, 99.5]);
            viewerHint.textContent = HINT;
        }
        showSlice();
    });
    overlayChs.addEventListener('change', function (ev) {
        const ch = ev.target.getAttribute('data-ch');
        if (!ch) { return; }
        if (ev.target.checked) {
            state.overlayOff.delete(ch);
        } else {
            state.overlayOff.add(ch);
        }
        renderOverlayChannels();
        showSlice();
    });
});
