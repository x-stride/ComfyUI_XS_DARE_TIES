/**
 * DARE TIES Profile: hidden bezier STRING + interactive curve, 21-bar preview, disk CRUD via REST.
 */
import { app } from "../../scripts/app.js";

const INLINE = "<inline>";
const DEFAULT_BEZIER = [
    { x: 0, y: 1 },
    { x: 0.5, y: 1 },
    { x: 1, y: 1 },
];
const N_BARS = 21;
const Y_MIN = -0.5;
const Y_MAX = 1.5;
const COLORS = { in: "#2e86ff", mid: "#f39c12", out: "#27ae60" };

function sampleY21(pts) {
    const y0 = pts[0].y;
    const y1 = pts[1].y;
    const y2 = pts[2].y;
    const out = [];
    for (let i = 0; i < N_BARS; i++) {
        const t = i / 20;
        const mt = 1 - t;
        out.push(mt * mt * y0 + 2 * mt * t * y1 + t * t * y2);
    }
    return out;
}

function parseBezier(s) {
    try {
        const p = JSON.parse(s);
        if (Array.isArray(p) && p.length === 3) {
            return p.map((pt) => ({ x: +pt.x, y: +pt.y }));
        }
    } catch (_) {}
    return JSON.parse(JSON.stringify(DEFAULT_BEZIER));
}

async function fetchList() {
    const r = await fetch("/dare_ties_profiles/list");
    if (!r.ok) throw new Error(await r.text());
    const j = await r.json();
    const items = Array.isArray(j.profiles) ? j.profiles : [];
    return items.map((it) => ({
        name: String(it.name || ""),
        display_name: String(it.display_name || ""),
        description: String(it.description || ""),
    }));
}

function sectionColor(i) {
    if (i < 9) return COLORS.in;
    if (i < 12) return COLORS.mid;
    return COLORS.out;
}

app.registerExtension({
    name: "ComfyUI_XS_DARE_TIES.profile",

    nodeCreated(node) {
        const wName = node.widgets?.find((w) => w.name === "profile_name");
        const wBezier = node.widgets?.find((w) => w.name === "bezier");
        if (!wName || !wBezier || node.__dareProfileUi) return;
        node.__dareProfileUi = true;

        const hideStringWidget = (w) => {
            w.origType = w.type;
            w.origComputeSize = w.computeSize;
            w.type = "converted-widget";
            w.hidden = true;
            w.computeSize = () => [0, -4];
            w.draw = () => {};
            w.serializeValue = () => w.value;
            const el = w.element || w.inputEl || w.textarea || w.dom || w.html || null;
            if (el && el.style) {
                el.style.display = "none";
                el.style.visibility = "hidden";
                el.style.pointerEvents = "none";
                el.style.height = "0px";
                el.style.width = "0px";
                el.style.position = "absolute";
                el.style.left = "-99999px";
                el.style.top = "-99999px";
            }
        };
        hideStringWidget(wBezier);

        const wrap = document.createElement("div");
        wrap.style.cssText =
            "display:flex;flex-direction:column;gap:6px;width:100%;max-width:248px;min-height:260px;font-family:sans-serif;font-size:11px;color:#ccc;padding-bottom:4px;box-sizing:border-box;";

        const curveCanvas = document.createElement("canvas");
        curveCanvas.width = 240;
        curveCanvas.height = 140;
        curveCanvas.style.cssText =
            "display:block;background:#2a2a2a;border-radius:4px;width:100%;cursor:crosshair;";

        const barCanvas = document.createElement("canvas");
        barCanvas.width = 240;
        barCanvas.height = 48;
        barCanvas.style.cssText = "display:block;background:#1e1e2e;border-radius:4px;width:100%;";

        const descTitle = document.createElement("div");
        descTitle.style.cssText = "font-weight:600;color:#e6e6e6;font-size:11px;line-height:1.2;min-height:13px;";
        const descBody = document.createElement("div");
        descBody.style.cssText = "color:#aaa;font-size:10px;line-height:1.3;min-height:13px;white-space:normal;";
        const descBox = document.createElement("div");
        descBox.style.cssText = "display:flex;flex-direction:column;gap:2px;padding:2px 4px;";
        descBox.appendChild(descTitle);
        descBox.appendChild(descBody);

        const btns = document.createElement("div");
        btns.style.cssText = "display:flex;flex-wrap:wrap;gap:4px;";
        ["Refresh", "Save", "Save As", "Delete"].forEach((label) => {
            const b = document.createElement("button");
            b.textContent = label;
            b.style.cssText = "padding:2px 8px;font-size:11px;cursor:pointer;";
            b.dataset.action = label;
            btns.appendChild(b);
        });

        wrap.appendChild(curveCanvas);
        wrap.appendChild(barCanvas);
        wrap.appendChild(descBox);
        wrap.appendChild(btns);

        const R = 6;
        const W = curveCanvas.width;
        const H = curveCanvas.height;
        let pts = parseBezier(wBezier.value);
        let dragIdx = -1;

        const commitBezier = (switchToInline) => {
            const json = JSON.stringify(pts);
            wBezier.value = json;
            if (switchToInline && wName.value !== INLINE) {
                wName.value = INLINE;
            }
            if (wBezier.callback) {
                wBezier.callback(json);
            }
            if (switchToInline && wName.callback) {
                wName.callback(INLINE);
            }
            node.setDirtyCanvas(true, true);
        };

        const yToScreen = (yval) => {
            const t = (Y_MAX - yval) / (Y_MAX - Y_MIN);
            return t * (H - 2 * R) + R;
        };
        const screenToY = (sy01) => {
            return Y_MAX - sy01 * (Y_MAX - Y_MIN);
        };

        const drawCurve = () => {
            const ctx = curveCanvas.getContext("2d");
            ctx.fillStyle = "#2a2a2a";
            ctx.fillRect(0, 0, W, H);
            ctx.strokeStyle = "#444";
            ctx.strokeRect(0.5, 0.5, W - 1, H - 1);

            const drawHLine = (yval, color, dashed) => {
                ctx.strokeStyle = color;
                ctx.lineWidth = 1;
                ctx.setLineDash(dashed ? [3, 3] : []);
                ctx.beginPath();
                const sy = yToScreen(yval);
                ctx.moveTo(0, sy);
                ctx.lineTo(W, sy);
                ctx.stroke();
                ctx.setLineDash([]);
                ctx.fillStyle = color;
                ctx.font = "9px sans-serif";
                ctx.fillText(yval.toFixed(1), 2, sy - 2);
            };
            drawHLine(1.0, "rgba(255,255,255,0.35)", false);
            drawHLine(0.0, "rgba(255,255,255,0.35)", false);
            drawHLine(0.5, "rgba(255,255,255,0.15)", true);

            ctx.fillStyle = "rgba(255,255,255,0.4)";
            ctx.font = "9px sans-serif";
            ctx.fillText("IN", 4, H - 3);
            ctx.fillText("MID", W / 2 - 8, H - 3);
            ctx.fillText("OUT", W - 22, H - 3);

            const toS = (p) => [p.x * (W - 2 * R) + R, yToScreen(p.y)];
            ctx.beginPath();
            const [x0, y0] = toS(pts[0]);
            ctx.moveTo(x0, y0);
            const [x1, y1] = toS(pts[1]);
            const [x2, y2] = toS(pts[2]);
            ctx.quadraticCurveTo(x1, y1, x2, y2);
            ctx.strokeStyle = "#7cf";
            ctx.lineWidth = 2;
            ctx.stroke();
            ctx.fillStyle = "#7cf";
            for (let i = 0; i < 3; i++) {
                const [sx, sy] = toS(pts[i]);
                ctx.beginPath();
                ctx.arc(sx, sy, R, 0, Math.PI * 2);
                ctx.fill();
            }
        };

        const drawBars = () => {
            const vals = sampleY21(pts);
            const ctx = barCanvas.getContext("2d");
            const bcW = barCanvas.width;
            const bcH = barCanvas.height;
            ctx.fillStyle = "#1e1e2e";
            ctx.fillRect(0, 0, bcW, bcH);

            const bw = bcW / N_BARS;
            const padTop = 4;
            const padBot = 4;
            const usableH = bcH - padTop - padBot;
            const yToBar = (yval) => padTop + ((Y_MAX - yval) / (Y_MAX - Y_MIN)) * usableH;
            const baselineY = yToBar(0);
            const oneY = yToBar(1);

            ctx.strokeStyle = "rgba(255,255,255,0.25)";
            ctx.lineWidth = 1;
            ctx.beginPath();
            ctx.moveTo(0, baselineY);
            ctx.lineTo(bcW, baselineY);
            ctx.stroke();
            ctx.strokeStyle = "rgba(255,255,255,0.12)";
            ctx.beginPath();
            ctx.moveTo(0, oneY);
            ctx.lineTo(bcW, oneY);
            ctx.stroke();

            for (let i = 0; i < N_BARS; i++) {
                const v = Math.max(Y_MIN, Math.min(Y_MAX, vals[i]));
                const barTop = Math.min(baselineY, yToBar(v));
                const barH = Math.max(1, Math.abs(yToBar(v) - baselineY));
                ctx.fillStyle = sectionColor(i);
                ctx.fillRect(i * bw + 1, barTop, Math.max(bw - 2, 1), barH);
            }
        };

        const redraw = () => {
            drawCurve();
            drawBars();
        };

        const toNorm = (cx, cy) => {
            const rect = curveCanvas.getBoundingClientRect();
            const sx = (cx - rect.left) / rect.width;
            const sy01 = (cy - rect.top) / rect.height;
            const yRaw = screenToY(Math.max(0, Math.min(1, sy01)));
            return {
                x: Math.max(0, Math.min(1, sx)),
                y: Math.max(Y_MIN, Math.min(Y_MAX, yRaw)),
            };
        };

        curveCanvas.addEventListener("mousedown", (e) => {
            const rect = curveCanvas.getBoundingClientRect();
            const mx = ((e.clientX - rect.left) / rect.width) * W;
            const my = ((e.clientY - rect.top) / rect.height) * H;
            const toS = (p) => [p.x * (W - 2 * R) + R, yToScreen(p.y)];
            dragIdx = -1;
            let best = R * 3;
            for (let i = 0; i < 3; i++) {
                const [sx, sy] = toS(pts[i]);
                const d = Math.hypot(mx - sx, my - sy);
                if (d < best) {
                    best = d;
                    dragIdx = i;
                }
            }
        });
        curveCanvas.addEventListener("mousemove", (e) => {
            if (dragIdx < 0) return;
            pts[dragIdx] = toNorm(e.clientX, e.clientY);
            redraw();
            commitBezier(true);
        });
        curveCanvas.addEventListener("mouseup", () => {
            dragIdx = -1;
        });
        curveCanvas.addEventListener("mouseleave", () => {
            dragIdx = -1;
        });

        const metaByName = new Map();

        const updateDescFromMeta = (name) => {
            if (!name || name === INLINE) {
                descTitle.textContent = "<inline>";
                descBody.textContent = "Curve from this node only; not persisted until you Save.";
                return;
            }
            const m = metaByName.get(name);
            descTitle.textContent = m?.display_name || name;
            descBody.textContent = m?.description || "(no description)";
        };

        const refreshCombo = async () => {
            try {
                const items = await fetchList();
                metaByName.clear();
                for (const it of items) metaByName.set(it.name, it);
                wName.options.values = [INLINE, ...items.map((it) => it.name)];
                updateDescFromMeta(wName.value);
                node.setDirtyCanvas(true, true);
            } catch (err) {
                console.error("[DARE TIES Profile] list failed", err);
            }
        };

        const loadNamedProfile = async (name) => {
            if (!name || name === INLINE) {
                updateDescFromMeta(name);
                return;
            }
            try {
                const r = await fetch("/dare_ties_profiles/get/" + encodeURIComponent(name));
                if (!r.ok) throw new Error(await r.text());
                const j = await r.json();
                pts = j.bezier;
                metaByName.set(name, {
                    name,
                    display_name: j.display_name || "",
                    description: j.description || "",
                });
                updateDescFromMeta(name);
                redraw();
                wBezier.value = JSON.stringify(pts);
                if (wBezier.callback) wBezier.callback(wBezier.value);
                node.setDirtyCanvas(true, true);
            } catch (err) {
                console.error("[DARE TIES Profile] get failed", err);
            }
        };

        const prevNameCb = wName.callback;
        wName.callback = function (v) {
            loadNamedProfile(v);
            if (prevNameCb) prevNameCb.apply(this, arguments);
        };

        const saveProfile = async (name, opts = {}) => {
            const existing = metaByName.get(name);
            const dn =
                opts.display_name !== undefined
                    ? opts.display_name
                    : window.prompt(
                          "Display name (human-readable, e.g. 'Preserve base style'):",
                          existing?.display_name || "",
                      );
            if (dn === null) return false;
            const desc =
                opts.description !== undefined
                    ? opts.description
                    : window.prompt(
                          "Description (what does this profile do?):",
                          existing?.description || "",
                      );
            if (desc === null) return false;
            try {
                const r = await fetch("/dare_ties_profiles/save", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({
                        name,
                        bezier: pts,
                        display_name: dn || "",
                        description: desc || "",
                    }),
                });
                if (!r.ok) throw new Error(await r.text());
                metaByName.set(name, { name, display_name: dn || "", description: desc || "" });
                await refreshCombo();
                wName.value = name;
                if (wName.callback) wName.callback(name);
                node.setDirtyCanvas(true, true);
                return true;
            } catch (err) {
                console.error("[DARE TIES Profile] save failed", err);
                return false;
            }
        };

        btns.addEventListener("click", async (e) => {
            const act = e.target?.dataset?.action;
            if (!act) return;
            if (act === "Refresh") await refreshCombo();
            if (act === "Save") {
                let name = wName.value;
                if (name === INLINE) name = window.prompt("Profile name (letters, digits, _ -):");
                if (!name || name === INLINE) return;
                await saveProfile(name);
            }
            if (act === "Save As") {
                const name = window.prompt("New profile name (letters, digits, _ -):");
                if (!name) return;
                await saveProfile(name);
            }
            if (act === "Delete") {
                const name = wName.value;
                if (!name || name === INLINE) return;
                if (!window.confirm("Delete profile '" + name + "'?")) return;
                try {
                    const r = await fetch("/dare_ties_profiles/" + encodeURIComponent(name), {
                        method: "DELETE",
                    });
                    if (!r.ok) throw new Error(await r.text());
                    await refreshCombo();
                    wName.value = INLINE;
                    if (wName.callback) wName.callback(INLINE);
                    node.setDirtyCanvas(true, true);
                } catch (err) {
                    console.error("[DARE TIES Profile] delete failed", err);
                }
            }
        });

        node.addDOMWidget("dare_profile_ui", "div", wrap, {
            serialize: false,
            getMinHeight: () => 260,
        });

        redraw();
        setTimeout(() => {
            refreshCombo().then(() => {
                if (wName.value && wName.value !== INLINE) loadNamedProfile(wName.value);
            });
        }, 0);
    },
});
