function render({ model, el }) {
  const wrap = document.createElement("div");
  wrap.style.cssText = "display:flex;flex-direction:column;gap:8px;font:13px sans-serif";
  const row = document.createElement("div");
  row.style.cssText = "display:flex;gap:12px;flex-wrap:wrap";
  const status = document.createElement("div");
  const buttons = document.createElement("div");
  buttons.style.cssText = "display:flex;gap:8px";
  const buttonStyle =
    "padding:4px 10px;border:1px solid #999;border-radius:6px;background:#f6f6f6;cursor:pointer";
  const undo = document.createElement("button");
  undo.style.cssText = buttonStyle;
  undo.textContent = "Undo last pair";
  const clear = document.createElement("button");
  clear.style.cssText = buttonStyle;
  clear.textContent = "Clear added pairs";
  buttons.append(undo, clear);

  const canvases = ["a", "b"].map((side) => {
    const c = document.createElement("canvas");
    c.style.cssText = "max-width:min(45vw,450px);height:auto;cursor:crosshair;border:1px solid #888";
    c.dataset.side = side;
    row.append(c);
    return c;
  });
  const images = [new Image(), new Image()];
  let pending = null; // [x, y] clicked in A, waiting for B

  function drawPoint(ctx, x, y, label, colour) {
    ctx.beginPath();
    ctx.arc(x, y, 4, 0, 2 * Math.PI);
    ctx.fillStyle = colour;
    ctx.fill();
    ctx.lineWidth = 1;
    ctx.strokeStyle = "black";
    ctx.stroke();
    ctx.font = "bold 12px sans-serif";
    ctx.lineWidth = 3;
    ctx.strokeText(label, x + 6, y - 5);
    ctx.fillText(label, x + 6, y - 5);
  }

  function redraw() {
    const fixed = model.get("fixed");
    const added = model.get("added");
    canvases.forEach((c, i) => {
      const img = images[i];
      if (!img.complete || !img.naturalWidth) return;
      c.width = img.naturalWidth;
      c.height = img.naturalHeight;
      const ctx = c.getContext("2d");
      ctx.drawImage(img, 0, 0);
      fixed.forEach((p, k) => drawPoint(ctx, p[2 * i], p[2 * i + 1], String(k), "white"));
      added.forEach((p, k) =>
        drawPoint(ctx, p[2 * i], p[2 * i + 1], String(fixed.length + k), "orange"));
      if (pending && i === 0) drawPoint(ctx, pending[0], pending[1], "?", "deepskyblue");
    });
    const n = fixed.length + added.length;
    status.textContent = pending
      ? `Now click the same feature in image B (point ${n}).`
      : `${fixed.length} existing + ${added.length} added points. ` +
        `Click a feature in image A, then the same feature in image B.`;
    undo.disabled = added.length === 0 && !pending;
    clear.disabled = added.length === 0 && !pending;
  }

  function toCanvas(c, event) {
    const box = c.getBoundingClientRect();
    const x = ((event.clientX - box.left) * c.width) / box.width;
    const y = ((event.clientY - box.top) * c.height) / box.height;
    const margin = 1; // keep points strictly inside (border points sit on the edge)
    return [
      Math.min(Math.max(x, margin), c.width - 1 - margin),
      Math.min(Math.max(y, margin), c.height - 1 - margin),
    ];
  }

  canvases[0].addEventListener("click", (e) => {
    pending = toCanvas(canvases[0], e);
    redraw();
  });
  canvases[1].addEventListener("click", (e) => {
    if (!pending) {
      status.textContent = "Click image A first, then image B.";
      return;
    }
    const [xb, yb] = toCanvas(canvases[1], e);
    const round = (v) => Math.round(v * 100) / 100;
    const added = [...model.get("added"), [pending[0], pending[1], xb, yb].map(round)];
    pending = null;
    model.set("added", added);
    model.save_changes();
  });
  undo.addEventListener("click", () => {
    if (pending) {
      pending = null;
      redraw();
      return;
    }
    model.set("added", model.get("added").slice(0, -1));
    model.save_changes();
  });
  clear.addEventListener("click", () => {
    pending = null;
    model.set("added", []);
    model.save_changes();
  });

  function loadImages() {
    images[0].onload = redraw;
    images[1].onload = redraw;
    images[0].src = model.get("image_a");
    images[1].src = model.get("image_b");
  }
  model.on("change:added", redraw);
  model.on("change:fixed", redraw);
  model.on("change:image_a", loadImages);
  model.on("change:image_b", loadImages);
  loadImages();

  wrap.append(row, status, buttons);
  el.append(wrap);
}
export default { render };
