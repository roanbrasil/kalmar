// Kalmar Rust Notebook v1. Session keys, checkpoints and runtime settings stay local.
function importIrstnb(book) {
  if (book?.format !== "kalmar" || book.version !== 1 ||
      book.language !== "rust" || !Array.isArray(book.cells) ||
      (book.title != null && typeof book.title !== "string"))
    throw Error("Selecione um notebook Rust .irstnb versão 1.");
  return book.cells.map((c) => {
    if (!c || !["rust", "md"].includes(c.kind) || typeof c.source !== "string" ||
        (c.out != null && typeof c.out !== "string" &&
          (!Array.isArray(c.out) || c.out.some(o => typeof o?.output_type !== "string"))))
      throw Error("Célula inválida no notebook Rust.");
    const {id, kind, source, metadata, attachments, raw, out, ok, num, time} = c;
    return {id, kind, source, metadata, attachments, raw, out, ok, num, time};
  });
}
function exportIrstnb(document, clean = false) {
  const metadata = { ...document.metadata };
  if (clean) delete metadata.widgets;
  const ids = new Set();
  const cells = document.cells.map(c => {
    let id = c.id;
    if (typeof id !== "string" || !/^[a-zA-Z0-9_-]{1,64}$/.test(id) || ids.has(id))
      id = crypto.randomUUID();
    ids.add(id);
    const {kind, source, metadata, attachments, raw, out, ok, num, time} = c;
    const cell = {id, kind, source, metadata, attachments, raw};
    if (!clean && kind === "rust") Object.assign(cell, {out, ok, num, time});
    return cell;
  });
  return { format: "kalmar", version: 1, language: "rust",
    title: document.title || "Sem título", metadata, cells };
}
function renderBundle(o, outputs) {
  const text = (v) => (Array.isArray(v) ? v.join("") : String(v ?? ""));
  for (const row of outputs) {
    const data = row.data || {};
    const mime = ["image/png", "image/jpeg", "image/gif"].find((k) => data[k]);
    if (mime) {
      const img = el("img");
      img.alt = text(data["text/plain"]) || "Imagem da célula";
      img.style.maxWidth = "100%";
      img.src =
        "data:" + mime + ";base64," + text(data[mime]).replace(/\s/g, "");
      o.append(img);
    } else if (row.output_type === "error") {
      o.append(el("pre", row.traceback?.join?.("\n") || text(row.evalue)));
    } else if (data["application/json"] !== undefined) {
      o.append(el("pre", JSON.stringify(data["application/json"], null, 2)));
    } else {
      // Never import executable HTML, scripts or provider requests as active controls.
      const value =
        row.text ??
        data["text/plain"] ??
        data["text/markdown"] ??
        data["text/html"];
      const pre = el(
        "pre",
        value == null
          ? "Saída preservada no arquivo · " + Object.keys(data).join(", ")
          : text(value),
      );
      if (row.name === "stderr") pre.style.color = "var(--error, #bb334b)";
      o.append(pre);
    }
  }
}
