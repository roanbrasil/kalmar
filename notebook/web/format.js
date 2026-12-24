// Keep notebook output bundles intact for interchange. The web view renders a safe subset.
function importIpynb(book) {
  if (
    (book.nbformat != null && book.nbformat !== 4) ||
    !Array.isArray(book.cells)
  )
    throw Error("Selecione um notebook no formato ipynb 4.");
  return book.cells.map((c) => {
    if (
      !["markdown", "raw", "code"].includes(c.cell_type) ||
      !(
        typeof c.source === "string" ||
        (Array.isArray(c.source) &&
          c.source.every((s) => typeof s === "string"))
      )
    )
      throw Error("Célula inválida no notebook.");
    const cell = {
      source: [c.source].flat().join(""),
      kind: c.cell_type === "code" ? "rust" : "md",
      raw: c.cell_type === "raw",
      metadata: c.metadata || {},
      attachments: c.attachments,
      id: c.id,
    };
    if (cell.kind === "rust") {
      if (
        c.outputs != null &&
        (!Array.isArray(c.outputs) ||
          c.outputs.some((o) => !o || typeof o.output_type !== "string"))
      )
        throw Error("Saída de célula inválida.");
      cell.out = c.outputs || [];
      cell.num = c.execution_count;
      cell.ok = !cell.out.some((o) => o.output_type === "error");
    }
    return cell;
  });
}
function exportIpynb(document, clean) {
  const metadata = {
    ...(document.metadata || { language_info: { name: "rust" } }),
  };
  if (clean) delete metadata.widgets;
  const ids = new Set();
  const cells = document.cells.map((c) => {
    let id = c.id;
    if (
      typeof id !== "string" ||
      !/^[a-zA-Z0-9_-]{1,64}$/.test(id) ||
      ids.has(id)
    )
      id = crypto.randomUUID();
    ids.add(id);
    const base = { id, metadata: c.metadata || {}, source: c.source };
    if (c.kind === "md")
      return {
        ...base,
        cell_type: c.raw ? "raw" : "markdown",
        attachments: c.attachments,
      };
    let outputs = [];
    if (!clean && c.out) {
      if (Array.isArray(c.out)) outputs = c.out;
      else if (c.ok === false)
        outputs = [
          {
            output_type: "error",
            ename: "Rust",
            evalue: c.out,
            traceback: c.out.split("\n"),
          },
        ];
      else outputs = [{ output_type: "stream", name: "stdout", text: c.out }];
    }
    return {
      ...base,
      cell_type: "code",
      execution_count: clean ? null : (c.num ?? null),
      outputs,
    };
  });
  return { nbformat: 4, nbformat_minor: 5, metadata, cells };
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
