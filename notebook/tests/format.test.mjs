import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { runInNewContext } from "node:vm";
import { webcrypto } from "node:crypto";

const { importIpynb, exportIpynb, renderBundle } = runInNewContext(
  readFileSync(new URL("../web/format.js", import.meta.url), "utf8") +
    "\n({importIpynb,exportIpynb,renderBundle})",
  {
    crypto: webcrypto,
    el: (tag, textContent) => ({ tag, textContent, style: {} }),
  },
);
const outputs = [
  { output_type: "stream", name: "stderr", text: ["a", "b"] },
  {
    output_type: "display_data",
    metadata: {},
    data: { "application/json": { x: 2 } },
  },
  { output_type: "display_data", metadata: {}, data: { "image/png": "AAAA" } },
  {
    output_type: "display_data",
    metadata: {},
    data: { "text/html": "<script>throw 1</script>" },
  },
];
const book = {
  nbformat: 4,
  nbformat_minor: 5,
  metadata: { language_info: { name: "rust" }, widgets: { id: 1 } },
  cells: [
    {
      id: "inputs",
      cell_type: "code",
      metadata: { tags: ["inputs"] },
      execution_count: 1,
      source: ["1+1"],
      outputs,
    },
    {
      id: "notes",
      cell_type: "markdown",
      metadata: {},
      source: "Hi",
      attachments: { "a.png": { "image/png": "AAAA" } },
    },
    { id: "raw", cell_type: "raw", metadata: {}, source: "raw" },
  ],
};
test("retain metadata and output bundles and generate distinct cell IDs", () => {
  const doc = { metadata: book.metadata, cells: importIpynb(book) };
  doc.cells.push({ ...doc.cells[0] });
  const result = exportIpynb(doc, false);
  assert.equal(result.cells[0].source, "1+1");
  assert.equal(result.cells[0].metadata.tags[0], "inputs");
  assert.deepEqual(result.cells[0].outputs, outputs);
  assert.deepEqual(result.cells[1].attachments, book.cells[1].attachments);
  assert.equal(result.cells[2].cell_type, "raw");
  assert.notEqual(result.cells[3].id, "inputs");
  const clean = exportIpynb(doc, true);
  assert.equal(clean.metadata.widgets, undefined);
  assert.equal(clean.cells[0].outputs.length, 0);
  assert.equal(clean.cells[0].execution_count, null);
  assert.equal(doc.metadata.widgets.id, 1);
});
test("display only raster images and inert text", () => {
  const children = [];
  renderBundle({ append: (n) => children.push(n) }, outputs);
  assert.equal(children[0].textContent, "ab");
  assert.equal(JSON.parse(children[1].textContent).x, 2);
  assert.equal(children[2].src, "data:image/png;base64,AAAA");
  assert.equal(children[3].tag, "pre");
  assert.equal(children[3].textContent, outputs[3].data["text/html"]);
});
test("malformed input is rejected before replacing the document", () => {
  assert.throws(() =>
    importIpynb({ cells: [{ cell_type: "code", source: 42 }] }),
  );
  assert.throws(() => importIpynb({ ...book, nbformat: 3 }));
});
