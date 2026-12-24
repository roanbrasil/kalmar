import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { runInNewContext } from "node:vm";
import { webcrypto } from "node:crypto";

const { importIrstnb, exportIrstnb, renderBundle } = runInNewContext(
  readFileSync(new URL("../web/format.js", import.meta.url), "utf8") +
    "\n({importIrstnb,exportIrstnb,renderBundle})",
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
const book = exportIrstnb({title:"Rust", revision:4, metadata:{widgets:{id:1}},cells:[
  {id:"a",kind:"rust",source:"1+1",out:outputs,num:1},
  {id:"a",kind:"md",source:"# Texto"},
  {kind:"rust",source:"42",out:"42"},
]});
test("native Rust notebook round trip", () => {
  const cells = importIrstnb(book);
  assert.equal(book.revision, undefined);
  assert.equal(cells[0].source, "1+1");
  assert.deepEqual(cells[0].out, outputs);
  assert.notEqual(cells[0].id, cells[1].id);
  assert.equal(cells[2].out,"42");
  const clean = exportIrstnb(book, true);
  assert.equal(clean.metadata.widgets, undefined);
  assert.equal(clean.cells[0].out, undefined);
  assert.equal(clean.cells[0].num, undefined);
  assert.equal(book.metadata.widgets.id, 1);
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
    importIrstnb({ ...book, cells: [{ kind: "rust", source: 42 }] }),
  );
  assert.throws(() => importIrstnb({ ...book, version: 3 }));
});
