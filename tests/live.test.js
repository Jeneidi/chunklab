"use strict";

const assert = require("node:assert/strict");
const test = require("node:test");
const vm = require("node:vm");
const fs = require("node:fs");

const app = { AbortController, setTimeout, clearTimeout };
vm.runInNewContext(fs.readFileSync("app.js", "utf8"), app);
const elements = {};
app.document = { querySelector: id => elements[id] ??= { dataset: {} } };

test("boundaries", () => {
  const text = "U.S. sales grew 3.5 percent. End!";
  assert.equal(app.sentenceWindowChunks(text).map(c => c.indexText).join(""), text);
  assert.equal(app.structuralChunks("abcde\n\nx y z", 10)[0].end, 7);
  assert.equal(app.structuralChunks("abcdefghij k", 10)[0].end, 10);
});

test("embedding batches", async () => {
  const batch = data => {
    app.fetch = async () => ({ ok: true, json: async () => ({ data }) });
    return app.embedTexts(["a", "b"], "", new AbortController().signal);
  };
  const a = { index: 0, embedding: [1, 2] };
  const b = { index: 1, embedding: [2, 1] };
  assert.equal((await batch([b, a])).get("a"), a.embedding);
  for (const bad of [[a], [a, a], [a, {...b, embedding: [2]}], [a, {...b, embedding: [0, 0]}],
                     [a, {...b, embedding: [null, 1]}]]) {
    await assert.rejects(batch(bad), /embedding/i);
  }
  app.fetch = async () => ({ ok: false, status: 429 });
  await assert.rejects(app.embedTexts(["a"], "", new AbortController().signal), /HTTP 429/);
  assert.throws(() => app.parsePairs("Q\tA\nQ\t || "), /answer/);
});

test("file errors", async () => {
  const input = app.document.querySelector("#document-text");
  const results = app.document.querySelector("#live-results");
  const status = app.document.querySelector("#live-status");
  const valid = "x".repeat(25000);
  await app.loadDocument({ target: { files: [{ text: async () => valid }] } });
  assert.equal(input.value, valid);
  for (const file of [{ size: 100001 }, { text: async () => "a".repeat(25001) },
                      { text: async () => { throw Error("read failed"); } }]) {
    input.value = "old";
    results.hidden = false;
    await app.loadDocument({ target: { files: [file] } });
    assert.equal(input.value, "");
    assert.equal(results.hidden, true);
    assert.equal(status.dataset.state, "error");
  }
});
