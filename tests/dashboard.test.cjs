// Exercise the shipped inline script without network, a browser, or npm dependencies.
const { test } = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const html = fs.readFileSync("vectorforge/static/index.html", "utf8");
const knownIDs = new Set(
  [...html.matchAll(/\bid="([^"]+)"/g)].map((match) => match[1]),
);
const script = html.match(/<script>([\s\S]*?)<\/script>/)[1];
class Element {
  constructor(tag = "div") {
    this.tag = tag;
    this.children = [];
    this.value = "";
    this.textContent = "";
    this.disabled = false;
  }
  append(...children) {
    this.children.push(...children);
  }
  replaceChildren(...children) {
    this.children = [...children];
  }
  setAttribute() {}
}
async function setup() {
  const elements = new Map();
  const get = (id) => {
    assert.ok(knownIDs.has(id), `Missing dashboard control: ${id}`);
    if (!elements.has(id)) elements.set(id, new Element());
    return elements.get(id);
  };
  get("evaluation").value = "quality";
  get("failureMethod").value = "exact";
  const calls = [];
  const state = {
    handler: async (path) =>
      path.startsWith("/collections?")
        ? []
        : path === "/ready"
          ? { embedding_model: "hash" }
          : path === "/artifacts"
            ? {}
            : [],
  };
  const context = vm.createContext({
    document: {
      getElementById: get,
      createElement: (tag) => new Element(tag),
      createElementNS: (_, tag) => new Element(tag),
    },
    fetch: async (path, options) => {
      calls.push({ path, options });
      return { ok: true, json: async () => state.handler(path, options) };
    },
  });
  vm.runInContext(script, context);
  await new Promise(setImmediate);
  return { context, get, calls, state };
}
test("collections beyond the first page remain selectable", async () => {
  const { context, state, get } = await setup();
  const names = Array.from({ length: 200 }, (_, i) => ({
    name: `collection-${i}`,
  }));
  state.handler = async (path) => {
    if (path.startsWith("/collections?")) {
      const offset = +new URL("http://local" + path).searchParams.get("offset");
      return names.slice(offset, offset + 100);
    }
    return [];
  };
  await context.refresh();
  assert.equal(get("collection").children.length, 200);
  assert.equal(get("collection").children[199].value, "collection-199");
});
test("out-of-order document responses cannot install another collection’s delete actions", async () => {
  const { context, state, get, calls } = await setup();
  let release;
  state.handler = (path) =>
    path.startsWith("/collections/alpha/")
      ? new Promise((resolve) => (release = resolve))
      : [{ doc_id: "beta-doc", chunks: 1 }];
  get("collection").value = "alpha";
  const old = context.docs();
  get("collection").value = "beta";
  await context.docs();
  release([{ doc_id: "alpha-doc", chunks: 1 }]);
  await old;
  assert.match(
    get("documents").children[0].children[0].textContent,
    /beta-doc/,
  );
  const button = get("documents").children[0].children[1];
  get("collection").value = "alpha";
  await button.onclick();
  assert.equal(calls.filter((c) => c.options.method === "DELETE").length, 0);
});
test("document pagination appends pages and disables the button at the end", async () => {
  const { context, state, get } = await setup();
  get("collection").value = "alpha";
  state.handler = async (path) => {
    const offset = +new URL("http://local" + path).searchParams.get("offset");
    return Array.from({ length: offset === 0 ? 50 : 1 }, (_, i) => ({
      doc_id: `doc-${offset + i}`,
      chunks: 1,
    }));
  };
  await context.docs();
  assert.equal(get("documents").children.length, 50);
  assert.equal(get("moreDocuments").disabled, false);
  await context.docs(true);
  assert.equal(get("documents").children.length, 51);
  assert.equal(get("moreDocuments").disabled, true);
});
test("overlapping actions are ignored and controls recover after an error", async () => {
  const { context, get } = await setup();
  let release;
  let otherRan = false;
  const pending = context.run(
    () => new Promise((resolve) => (release = resolve)),
  );
  assert.equal(get("collection").disabled, true);
  await context.run(async () => {
    otherRan = true;
  });
  assert.equal(otherRan, false);
  release();
  await pending;
  assert.equal(get("collection").disabled, false);
  await context.run(async () => {
    throw Error("expected failure");
  });
  assert.equal(get("status").textContent, "expected failure");
  assert.equal(get("search").disabled, false);
});
test("dot-segment source IDs are sent as query values, never URL path segments", async () => {
  const { context, state, get, calls } = await setup();
  get("collection").value = "alpha";
  state.handler = async () => [{ doc_id: "..", chunks: 1 }];
  await context.docs();
  await get("documents").children[0].children[1].onclick();
  const request = calls.find((c) => c.options.method === "DELETE");
  const target = new URL("http://local" + request.path);
  assert.equal(target.pathname, "/collections/alpha/documents");
  assert.equal(target.searchParams.get("doc_id"), "..");
});
