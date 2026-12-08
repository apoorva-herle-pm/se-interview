/* A collapsible view of a JSON value.

   jsonTree(value, openDepth) returns an element. Objects and lists are
   branches that open and close; openDepth says how many levels start open.
   jsonTree.setAllOpen(tree, open) opens or closes every branch.

   Two things make API data readable: a string that holds JSON, such as a
   tool's output inside a response, opens as a tree of its own, and long text
   is cut short until it is asked for. app.js uses it for request and response
   bodies and for tool call arguments and outputs. */
(() => {
  "use strict";

  const LONG_TEXT = 240;

  const el = (tag, className, text) => {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text != null) node.textContent = text;
    return node;
  };
  const count = (n, word) => `${n.toLocaleString("en")} ${word}${n === 1 ? "" : "s"}`;

  // The object or list held in a string whose whole content is JSON, otherwise undefined.
  function jsonInText(text) {
    const trimmed = text.trim();
    if (trimmed.length < 2 || !"{[".includes(trimmed[0])) return undefined;
    try {
      const value = JSON.parse(trimmed);
      return value !== null && typeof value === "object" ? value : undefined;
    } catch {
      return undefined;
    }
  }

  function label(key) {
    if (key == null) return [];
    const isIndex = typeof key === "number";
    return [el("span", isIndex ? "jt-index" : "jt-key", String(key)), el("span", "jt-meta", ": ")];
  }

  function entry(key, value, depth, openDepth) {
    if (value !== null && typeof value === "object") return branch(key, value, depth, openDepth, null);
    if (typeof value === "string") {
      const inner = jsonInText(value);
      return inner === undefined ? textRow(key, value) : branch(key, inner, depth, openDepth, "JSON in a string");
    }
    const row = el("div", "jt-row");
    row.append(...label(key), el("span", typeof value === "number" ? "jt-number" : "jt-literal", String(value)));
    return row;
  }

  function branch(key, value, depth, openDepth, tag) {
    const isList = Array.isArray(value);
    const items = isList ? value.map((item, index) => [index, item]) : Object.entries(value);
    if (!items.length) {
      const row = el("div", "jt-row");
      row.append(...label(key), el("span", "jt-meta", isList ? "[ ]" : "{ }"));
      return row;
    }
    const details = el("details");
    const summary = el("summary");
    summary.append(
      ...label(key),
      el("span", "jt-meta", isList ? `[ ${count(items.length, "item")} ]` : `{ ${count(items.length, "key")} }`),
    );
    if (tag) summary.append(el("span", "jt-tag", tag));
    const children = el("div", "jt-children");
    // Children are built the first time a branch is opened, so a large value costs nothing until it is looked at.
    details.fill = () => {
      if (children.childElementCount) return;
      for (const [childKey, child] of items) children.append(entry(childKey, child, depth + 1, openDepth));
    };
    // On the click, before the branch opens, so it never opens empty. "toggle" covers every other way of opening it.
    summary.addEventListener("click", details.fill);
    details.addEventListener("toggle", () => {
      if (details.open) details.fill();
    });
    if (depth < openDepth && !tag) {
      details.fill();
      details.open = true;
    }
    details.append(summary, children);
    return details;
  }

  function textRow(key, text) {
    const row = el("div", "jt-row");
    const value = el("span", "jt-string");
    row.append(...label(key), value);
    if (text.length <= LONG_TEXT) {
      value.textContent = JSON.stringify(text);
      return row;
    }
    // Long text is cut short. Opened, it is shown as written, with its line breaks.
    const more = el("button", "jt-more");
    more.type = "button";
    const full = el("div", "jt-text", text);
    const show = (open) => {
      value.textContent = open ? "" : `${JSON.stringify(text.slice(0, LONG_TEXT)).slice(0, -1)}…`;
      full.hidden = !open;
      more.textContent = open ? "Show less" : `Show all ${count(text.length, "character")}`;
      more.setAttribute("aria-expanded", String(open));
    };
    more.addEventListener("click", () => show(full.hidden));
    show(false);
    row.append(more, full);
    return row;
  }

  function jsonTree(value, openDepth = 1) {
    const tree = el("div", "jt");
    tree.append(entry(null, value, 0, openDepth));
    return tree;
  }

  jsonTree.setAllOpen = (tree, open) => {
    if (!open) {
      for (const details of tree.querySelectorAll("details")) details.open = false;
      const top = tree.querySelector("details");
      if (top) top.open = true;
      return;
    }
    // Opening a branch creates its children, so repeat until none is left closed.
    for (let closed = tree.querySelectorAll("details:not([open])"); closed.length; closed = tree.querySelectorAll("details:not([open])")) {
      for (const details of closed) {
        details.fill();
        details.open = true;
      }
    }
  };

  window.jsonTree = jsonTree;
})();
