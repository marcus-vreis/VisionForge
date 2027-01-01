/**
 * Interactive component tests without a browser DOM: the project has no jsdom,
 * so this gives the real `react-dom/client` the few nodes it needs to mount a
 * tree, keep its state and run its effects.
 *
 * Handlers are called through the props React stored on each node, so a test
 * drives what the component wired and not the browser's event system. Layout,
 * CSS and native focus order are out of its reach: those belong to `e2e/`.
 *
 * Import it only from tests, before the component under test touches `window`.
 */
import { act, createElement, type ReactNode } from "react";
import { vi } from "vitest";
import { LanguageContext } from "../i18n/context";
import { localeOf } from "../i18n/lang";
import { pt } from "../i18n/pt";

type Listener = (event: unknown) => void;
type Props = Record<string, unknown>;

const HTML = "http://www.w3.org/1999/xhtml";

/** One node: an element (type 1) or a text node (type 3). */
export class FakeNode {
  readonly nodeType: number;
  readonly nodeName: string;
  readonly namespaceURI: string;
  childNodes: FakeNode[] = [];
  parentNode: FakeNode | null = null;
  attrs: Record<string, string> = {};
  style = { setProperty() {}, removeProperty() {} };
  dataset = {};
  nodeValue = "";
  value = "";
  private listeners = new Map<string, Listener[]>();

  constructor(nodeType: number, nodeName: string, namespaceURI = HTML) {
    this.nodeType = nodeType;
    this.nodeName = nodeName;
    this.namespaceURI = namespaceURI;
  }

  get tagName() { return this.nodeName; }
  get ownerDocument(): FakeNode { return fakeDocument; }
  get parentElement() { return this.parentNode; }
  get isConnected(): boolean { return this === fakeDocument.body || (this.parentNode?.isConnected ?? false); }
  get firstChild(): FakeNode | null { return this.childNodes[0] ?? null; }
  get lastChild(): FakeNode | null { return this.childNodes.at(-1) ?? null; }
  get nextSibling(): FakeNode | null {
    const siblings = this.parentNode?.childNodes ?? [];
    return siblings[siblings.indexOf(this) + 1] ?? null;
  }
  get textContent(): string {
    return this.nodeValue + this.childNodes.map((c) => c.textContent).join("");
  }
  set textContent(text: string) {
    this.childNodes = [];
    if (text) this.appendChild(textNode(text));
  }

  appendChild(child: FakeNode) { return this.insertBefore(child, null); }
  insertBefore(child: FakeNode, before: FakeNode | null) {
    child.parentNode?.removeChild(child);
    const at = before ? this.childNodes.indexOf(before) : this.childNodes.length;
    this.childNodes.splice(at, 0, child);
    child.parentNode = this;
    return child;
  }
  removeChild(child: FakeNode) {
    this.childNodes = this.childNodes.filter((c) => c !== child);
    child.parentNode = null;
    return child;
  }
  contains(node: FakeNode | null): boolean {
    for (let n = node; n; n = n.parentNode) if (n === this) return true;
    return false;
  }

  setAttribute(name: string, value: unknown) { this.attrs[name] = String(value); }
  getAttribute(name: string) { return this.attrs[name] ?? null; }
  hasAttribute(name: string) { return name in this.attrs; }
  removeAttribute(name: string) { delete this.attrs[name]; }

  addEventListener(type: string, fn: Listener) {
    this.listeners.set(type, [...(this.listeners.get(type) ?? []), fn]);
  }
  removeEventListener(type: string, fn: Listener) {
    this.listeners.set(type, (this.listeners.get(type) ?? []).filter((l) => l !== fn));
  }
  /** Calls the listeners of `type`, in the order they were added. */
  emit(type: string, event: unknown) {
    for (const fn of [...(this.listeners.get(type) ?? [])]) fn(event);
  }

  focus() { fakeDocument.activeElement = this; }
  /** Runs the node's `onBlur`, as the browser does for the node with the focus. */
  blur() {
    if (fakeDocument.activeElement !== this) return;
    fakeDocument.activeElement = fakeDocument.body;
    (propsOf(this).onBlur as Listener | undefined)?.({ target: this, currentTarget: this });
  }
  get isContentEditable(): boolean {
    return this.getAttribute("contentEditable") === "true" || (this.parentNode?.isContentEditable ?? false);
  }
  getClientRects() { return [this.getBoundingClientRect()]; }
  closest(selector: string): FakeNode | null {
    if (this.nodeType === 1 && matches(this, selector)) return this;
    return this.parentNode?.closest(selector) ?? null;
  }
  scrollIntoView() {}
  getBoundingClientRect() {
    return { top: 0, left: 0, width: 0, height: 0, bottom: 0, right: 0, x: 0, y: 0 };
  }
  /** Every node below this one, in document order. */
  descendants(): FakeNode[] { return this.childNodes.flatMap((c) => [c, ...c.descendants()]); }
  /** Understands lists of `tag`, `[attr]`, `[attr="value"]` and `:not(...)` of those. */
  querySelectorAll(selector: string): FakeNode[] {
    return this.descendants().filter((n) => n.nodeType === 1 && matches(n, selector));
  }
  querySelector(selector: string): FakeNode | null { return this.querySelectorAll(selector)[0] ?? null; }
}

function matches(node: FakeNode, selector: string): boolean {
  return selector.split(",").some((part) => {
    const [, tag, rest] = /^([a-z0-9]*)(.*)$/i.exec(part.trim())!;
    if (tag && node.nodeName.toLowerCase() !== tag.toLowerCase()) return false;
    if (!tag && !rest) return false;
    const tests = [...rest.matchAll(/(:not\()?\[([\w-]+)(?:="?([^\]"]*)"?)?\]\)?/g)];
    if (tests.map(([text]) => text).join("") !== rest) return false;
    return tests.every(([, not, name, value]) => {
      const has = value === undefined ? node.hasAttribute(name) : node.getAttribute(name) === value;
      return not ? !has : has;
    });
  });
}

const textNode = (text: string) => Object.assign(new FakeNode(3, "#text"), { nodeValue: text });

type FakeDocument = FakeNode & {
  body: FakeNode;
  documentElement: FakeNode;
  activeElement: FakeNode;
};

const body = new FakeNode(1, "BODY");
const fakeDocument = Object.assign(new FakeNode(9, "#document"), {
  body,
  head: new FakeNode(1, "HEAD"),
  documentElement: new FakeNode(1, "HTML"),
  activeElement: body,
  hidden: false,
  defaultView: globalThis,
  createElement: (tag: string) => new FakeNode(1, tag.toUpperCase()),
  createElementNS: (ns: string, tag: string) => new FakeNode(1, tag, ns),
  createTextNode: textNode,
  createComment: () => new FakeNode(8, "#comment"),
  getElementById: (id: string) => body.descendants().find((n) => n.attrs.id === id) ?? null,
  querySelector: (selector: string) => body.querySelector(selector),
  querySelectorAll: (selector: string) => body.querySelectorAll(selector),
}) as FakeDocument;

const windowEvents = new FakeNode(1, "#window");

class Observer {
  observe() {}
  unobserve() {}
  disconnect() {}
  close() {}
}

function fakeStorage() {
  const kept = new Map<string, string>();
  return {
    getItem: (key: string) => kept.get(key) ?? null,
    setItem: (key: string, value: string) => void kept.set(key, value),
    removeItem: (key: string) => void kept.delete(key),
  };
}

Object.assign(globalThis, {
  IS_REACT_ACT_ENVIRONMENT: true,
  window: globalThis,
  document: fakeDocument,
  localStorage: fakeStorage(),
  sessionStorage: fakeStorage(),
  HTMLElement: FakeNode,
  HTMLIFrameElement: Observer,
  Element: FakeNode,
  Node: FakeNode,
  ResizeObserver: Observer,
  IntersectionObserver: Observer,
  MutationObserver: Observer,
  EventSource: Observer,
  innerWidth: 1400,
  innerHeight: 900,
  scrollTo() {},
  matchMedia: () => ({ matches: false, addEventListener() {}, removeEventListener() {} }),
  requestAnimationFrame: () => 0,
  cancelAnimationFrame() {},
  addEventListener: windowEvents.addEventListener.bind(windowEvents),
  removeEventListener: windowEvents.removeEventListener.bind(windowEvents),
  dispatchEvent: (event: { type: string }) => windowEvents.emit(event.type, event),
  location: { href: "http://localhost/", origin: "http://localhost", pathname: "/", search: "", hash: "" },
  history: { replaceState() {} },
});

/** The props React last rendered on a node. */
export function propsOf(node: FakeNode): Props {
  const key = Object.keys(node).find((k) => k.startsWith("__reactProps$"));
  if (!key) throw new Error(`<${node.nodeName}> was not rendered by React`);
  return (node as unknown as Record<string, Props>)[key];
}

const call = (node: FakeNode, handler: string, event: object) =>
  act(async () => {
    (propsOf(node)[handler] as Listener | undefined)?.({
      target: node,
      currentTarget: node,
      preventDefault() {},
      stopPropagation() {},
      ...event,
    });
  });

/** Lets pending promises, zero-delay timers and lazy chunks land (real timers). */
export async function settle(turns = 5) {
  for (let i = 0; i < turns; i += 1) {
    await act(async () => {
      await vi.dynamicImportSettled();
      await new Promise((resolve) => setTimeout(resolve, 0));
    });
  }
}

/** Waits `ms` of real time, for a poll. */
export const wait = (ms: number) =>
  act(async () => {
    await new Promise((resolve) => setTimeout(resolve, ms));
  });

/** Waits until `done` holds, for a screen that gets there through polls; throws after `limit` ms. */
export async function until(done: () => boolean, limit = 10_000) {
  const end = performance.now() + limit;
  while (!done()) {
    if (performance.now() > end) throw new Error(`still not true after ${limit} ms: ${done}`);
    await wait(20);
  }
}

/** Presses a key with the focus on `target`: React's `onKeyDown` up the tree,
 *  then the listeners of `document` and `window`, as an event bubbles. */
export async function press(key: string, target: FakeNode = fakeDocument.activeElement, more: object = {}) {
  let stopped = false;
  const event = {
    key,
    target,
    currentTarget: target,
    defaultPrevented: false,
    preventDefault() { event.defaultPrevented = true; },
    stopPropagation() { stopped = true; },
    ...more,
  };
  await act(async () => {
    for (let n: FakeNode | null = target; n && !stopped; n = n.parentNode) {
      const own = Object.keys(n).some((k) => k.startsWith("__reactProps$")) ? propsOf(n) : {};
      event.currentTarget = n;
      (own.onKeyDown as Listener | undefined)?.(event);
    }
    if (!stopped) fakeDocument.emit("keydown", event);
    if (!stopped) windowEvents.emit("keydown", event);
  });
  await settle(1);
  return event;
}

/** The focused node; `document.body` when nothing has the focus. */
export const focused = () => fakeDocument.activeElement;
export const documentBody = body;

export interface Screen {
  /** The page's text, portals included. */
  text: () => string;
  /** Every element with this tag, in document order, portals included. */
  all: (tag?: string) => FakeNode[];
  /** The nth button whose text or accessible name is `name`; throws when there is none. */
  button: (name: string, nth?: number) => FakeNode;
  /** The control a label names; throws when there is none. */
  field: (label: string) => FakeNode;
  click: (node: FakeNode) => Promise<void>;
  /** Types `text` at the end of a field, one key at a time, over what it shows after each. */
  type: (find: () => FakeNode, text: string) => Promise<void>;
  /** Leaves the field, holding `value` when given or what it shows. */
  blur: (node: FakeNode, value?: string) => Promise<void>;
  /** Replaces the whole text of a field, as a paste does. */
  fill: (node: FakeNode, value: string) => Promise<void>;
  rerender: (node: ReactNode) => Promise<void>;
  unmount: () => Promise<void>;
}

/** Mounts `node` in Portuguese and waits for its first effects. */
export async function mount(node: ReactNode): Promise<Screen> {
  // Imported here: react-dom decides whether there is a DOM when it loads.
  const { createRoot } = await import("react-dom/client");
  const host = body.appendChild(new FakeNode(1, "DIV"));
  const root = createRoot(host as unknown as Element);
  const lang = { lang: "pt" as const, t: pt, locale: localeOf("pt"), setLang: () => {} };
  const render = (next: ReactNode) =>
    act(async () => root.render(createElement(LanguageContext.Provider, { value: lang }, next)));
  await render(node);

  const all = (tag?: string) =>
    body.descendants().filter((n) => n.nodeType === 1 && (!tag || n.nodeName === tag.toUpperCase()));
  const named = (n: FakeNode, name: string) =>
    n.textContent === name || n.getAttribute("aria-label") === name;
  const fill = async (n: FakeNode, value: string) => {
    n.value = value;
    await call(n, "onChange", {});
    // A controlled field shows what the component kept, not what was typed.
    const kept = propsOf(n).value;
    if (kept !== undefined) n.value = String(kept);
  };

  return {
    text: () => body.textContent,
    all,
    button(name, nth = 0) {
      const found = all("button").filter((n) => named(n, name))[nth];
      if (!found) throw new Error(`no button "${name}"`);
      return found;
    },
    field(label) {
      const id = all("label").find((n) => n.textContent === label)?.getAttribute("for");
      const found = id ? fakeDocument.querySelector(`[id="${id}"]`) : null;
      if (!found) throw new Error(`no field "${label}"`);
      return found;
    },
    async click(n) {
      if (propsOf(n).disabled) throw new Error(`"${n.textContent}" is disabled`);
      await call(n, "onClick", {});
      await settle();
    },
    async type(find, text) {
      for (const key of text) await fill(find(), find().value + key);
    },
    async blur(n, value) {
      if (value !== undefined) n.value = value;
      await call(n, "onBlur", {});
    },
    fill,
    rerender: render,
    async unmount() {
      await act(async () => root.unmount());
      body.removeChild(host);
      fakeDocument.activeElement = body;
    },
  };
}

/** A JSON response, for a stubbed `fetch`. */
export const json = (value: unknown, status = 200) =>
  new Response(JSON.stringify(value), { status, headers: { "Content-Type": "application/json" } });
