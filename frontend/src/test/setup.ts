/**
 * The language the suite runs in, whatever the machine's own.
 *
 * Node exposes `navigator.language` from the system locale, and the interface
 * opens in the browser's language when nothing was chosen (`initialLang`). A
 * test that compares a Portuguese sentence would pass on a Brazilian machine
 * and fail on an English CI runner, so the default is pinned here. A test about
 * the language itself stubs `navigator` or the stored choice on top of this.
 */
import { localeOf } from "../i18n/lang";

Object.defineProperty(globalThis.navigator, "language", { value: localeOf("pt"), configurable: true });
