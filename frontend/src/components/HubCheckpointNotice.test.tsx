import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { LanguageContext } from "../i18n/context";
import { en } from "../i18n/en";
import { pt } from "../i18n/pt";
import { HubCheckpointNotice } from "./HubCheckpointNotice";

const text = (t: typeof pt, checkpoint: string) =>
  renderToStaticMarkup(<LanguageContext.Provider value={{ lang: "pt", t, locale: "pt-BR", setLang: () => {} }}>
    <HubCheckpointNotice files={["README.md", "manifest.json", "run.json", checkpoint]} />
  </LanguageContext.Provider>).replace(/<[^>]+>/g, "").replaceAll("&#x27;", "'");

describe.each([["pt", pt], ["en", en]] as const)("HubCheckpointNotice in %s", (_, t) => {
  it.each(["weights/model.pt", "weights/model.pth"])("says the paths in %s are reduced", (checkpoint) => {
    expect(text(t, checkpoint)).toBe(t.hub.checkpointWarning);
  });

  // The server rewrites only a pickled checkpoint (core/hub_export.py).
  it.each(["weights/model.onnx", "weights/model.safetensors"])("says %s goes as it was saved", (checkpoint) => {
    expect(text(t, checkpoint)).toBe(t.hub.checkpointAsSaved);
    expect(text(t, checkpoint)).not.toBe(t.hub.checkpointWarning);
  });
});
