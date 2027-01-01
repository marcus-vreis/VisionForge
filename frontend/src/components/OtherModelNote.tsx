import { useT } from "../i18n/useT";
import type { AlternateModel } from "../lib/model-source";
import { Rich } from "./Rich";
import { ActionButton } from "./ui/ActionButton";

/** Says on the Model step that another model trains in place of the one picked
 *  there, with the button that gives it up (ADR-208). */
export function OtherModelNote({
  model,
  onUseBuiltin,
}: {
  model: AlternateModel;
  onUseBuiltin: () => void;
}) {
  const t = useT();
  return (
    <div
      data-other-model={model.source}
      role="note"
      style={{
        display: "flex",
        flexWrap: "wrap",
        alignItems: "center",
        gap: 12,
        padding: "12px 14px",
        borderLeft: "2px solid var(--accent-vf)",
        borderRadius: "0 10px 10px 0",
        background: "var(--accent-soft)",
        fontSize: 13,
        lineHeight: 1.55,
        color: "var(--vf-text)",
      }}
    >
      <span style={{ flex: "1 1 320px", minWidth: 0 }}>
        <Rich text={t.paramPanel.otherModel.note[model.source](model.name)} />
      </span>
      <ActionButton size="sm" onClick={onUseBuiltin}>
        {t.paramPanel.otherModel.useBuiltin}
      </ActionButton>
    </div>
  );
}
