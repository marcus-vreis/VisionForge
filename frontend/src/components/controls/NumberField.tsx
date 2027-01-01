import { decimalOf } from "../../lib/decimal";
import { FieldLabel } from "./FieldLabel";
import { FieldError } from "./FieldError";
import { useFieldAccessibility } from "./useFieldAccessibility";

const shellStyle: React.CSSProperties = {
  display: "flex",
  alignItems: "center",
  background: "rgb(var(--lt-surface, 12 14 18) / 0.65)",
  border: "1px solid var(--vf-panel-stroke)",
  borderRadius: 10,
  transition: "border-color 160ms ease, box-shadow 160ms ease",
};

const inputStyle: React.CSSProperties = {
  flex: 1,
  background: "transparent",
  border: "none",
  outline: "none",
  padding: "12px 14px",
  fontFamily: "var(--font-mono)",
  fontSize: 13,
  color: "var(--vf-text)",
  letterSpacing: "0.01em",
  width: "100%",
};

interface NumberFieldProps {
  error?: string;
  label: string;
  value: number;
  onChange: (v: number) => void;
  min?: number;
  max?: number;
  step?: number;
  hint?: string;
  suffix?: string;
  /** What an empty field means. Without it, clearing the box silently restores
   *  the previous value — the field appears to refuse the edit. With it, empty
   *  is a way to say "off" for knobs where zero disables the behaviour. */
  emptyValue?: number;
  /** Explanation shown in the label's info dot. */
  help?: string;
}

/** Numeric input field with accent dot label. */
export function NumberField({
  label,
  value,
  onChange,
  min,
  max,
  step = 1,
  hint,
  suffix,
  emptyValue,
  help,
  error,
}: NumberFieldProps) {
  const field = useFieldAccessibility({ hint, help, error });
  const onBlur = (e: React.FocusEvent<HTMLInputElement>) => {
    const raw = e.target.value.trim();
    // An empty box is an intention, not a typo: where the caller says what it
    // means, honour it instead of restoring the old number behind the user.
    if (raw === "") {
      onChange(typeof emptyValue === "number" ? emptyValue : value);
      return;
    }
    // The decimal comma is how a Portuguese form is typed into. The whole text
    // must be a number: parseFloat stops at the first character it does not
    // read, and "0,0005" became 0 with nothing said.
    let v = decimalOf(raw);
    if (!Number.isFinite(v)) v = value;
    if (typeof min === "number") v = Math.max(min, v);
    if (typeof max === "number") v = Math.min(max, v);
    // A number equal to the one before does not redraw the box, which would
    // go on showing text that was not taken.
    e.target.value = String(v);
    onChange(v);
  };

  return (
    <div>
      <FieldLabel dot htmlFor={field.id} hintId={field.hintId} helpId={field.helpId} hint={hint} help={help}>
        {label}
      </FieldLabel>
      <div style={shellStyle}>
        <input
          id={field.id}
          aria-describedby={field["aria-describedby"]}
          aria-invalid={field["aria-invalid"]}
          type="text"
          inputMode="decimal"
          defaultValue={value}
          key={value}
          onBlur={onBlur}
          onKeyDown={(e) => {
            if (e.key === "Enter") (e.target as HTMLInputElement).blur();
          }}
          style={inputStyle}
          step={step}
        />
        {suffix && (
          <span
            style={{
              fontFamily: "var(--font-mono)",
              fontSize: 12,
              color: "var(--vf-text-muted)",
              paddingRight: 14,
            }}
          >
            {suffix}
          </span>
        )}
      </div>
      <FieldError id={field.errorId} error={error} />
    </div>
  );
}
