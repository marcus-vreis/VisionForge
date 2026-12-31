import { useDraft } from "./useDraft";

/** A bare text input whose text is read only on leaving it or on Enter. */
export function DraftInput({
  value,
  onCommit,
  ...rest
}: Omit<React.ComponentProps<"input">, "value" | "onChange" | "onBlur" | "onKeyDown"> & {
  value: string;
  onCommit: (text: string) => void;
}) {
  return <input type="text" {...rest} {...useDraft(value, onCommit)} />;
}
