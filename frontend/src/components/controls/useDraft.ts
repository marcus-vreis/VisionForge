import { useState } from "react";

/**
 * Text being typed into a field whose value is read out of it (a number, a
 * list). The value is taken on leaving the field or on Enter, like NumberField:
 * read at each key, "0." is already 0 and "a," already ["a"], and redrawing
 * that erases the point or the comma just typed.
 *
 * `value` is the text of what the form holds; `commit` gets the edited text.
 */
export function useDraft(value: string, commit: (text: string) => void) {
  const [draft, setDraft] = useState<string | null>(null);
  return {
    value: draft ?? value,
    onChange: (e: React.ChangeEvent<HTMLInputElement>) => setDraft(e.target.value),
    onBlur: () => {
      if (draft === null) return;
      setDraft(null);
      if (draft !== value) commit(draft);
    },
    onKeyDown: (e: React.KeyboardEvent<HTMLInputElement>) => {
      if (e.key === "Enter") e.currentTarget.blur();
    },
  };
}
