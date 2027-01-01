import { useEffect, useRef } from "react";

import { trapTarget } from "../lib/dataset-lab";
import { focusables } from "../lib/focusables";

/** The focus and the keyboard of a sheet laid over the page: focus goes in on
 *  open and back to the opener on close, Escape closes and Tab wraps inside.
 *
 *  `sheetRef` goes on the element with `role="dialog"` and `closeRef` on its
 *  close button, which takes the focus. `escape: false` leaves the key to
 *  something else on screen. */
export function useSheetDialog({
  open,
  onClose,
  escape = true,
}: {
  open: boolean;
  onClose: () => void;
  escape?: boolean;
}) {
  const sheetRef = useRef<HTMLDivElement>(null);
  const closeRef = useRef<HTMLButtonElement>(null);
  const onCloseRef = useRef(onClose);

  useEffect(() => {
    onCloseRef.current = onClose;
  }, [onClose]);

  // Focus moves in on open and back to the opener on close.
  useEffect(() => {
    if (!open) return;
    const opener = document.activeElement instanceof HTMLElement ? document.activeElement : null;
    closeRef.current?.focus();
    return () => {
      if (opener && opener.isConnected) opener.focus();
    };
  }, [open]);

  // Escape closes and Tab wraps inside. On `window`, after `document`: a dialog
  // or a menu open on top listens there and takes the key first.
  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.defaultPrevented) return;
      if (e.key === "Escape") {
        // `escape` is read here and not from a ref: the key that closes what
        // held it must not close the sheet in the same press.
        if (!escape) return;
        e.preventDefault();
        onCloseRef.current();
        return;
      }
      const sheet = sheetRef.current;
      if (e.key !== "Tab" || !sheet) return;
      const active = document.activeElement;
      // A dialog above this one keeps its own focus.
      const dialog = active?.closest('[aria-modal="true"]');
      if (dialog && dialog !== sheet) return;
      const items = focusables(sheet);
      const index = active instanceof HTMLElement ? items.indexOf(active) : -1;
      const target = trapTarget(index, items.length, e.shiftKey);
      if (target !== null) {
        e.preventDefault();
        items[target].focus();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open, escape]);

  return { sheetRef, closeRef };
}
