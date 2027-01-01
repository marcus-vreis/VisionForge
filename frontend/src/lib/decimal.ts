/** The number a whole text writes, with a point or the decimal comma a
 *  Portuguese form is typed with; NaN when it is not one. Only for a field of
 *  one value: in a list the comma separates. An empty text reads as 0, so a
 *  caller that tells "empty" apart asks first. */
export function decimalOf(text: string): number {
  return Number(text.trim().replace(",", "."));
}
