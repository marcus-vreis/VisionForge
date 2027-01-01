/** An identity for the rows of an editor over an object whose keys the user
 *  renames. The key cannot be it: renaming would make another row of it, and
 *  the page would drop the field being typed into. */

export interface NamedRow {
  id: number;
  name: string;
}

/** The rows for `names`, in that order: a name already there keeps its id, a
 *  new one gets an id no row has. The same array when nothing changed. */
export function rowsFor(rows: NamedRow[], names: readonly string[]): NamedRow[] {
  if (rows.length === names.length && rows.every((row, i) => row.name === names[i])) return rows;
  const ids = new Map(rows.map((row) => [row.name, row.id]));
  let next = Math.max(-1, ...rows.map((row) => row.id)) + 1;
  return names.map((name) => ({ name, id: ids.get(name) ?? next++ }));
}

/** `rows` with one of them renamed, its id kept. */
export function renamedRow(rows: NamedRow[], from: string, to: string): NamedRow[] {
  return rows.map((row) => (row.name === from ? { ...row, name: to } : row));
}
