import { useState } from "react";

import { downloadRunMarkdown } from "../api/client";

/** Downloads a run's model card; `error` is why the last attempt gave no file.
 *  It is the run's own: with another `runId` it is gone. */
export function useMarkdownDownload(runId: string): {
  download: () => Promise<void>;
  error: string | null;
} {
  const [failure, setFailure] = useState<{ runId: string; message: string } | null>(null);
  // Dropped and not just hidden, or coming back to the run would show it again.
  // A download still in flight when the run changed ends here too.
  if (failure && failure.runId !== runId) setFailure(null);
  const download = async () => {
    setFailure(null);
    try {
      await downloadRunMarkdown(runId);
    } catch (e) {
      setFailure({ runId, message: e instanceof Error ? e.message : String(e) });
    }
  };
  return { download, error: failure?.runId === runId ? failure.message : null };
}
