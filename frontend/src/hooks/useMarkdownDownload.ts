import { useState } from "react";

import { downloadRunMarkdown } from "../api/client";

/** Downloads a run's model card; `error` is why the last attempt gave no file. */
export function useMarkdownDownload(runId: string): {
  download: () => Promise<void>;
  error: string | null;
} {
  const [error, setError] = useState<string | null>(null);
  const download = async () => {
    setError(null);
    try {
      await downloadRunMarkdown(runId);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  };
  return { download, error };
}
