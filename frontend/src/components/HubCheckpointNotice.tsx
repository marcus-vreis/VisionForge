import { useT } from "../i18n/useT";

// The server takes local paths and credentials only out of a pickled checkpoint
// (core/hub_export.py); .onnx and .safetensors go as they were saved.
const REWRITTEN = /\.(pt|pth)$/;

/** Say what the Hub package does to the checkpoint in `files` before it is sent. */
export function HubCheckpointNotice({ files }: { files: string[] }) {
  const t = useT();
  const rewritten = files.some((file) => REWRITTEN.test(file));
  return <p role="note">{rewritten ? t.hub.checkpointWarning : t.hub.checkpointAsSaved}</p>;
}
