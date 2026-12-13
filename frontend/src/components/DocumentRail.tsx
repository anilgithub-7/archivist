import { useCallback, useEffect, useRef, useState } from "react";

import { api } from "../lib/api";
import type { Document, DocStatus } from "../lib/types";
import { Icon } from "./Icon";

const LABEL: Record<DocStatus, string> = {
  pending: "Queued",
  parsing: "Reading",
  embedding: "Indexing",
  ready: "Ready",
  failed: "Failed",
};

function bytes(n: number): string {
  if (n < 1024) return `${n} B`;
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(0)} KB`;
  return `${(n / 1024 / 1024).toFixed(1)} MB`;
}

export function DocumentRail({
  notebookId,
  onIndexChanged,
}: {
  notebookId: string;
  onIndexChanged: () => void;
}) {
  const [docs, setDocs] = useState<Document[]>([]);
  const [uploading, setUploading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const input = useRef<HTMLInputElement>(null);

  const load = useCallback(async () => {
    try {
      setDocs(await api.listDocuments(notebookId));
    } catch {
      /* a transient list failure should not clear the rail */
    }
  }, [notebookId]);

  useEffect(() => {
    load();
  }, [load]);

  // Poll only while something is mid-ingestion. Ingestion on CPU takes tens of
  // seconds, so a steady 2s poll while work is outstanding is cheap; polling
  // forever when nothing is happening is not.
  const busy = docs.some((d) => d.status !== "ready" && d.status !== "failed");
  useEffect(() => {
    if (!busy) return;
    const t = setInterval(() => {
      load().then(onIndexChanged);
    }, 2000);
    return () => clearInterval(t);
  }, [busy, load, onIndexChanged]);

  async function upload(files: FileList | null) {
    if (!files?.length) return;
    setError(null);
    setUploading(true);
    try {
      for (const f of Array.from(files)) {
        await api.uploadDocument(notebookId, f);
      }
      await load();
      onIndexChanged();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setUploading(false);
      if (input.current) input.current.value = "";
    }
  }

  async function remove(d: Document) {
    if (!confirm(`Remove "${d.filename}" from this notebook?`)) return;
    await api.deleteDocument(notebookId, d.id);
    await load();
    onIndexChanged();
  }

  return (
    <aside className="rail">
      <div className="rail__head">
        <p className="eyebrow">Sources</p>
        <span className="mono faint">{docs.length}</span>
      </div>

      <label
        className={`drop ${uploading ? "drop--busy" : ""}`}
        onDragOver={(e) => e.preventDefault()}
        onDrop={(e) => {
          e.preventDefault();
          upload(e.dataTransfer.files);
        }}
      >
        <input
          ref={input}
          type="file"
          multiple
          accept=".pdf,.docx,.txt,.md,.markdown"
          onChange={(e) => upload(e.target.files)}
          hidden
        />
        <Icon name="upload" size={18} />
        <span>{uploading ? "Uploading…" : "Drop files or browse"}</span>
        <small className="faint">PDF, DOCX, TXT, MD · 50 MB max</small>
      </label>

      {error && (
        <p className="alert alert--tight" role="alert">
          <Icon name="alert" size={14} />
          <span>{error}</span>
        </p>
      )}

      <ul className="docs">
        {docs.map((d) => (
          <li key={d.id} className={`doc doc--${d.status}`}>
            <Icon name="file" size={15} className="doc__icon" />
            <div className="doc__main">
              <span className="doc__name" title={d.filename}>
                {d.filename}
              </span>
              <span className="doc__meta mono faint">
                {d.status === "ready"
                  ? `${d.page_count}p · ${d.chunk_count} passages`
                  : LABEL[d.status]}
                {d.status === "ready" && ` · ${bytes(d.size_bytes)}`}
              </span>
              {d.status === "failed" && d.error && (
                <span className="doc__err">{d.error}</span>
              )}
            </div>
            {d.status !== "ready" && d.status !== "failed" && (
              <span className="spin" aria-label="processing" />
            )}
            <button
              className="doc__kill"
              onClick={() => remove(d)}
              title="Remove document"
            >
              <Icon name="trash" size={13} />
            </button>
          </li>
        ))}
      </ul>
    </aside>
  );
}
