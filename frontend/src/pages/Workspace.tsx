import { useCallback, useEffect, useRef, useState } from "react";
import { Link, useParams } from "react-router-dom";

import { Answer } from "../components/Answer";
import { CitationPane } from "../components/CitationPane";
import { DocumentRail } from "../components/DocumentRail";
import { Icon } from "../components/Icon";
import { api, ApiError } from "../lib/api";
import type { Citation, Message, Notebook } from "../lib/types";

export default function Workspace() {
  const { id = "" } = useParams();
  const [notebook, setNotebook] = useState<Notebook | null>(null);
  const [messages, setMessages] = useState<Message[]>([]);
  const [sessionId, setSessionId] = useState<string | undefined>();
  const [question, setQuestion] = useState("");
  const [asking, setAsking] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [picked, setPicked] = useState<Citation | null>(null);
  const bottom = useRef<HTMLDivElement>(null);

  const refreshNotebook = useCallback(() => {
    api.getNotebook(id).then(setNotebook).catch(() => undefined);
  }, [id]);

  useEffect(refreshNotebook, [refreshNotebook]);

  useEffect(() => {
    bottom.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [messages, asking]);

  const indexed = (notebook?.chunk_count ?? 0) > 0;

  async function ask(e: React.FormEvent) {
    e.preventDefault();
    const q = question.trim();
    if (!q || asking) return;

    setError(null);
    setQuestion("");
    setAsking(true);

    // Show the question immediately; the answer can take a while on CPU.
    const optimistic: Message = {
      id: `local-${Date.now()}`,
      ordinal: messages.length,
      role: "user",
      content: q,
      citations: [],
      meta: {},
      created_at: new Date().toISOString(),
    };
    setMessages((m) => [...m, optimistic]);

    try {
      const res = await api.ask(id, q, sessionId);
      setSessionId(res.session_id);
      setMessages((m) => [
        ...m,
        {
          id: res.message_id,
          ordinal: m.length,
          role: "assistant",
          content: res.answer,
          citations: res.citations,
          meta: { trace: res.trace, telemetry: res.telemetry },
          created_at: new Date().toISOString(),
        },
      ]);
    } catch (err) {
      setError(err instanceof ApiError ? err.message : String(err));
      setQuestion(q); // give the question back rather than losing it
      setMessages((m) => m.filter((x) => x.id !== optimistic.id));
    } finally {
      setAsking(false);
    }
  }

  return (
    <div className="work">
      <DocumentRail notebookId={id} onIndexChanged={refreshNotebook} />

      <main className="thread">
        <header className="thread__head">
          <div>
            <Link to="/" className="back">
              <Icon name="chevron" size={13} /> Notebooks
            </Link>
            <h2>{notebook?.title ?? "…"}</h2>
          </div>
          <p className="mono faint">
            {notebook?.chunk_count ?? 0} passages ·{" "}
            {notebook?.ready_count ?? 0}/{notebook?.document_count ?? 0} ready
          </p>
        </header>

        <div className="thread__scroll">
          {messages.length === 0 && (
            <div className="opening">
              <Icon name="search" size={26} />
              <h3>
                {indexed
                  ? "Ask something specific"
                  : "Add a document to begin"}
              </h3>
              <p className="dim">
                {indexed
                  ? "Precise questions retrieve better than broad ones. Every claim in the answer links back to the passage behind it."
                  : "Upload a PDF, DOCX, TXT or Markdown file on the left. Indexing runs locally and takes a moment."}
              </p>
            </div>
          )}

          {messages.map((m) => (
            <Answer key={m.id} message={m} onPickCitation={setPicked} />
          ))}

          {asking && (
            <article className="turn turn--answer">
              <p className="thinking">
                <span className="spin" />
                Retrieving, then reading the passages. A local model on CPU
                takes up to a minute.
              </p>
            </article>
          )}

          {error && (
            <p className="alert" role="alert">
              <Icon name="alert" size={15} />
              <span>{error}</span>
            </p>
          )}

          <div ref={bottom} />
        </div>

        <form className="composer" onSubmit={ask}>
          <textarea
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey) {
                e.preventDefault();
                ask(e);
              }
            }}
            placeholder={
              indexed
                ? "Ask about your documents…"
                : "Add a document first"
            }
            rows={1}
            disabled={!indexed || asking}
          />
          <button
            className="btn btn--primary composer__send"
            type="submit"
            disabled={!indexed || asking || !question.trim()}
          >
            <Icon name="send" size={16} />
            <span className="sr-only">Ask</span>
          </button>
        </form>
      </main>

      <CitationPane citation={picked} onClose={() => setPicked(null)} />
    </div>
  );
}
