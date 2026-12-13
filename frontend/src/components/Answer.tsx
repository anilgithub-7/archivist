import type { Citation, Message } from "../lib/types";
import { Icon } from "./Icon";

// Render [n] markers as interactive superscripts tied to the citation list.
// This is the whole point of the interface: a claim you can click through to
// the passage it came from.
function withMarkers(
  text: string,
  citations: Citation[],
  onPick: (c: Citation) => void,
) {
  const byMarker = new Map(citations.map((c) => [c.marker, c]));
  const parts = text.split(/(\[\d{1,2}\])/g);

  return parts.map((part, i) => {
    const m = /^\[(\d{1,2})\]$/.exec(part);
    if (!m) return <span key={i}>{part}</span>;
    const cite = byMarker.get(Number(m[1]));
    if (!cite) {
      // A marker with no matching source was dropped server-side; show it as
      // plain text rather than a dead link.
      return (
        <span key={i} className="faint">
          {part}
        </span>
      );
    }
    return (
      <button
        key={i}
        className="marker"
        onClick={() => onPick(cite)}
        title={`${cite.document_name}, page ${cite.page_from}`}
      >
        {cite.marker}
      </button>
    );
  });
}

export function Answer({
  message,
  onPickCitation,
}: {
  message: Message;
  onPickCitation: (c: Citation) => void;
}) {
  if (message.role === "user") {
    return (
      <article className="turn turn--ask">
        <p>{message.content}</p>
      </article>
    );
  }

  const t = message.meta?.telemetry;
  const tr = message.meta?.trace;

  return (
    <article className="turn turn--answer">
      <div className="turn__body">
        {message.content.split(/\n{2,}/).map((para, i) => (
          <p key={i}>
            {withMarkers(para, message.citations ?? [], onPickCitation)}
          </p>
        ))}
      </div>

      {!!message.citations?.length && (
        <ol className="cites">
          {message.citations.map((c) => (
            <li key={c.chunk_id}>
              <button className="cites__item" onClick={() => onPickCitation(c)}>
                <span className="cites__n mono">{c.marker}</span>
                <span className="cites__doc">
                  {c.document_name}
                  <span className="faint">
                    {" "}
                    ·{" "}
                    {c.page_from === c.page_to
                      ? `p.${c.page_from}`
                      : `pp.${c.page_from}–${c.page_to}`}
                  </span>
                </span>
              </button>
            </li>
          ))}
        </ol>
      )}

      {(t || tr) && (
        <details className="trace">
          <summary>
            <Icon name="layers" size={13} />
            How this answer was found
          </summary>
          <div className="trace__grid mono">
            {tr && (
              <>
                <span className="faint">retrieved</span>
                <span>
                  dense {tr.counts?.dense ?? 0} · bm25 {tr.counts?.bm25 ?? 0} ·
                  tfidf {tr.counts?.tfidf ?? 0} → fused {tr.counts?.fused ?? 0} →
                  final {tr.counts?.final ?? 0}
                </span>
                <span className="faint">latency</span>
                <span>
                  embed {tr.dense_ms}ms · lexical {tr.lexical_ms}ms · fuse{" "}
                  {tr.fusion_ms}ms · rerank {tr.rerank_ms}ms ={" "}
                  <strong>{tr.total_ms}ms</strong>
                </span>
                <span className="faint">reranker</span>
                <span>{tr.reranker}</span>
              </>
            )}
            {t && (
              <>
                <span className="faint">grounding</span>
                <span>
                  {t.grounded ? (
                    <span className="ok">
                      <Icon name="check" size={12} /> {t.cited} of {t.sources}{" "}
                      sources cited
                    </span>
                  ) : (
                    <span className="warn">
                      <Icon name="alert" size={12} /> no citations — treat with
                      care
                    </span>
                  )}
                  {!!t.invented_markers && (
                    <span className="bad">
                      {" "}
                      · {t.invented_markers} invented marker(s) dropped
                    </span>
                  )}
                </span>
                <span className="faint">model</span>
                <span>{t.model}</span>
              </>
            )}
          </div>
        </details>
      )}
    </article>
  );
}
