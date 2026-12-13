import type { Citation } from "../lib/types";
import { Icon } from "./Icon";

export function CitationPane({
  citation,
  onClose,
}: {
  citation: Citation | null;
  onClose: () => void;
}) {
  if (!citation) {
    return (
      <aside className="pane pane--idle">
        <Icon name="quote" size={24} />
        <p className="dim">
          Click any citation to read the passage it came from, with the
          retrievers that surfaced it.
        </p>
      </aside>
    );
  }

  const entries = Object.entries(citation.retrievers ?? {});

  return (
    <aside className="pane">
      <div className="pane__head">
        <p className="eyebrow">Source {citation.marker}</p>
        <button className="pane__close" onClick={onClose} title="Close">
          <Icon name="chevron" size={16} />
        </button>
      </div>

      <h3 className="pane__doc">{citation.document_name}</h3>
      <p className="pane__loc mono faint">
        {citation.page_from === citation.page_to
          ? `page ${citation.page_from}`
          : `pages ${citation.page_from}–${citation.page_to}`}
        {" · "}
        fused score {citation.score.toFixed(5)}
      </p>

      <blockquote className="pane__quote">{citation.snippet}</blockquote>

      {!!entries.length && (
        <div className="pane__ranks">
          <p className="eyebrow">Found by</p>
          <ul>
            {entries.map(([name, rank]) => (
              <li key={name}>
                <span className="mono">{name}</span>
                <span className="faint mono">rank {rank}</span>
              </li>
            ))}
          </ul>
          <p className="pane__note faint">
            Ranks from each retriever before fusion. A passage several
            retrievers rank highly outranks one a single retriever loves.
          </p>
        </div>
      )}
    </aside>
  );
}
