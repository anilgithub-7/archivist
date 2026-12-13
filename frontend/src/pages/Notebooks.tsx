import { useCallback, useEffect, useState } from "react";
import { Link, useNavigate } from "react-router-dom";

import { Icon } from "../components/Icon";
import { api, ApiError } from "../lib/api";
import type { Notebook } from "../lib/types";

export default function Notebooks() {
  const [notebooks, setNotebooks] = useState<Notebook[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [creating, setCreating] = useState(false);
  const [title, setTitle] = useState("");
  const navigate = useNavigate();

  const load = useCallback(() => {
    api
      .listNotebooks()
      .then(setNotebooks)
      .catch((e) => setError(e instanceof ApiError ? e.message : String(e)));
  }, []);

  useEffect(load, [load]);

  async function create(e: React.FormEvent) {
    e.preventDefault();
    if (!title.trim()) return;
    try {
      const nb = await api.createNotebook(title.trim());
      navigate(`/n/${nb.id}`);
    } catch (err) {
      setError(err instanceof ApiError ? err.message : String(err));
    }
  }

  async function remove(id: string, name: string) {
    if (!confirm(`Delete "${name}" and everything in it? This cannot be undone.`))
      return;
    await api.deleteNotebook(id);
    load();
  }

  return (
    <div className="shelf">
      <header className="shelf__head">
        <div>
          <p className="eyebrow">Your archive</p>
          <h1>Notebooks</h1>
        </div>
        <button
          className="btn btn--primary"
          onClick={() => setCreating((v) => !v)}
        >
          <Icon name="plus" size={15} />
          New notebook
        </button>
      </header>

      {creating && (
        <form className="shelf__new" onSubmit={create}>
          <input
            autoFocus
            value={title}
            onChange={(e) => setTitle(e.target.value)}
            placeholder="What is this collection about?"
            maxLength={200}
          />
          <button className="btn btn--primary" type="submit">
            Create
          </button>
          <button
            className="btn"
            type="button"
            onClick={() => {
              setCreating(false);
              setTitle("");
            }}
          >
            Cancel
          </button>
        </form>
      )}

      {error && (
        <p className="alert" role="alert">
          <Icon name="alert" size={15} />
          <span>{error}</span>
        </p>
      )}

      {notebooks === null && <p className="dim">Loading…</p>}

      {notebooks?.length === 0 && (
        <div className="empty">
          <Icon name="book" size={28} />
          <h3>Nothing filed yet</h3>
          <p className="dim">
            A notebook is a set of documents you can question together. It is
            also the retrieval boundary — sources never leak between notebooks.
          </p>
        </div>
      )}

      <ul className="cards">
        {notebooks?.map((nb) => (
          <li key={nb.id} className="card">
            <Link to={`/n/${nb.id}`} className="card__body">
              <h3>{nb.title}</h3>
              {nb.description && <p className="dim">{nb.description}</p>}
              <dl className="card__stats mono">
                <div>
                  <dt>Docs</dt>
                  <dd>{nb.document_count ?? 0}</dd>
                </div>
                <div>
                  <dt>Ready</dt>
                  <dd>{nb.ready_count ?? 0}</dd>
                </div>
                <div>
                  <dt>Passages</dt>
                  <dd>{nb.chunk_count ?? 0}</dd>
                </div>
              </dl>
            </Link>
            <button
              className="card__kill"
              title="Delete notebook"
              onClick={() => remove(nb.id, nb.title)}
            >
              <Icon name="trash" size={15} />
            </button>
          </li>
        ))}
      </ul>
    </div>
  );
}
