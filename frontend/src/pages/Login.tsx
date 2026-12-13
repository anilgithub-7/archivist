import { useState } from "react";

import { Icon } from "../components/Icon";
import { useAuth } from "../hooks/useAuth";
import { ApiError } from "../lib/api";

export default function Login() {
  const { login, signup } = useAuth();
  const [mode, setMode] = useState<"login" | "signup">("login");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [name, setName] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const isSignup = mode === "signup";

  async function submit(e: React.FormEvent) {
    e.preventDefault();
    setError(null);
    setBusy(true);
    try {
      if (isSignup) await signup(email, password, name);
      else await login(email, password);
    } catch (err) {
      setError(
        err instanceof ApiError ? err.message : "Something went wrong.",
      );
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="auth">
      <aside className="auth__pitch">
        <div className="auth__mark">
          <Icon name="book" size={22} />
          <span>Archivist</span>
        </div>
        <h1>
          Ask your own
          <br />
          documents.
        </h1>
        <p className="auth__lede">
          Upload what you have. Get answers with citations back to the exact
          page. Nothing leaves this machine — parsing, embeddings, retrieval
          and the model all run locally.
        </p>
        <dl className="auth__specs">
          <div>
            <dt>Retrieval</dt>
            <dd>Dense + BM25 + TF-IDF, rank-fused</dd>
          </div>
          <div>
            <dt>Models</dt>
            <dd>Ollama locally, vLLM when you have a GPU</dd>
          </div>
          <div>
            <dt>Sessions</dt>
            <dd>PASETO v4.local, encrypted claims</dd>
          </div>
        </dl>
      </aside>

      <main className="auth__panel">
        <form className="auth__form" onSubmit={submit}>
          <p className="eyebrow">{isSignup ? "New account" : "Welcome back"}</p>
          <h2>{isSignup ? "Create your archive" : "Sign in"}</h2>

          {isSignup && (
            <label className="field">
              <span>Name</span>
              <input
                value={name}
                onChange={(e) => setName(e.target.value)}
                required
                autoComplete="name"
                placeholder="Anil Thapa"
              />
            </label>
          )}

          <label className="field">
            <span>Email</span>
            <input
              type="email"
              value={email}
              onChange={(e) => setEmail(e.target.value)}
              required
              autoComplete="email"
              placeholder="you@example.com"
            />
          </label>

          <label className="field">
            <span>Password</span>
            <input
              type="password"
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              required
              minLength={isSignup ? 10 : 1}
              autoComplete={isSignup ? "new-password" : "current-password"}
              placeholder={isSignup ? "At least 10 characters" : ""}
            />
            {isSignup && (
              <small className="field__hint">
                Hashed with Argon2id. Ten characters minimum.
              </small>
            )}
          </label>

          {error && (
            <p className="alert" role="alert">
              <Icon name="alert" size={15} />
              <span>{error}</span>
            </p>
          )}

          <button className="btn btn--primary" type="submit" disabled={busy}>
            {busy ? "Working…" : isSignup ? "Create account" : "Sign in"}
          </button>

          <p className="auth__switch">
            {isSignup ? "Already have an account?" : "No account yet?"}{" "}
            <button
              type="button"
              className="link"
              onClick={() => {
                setMode(isSignup ? "login" : "signup");
                setError(null);
              }}
            >
              {isSignup ? "Sign in" : "Create one"}
            </button>
          </p>
        </form>
      </main>
    </div>
  );
}
