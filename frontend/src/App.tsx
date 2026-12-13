import { Navigate, Route, Routes } from "react-router-dom";

import { Icon } from "./components/Icon";
import { AuthProvider, useAuth } from "./hooks/useAuth";
import { useTheme } from "./hooks/useTheme";
import Login from "./pages/Login";
import Notebooks from "./pages/Notebooks";
import Workspace from "./pages/Workspace";

function Chrome() {
  const { user, logout } = useAuth();
  const { theme, toggle } = useTheme();

  return (
    <div className="app">
      <nav className="top">
        <a className="top__mark" href="/">
          <Icon name="book" size={18} />
          <span>Archivist</span>
        </a>
        <div className="top__right">
          <span className="faint">{user?.display_name}</span>
          <button
            className="icon-btn"
            onClick={toggle}
            title={theme === "light" ? "Dark mode" : "Light mode"}
          >
            <Icon name={theme === "light" ? "moon" : "sun"} size={16} />
          </button>
          <button className="icon-btn" onClick={logout} title="Sign out">
            <Icon name="logout" size={16} />
          </button>
        </div>
      </nav>

      <Routes>
        <Route path="/" element={<Notebooks />} />
        <Route path="/n/:id" element={<Workspace />} />
        <Route path="*" element={<Navigate to="/" replace />} />
      </Routes>
    </div>
  );
}

function Gate() {
  const { user, loading } = useAuth();
  // Hold the shell until the stored refresh token has been tried, so a reload
  // does not flash the login screen at an already-signed-in user.
  if (loading) return <div className="boot" />;
  return user ? <Chrome /> : <Login />;
}

export default function App() {
  // useTheme runs inside Chrome, but the attribute must exist before paint.
  useTheme();
  return (
    <AuthProvider>
      <Gate />
    </AuthProvider>
  );
}
