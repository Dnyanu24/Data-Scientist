import { useAuth } from '../contexts/AuthContext';

export default function SettingsPage() {
  const { user } = useAuth();
  return (
    <div className="page-body">
      <div className="page-header"><h1 className="page-title">Settings</h1></div>
      <div className="grid-2">
        <section className="card">
          <h2 className="card-title">Account</h2>
          <p>{user?.full_name || user?.username}</p>
          <p>{user?.email}</p>
        </section>
        <section className="card">
          <h2 className="card-title">AI provider</h2>
          <p>The backend reads provider settings from its environment at startup.</p>
          <p>Set <code>LLM_PROVIDER</code> to <code>openai</code>, <code>gemini</code> or <code>local</code> and configure the corresponding API key or local server URL there.</p>
        </section>
      </div>
    </div>
  );
}
