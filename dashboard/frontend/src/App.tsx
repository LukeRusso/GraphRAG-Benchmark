import { useEffect, useState } from 'react';
import { loadDashboard } from './api';
import type { DashboardData } from './api';
import Overview from './pages/Overview';
import Scores from './pages/Scores';
import Runs from './pages/Runs';
import Artifacts from './pages/Artifacts';

type PageId = 'overview' | 'scores' | 'runs' | 'artifacts';

const EMPTY: DashboardData = {
  hosts: [],
  jobs: [],
  scores: [],
  results: [],
  artifacts: [],
  missing: [],
};

const TABS: Array<{ id: PageId; label: string }> = [
  { id: 'overview', label: 'Overview' },
  { id: 'scores', label: 'Scores' },
  { id: 'runs', label: 'Runs' },
  { id: 'artifacts', label: 'Artifacts' },
];

export default function App() {
  const [page, setPage] = useState<PageId>('overview');
  const [data, setData] = useState<DashboardData>(EMPTY);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    let cancelled = false;
    loadDashboard()
      .then((loaded) => {
        if (!cancelled) {
          setData(loaded);
          setLoading(false);
        }
      })
      .catch(() => {
        // loadDashboard already degrades per-bundle; this is a last-resort guard.
        if (!cancelled) {
          setData({ ...EMPTY, missing: ['hosts.json', 'jobs.json', 'scores.json', 'results.json', 'artifacts.json'] });
          setLoading(false);
        }
      });
    return () => {
      cancelled = true;
    };
  }, []);

  return (
    <div className="app">
      <header className="app-header">
        <div>
          <h1>Bench Dashboard</h1>
          <p className="subtitle">
            Aggregated bench results — static view over the aggregator JSON export in{' '}
            <code>./data/</code>. Nothing here is a source of truth; per-host records are.
          </p>
        </div>
        <nav className="tabs" aria-label="Dashboard pages">
          {TABS.map((tab) => (
            <button
              key={tab.id}
              type="button"
              className={page === tab.id ? 'tab tab-active' : 'tab'}
              aria-pressed={page === tab.id}
              onClick={() => setPage(tab.id)}
            >
              {tab.label}
            </button>
          ))}
        </nav>
      </header>

      {loading && <p className="empty-note">Loading dashboard data…</p>}

      {!loading && data.missing.length > 0 && (
        <p className="missing-note" role="status">
          no data yet — run aggregator (missing: {data.missing.join(', ')}). Showing empty
          states for those views.
        </p>
      )}

      {!loading && page === 'overview' && <Overview data={data} />}
      {!loading && page === 'scores' && <Scores data={data} />}
      {!loading && page === 'runs' && <Runs data={data} />}
      {!loading && page === 'artifacts' && <Artifacts data={data} />}

      <footer className="app-footer">
        <span>Bench dashboard frontend · data: hosts / jobs / scores / results / artifacts JSON</span>
      </footer>
    </div>
  );
}
