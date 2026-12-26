import { useMemo, useState } from 'react';
import { sortUnique, tokensFromParams } from '../api';
import type { DashboardData } from '../api';
import { dash, formatElapsed, formatNumber, formatTimestamp } from '../format';

const ALL = '';

function timestampValue(iso: string | null): number {
  if (!iso) return Number.NEGATIVE_INFINITY;
  const t = new Date(iso).getTime();
  return Number.isNaN(t) ? Number.NEGATIVE_INFINITY : t;
}

export default function Runs({ data }: { data: DashboardData }) {
  const [host, setHost] = useState(ALL);
  const [state, setState] = useState(ALL);

  const hostOptions = useMemo(() => sortUnique(data.jobs.map((j) => j.host)), [data.jobs]);
  const stateOptions = useMemo(() => sortUnique(data.jobs.map((j) => j.state)), [data.jobs]);

  const rows = useMemo(() => {
    const filtered = data.jobs.filter(
      (j) => (host === ALL || j.host === host) && (state === ALL || j.state === state),
    );
    return [...filtered].sort(
      (a, b) => timestampValue(b.finished_at) - timestampValue(a.finished_at),
    );
  }, [data.jobs, host, state]);

  const totals = useMemo(() => {
    let elapsed = 0;
    let tokens = 0;
    let tokenRows = 0;
    for (const job of rows) {
      if (job.elapsed_s !== null && job.elapsed_s !== undefined) elapsed += job.elapsed_s;
      const jobTokens = tokensFromParams(job.params_json);
      if (jobTokens !== null) {
        tokens += jobTokens;
        tokenRows += 1;
      }
    }
    return { elapsed, tokens, tokenRows, hasTokens: tokenRows > 0 };
  }, [rows]);

  const colSpan = totals.hasTokens ? 11 : 10;

  return (
    <div>
      <h2>Runs</h2>
      <div className="filters">
        <label className="filter-field">
          <span>Host</span>
          <select value={host} onChange={(e) => setHost(e.target.value)}>
            <option value={ALL}>All</option>
            {hostOptions.map((opt) => (
              <option key={opt} value={opt}>
                {opt}
              </option>
            ))}
          </select>
        </label>
        <label className="filter-field">
          <span>State</span>
          <select value={state} onChange={(e) => setState(e.target.value)}>
            <option value={ALL}>All</option>
            {stateOptions.map((opt) => (
              <option key={opt} value={opt}>
                {opt}
              </option>
            ))}
          </select>
        </label>
      </div>

      {data.jobs.length === 0 ? (
        <p className="empty-note">No runs yet — run aggregator</p>
      ) : rows.length === 0 ? (
        <p className="empty-note">No runs match these filters.</p>
      ) : (
        <div className="table-scroll">
          <table className="runs-table">
            <thead>
              <tr>
                <th>Host</th>
                <th>Kind</th>
                <th>Corpus</th>
                <th>Arm</th>
                <th>Mode</th>
                <th>State</th>
                <th>Elapsed</th>
                {totals.hasTokens && <th>Tokens</th>}
                <th>Attempts</th>
                <th>Exit</th>
                <th>Finished</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((job) => {
                const jobTokens = tokensFromParams(job.params_json);
                return (
                  <tr key={`${job.host}/${job.job_id}`}>
                    <td>{job.host}</td>
                    <td>{dash(job.kind)}</td>
                    <td>{dash(job.corpus)}</td>
                    <td>{dash(job.arm)}</td>
                    <td>{dash(job.mode)}</td>
                    <td>
                      <span className={`state-label state-${job.state.toLowerCase()}`}>
                        {job.state}
                      </span>
                    </td>
                    <td>{formatElapsed(job.elapsed_s)}</td>
                    {totals.hasTokens && <td>{formatNumber(jobTokens)}</td>}
                    <td>{dash(job.attempts)}</td>
                    <td>{dash(job.exit_code)}</td>
                    <td>{formatTimestamp(job.finished_at)}</td>
                  </tr>
                );
              })}
            </tbody>
            <tfoot>
              <tr>
                <td colSpan={colSpan}>
                  {rows.length} run{rows.length === 1 ? '' : 's'} · total elapsed{' '}
                  <strong>{formatElapsed(totals.elapsed)}</strong>
                  {totals.hasTokens && (
                    <>
                      {' '}
                      · total tokens <strong>{formatNumber(totals.tokens)}</strong> (from{' '}
                      {totals.tokenRows} run{totals.tokenRows === 1 ? '' : 's'} carrying token
                      counts in params)
                    </>
                  )}
                </td>
              </tr>
            </tfoot>
          </table>
        </div>
      )}
    </div>
  );
}
