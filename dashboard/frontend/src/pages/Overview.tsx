import { useMemo } from 'react';
import type { DashboardData, JobRow } from '../api';
import { dash, formatTimestamp } from '../format';

// A queue snapshot older than this (or absent) is badged stale. Sync
// cadence is a few hours at most, so 6h distinguishes "due a refresh"
// from present-data without crying wolf on every idle host.
const STALE_MS = 6 * 60 * 60 * 1000;

type CellStatus = 'done' | 'failed' | 'running' | 'pending' | 'missing';

const DONE_STATES = new Set(['done', 'completed', 'complete', 'succeeded', 'success', 'ok']);
const FAILED_STATES = new Set(['failed', 'fail', 'error', 'errored', 'cancelled', 'canceled']);
const RUNNING_STATES = new Set(['running', 'in_progress', 'in-progress']);
const PENDING_STATES = new Set(['pending', 'queued', 'waiting', 'ready', 'not_started']);

function classifyState(state: string): CellStatus | 'other' {
  const s = state.toLowerCase();
  if (DONE_STATES.has(s)) return 'done';
  if (FAILED_STATES.has(s)) return 'failed';
  if (RUNNING_STATES.has(s)) return 'running';
  if (PENDING_STATES.has(s)) return 'pending';
  return 'other';
}

function cellStatus(jobs: JobRow[], hasResults: boolean | null): CellStatus {
  const seen = new Set<CellStatus | 'other'>(jobs.map((j) => classifyState(j.state)));
  if (seen.has('running')) return 'running';
  if (seen.has('done')) return 'done';
  if (seen.has('failed')) return 'failed';
  if (seen.has('pending') || seen.has('other')) return 'pending';
  if (hasResults === true) return 'done';
  return 'missing';
}

interface HostCardProps {
  data: DashboardData;
}

function isStale(fetchedAt: string | null, now: number): boolean {
  if (!fetchedAt) return true;
  const t = new Date(fetchedAt).getTime();
  if (Number.isNaN(t)) return true;
  return now - t > STALE_MS;
}

function HostCards({ data }: HostCardProps) {
  const now = Date.now();
  const jobsByHost = useMemo(() => {
    const map = new Map<string, JobRow[]>();
    for (const job of data.jobs) {
      const list = map.get(job.host) ?? [];
      list.push(job);
      map.set(job.host, list);
    }
    return map;
  }, [data.jobs]);

  const hostNames = useMemo(() => {
    const names = new Set<string>(data.hosts.map((h) => h.name));
    for (const job of data.jobs) names.add(job.host);
    return [...names].sort((a, b) => a.localeCompare(b));
  }, [data.hosts, data.jobs]);

  if (hostNames.length === 0) {
    return <p className="empty-note">No hosts yet — run aggregator</p>;
  }

  return (
    <div className="card-grid">
      {hostNames.map((name) => {
        const host = data.hosts.find((h) => h.name === name);
        const jobs = jobsByHost.get(name) ?? [];
        const counts = new Map<string, number>();
        for (const job of jobs) counts.set(job.state, (counts.get(job.state) ?? 0) + 1);
        const running = jobs.filter((j) => classifyState(j.state) === 'running');
        const stale = host ? isStale(host.queue_fetched_at, now) : true;
        return (
          <section key={name} className="card" aria-label={`Host ${name}`}>
            <div className="card-head">
              <h3>{name}</h3>
              <span className={`badge ${stale ? 'badge-stale' : 'badge-fresh'}`}>
                {stale ? 'stale' : 'fresh'}
              </span>
            </div>
            <dl className="card-facts">
              <div>
                <dt>Kind</dt>
                <dd>{dash(host?.kind)}</dd>
              </div>
              <div>
                <dt>Queue fetched</dt>
                <dd>{formatTimestamp(host?.queue_fetched_at)}</dd>
              </div>
              <div>
                <dt>Generated</dt>
                <dd>{formatTimestamp(host?.generated_at)}</dd>
              </div>
            </dl>
            <div className="state-counts">
              {counts.size === 0 ? (
                <span className="muted">no jobs</span>
              ) : (
                [...counts.entries()]
                  .sort((a, b) => a[0].localeCompare(b[0]))
                  .map(([state, count]) => (
                    <span key={state} className="state-chip">
                      {state}: <strong>{count}</strong>
                    </span>
                  ))
              )}
            </div>
            {running.length > 0 && (
              <p className="running-line">
                Running:{' '}
                {running.map((j) => `${dash(j.corpus)}/${dash(j.arm)}/${dash(j.mode)}`).join(', ')}
              </p>
            )}
          </section>
        );
      })}
    </div>
  );
}

function StatusMatrix({ data }: HostCardProps) {
  const { modes, rowKeys, statusByCell } = useMemo(() => {
    const modeSet = new Set<string>();
    const combos = new Map<string, { corpus: string; arm: string }>();

    for (const job of data.jobs) {
      if (!job.corpus) continue;
      modeSet.add(job.mode ?? '—');
      combos.set(`${job.corpus}\u0000${job.arm ?? '—'}`, {
        corpus: job.corpus,
        arm: job.arm ?? '—',
      });
    }
    for (const result of data.results) {
      modeSet.add(result.mode);
      combos.set(`${result.corpus}\u0000${result.arm_hint ?? '—'}`, {
        corpus: result.corpus,
        arm: result.arm_hint ?? '—',
      });
    }

    const jobKey = (corpus: string, arm: string, mode: string) =>
      `${corpus}\u0000${arm}\u0000${mode}`;
    const jobsByCell = new Map<string, JobRow[]>();
    for (const job of data.jobs) {
      if (!job.corpus) continue;
      const k = jobKey(job.corpus, job.arm ?? '—', job.mode ?? '—');
      const list = jobsByCell.get(k) ?? [];
      list.push(job);
      jobsByCell.set(k, list);
    }
    const resultsByCell = new Map<string, boolean>();
    for (const result of data.results) {
      const k = jobKey(result.corpus, result.arm_hint ?? '—', result.mode);
      const prev = resultsByCell.get(k);
      resultsByCell.set(k, (prev ?? false) || result.has_results_json);
    }

    const modesList = [...modeSet].sort((a, b) => a.localeCompare(b));
    const rows = [...combos.values()].sort(
      (a, b) => a.corpus.localeCompare(b.corpus) || a.arm.localeCompare(b.arm),
    );
    const cells = new Map<string, CellStatus>();
    for (const row of rows) {
      for (const mode of modesList) {
        const k = jobKey(row.corpus, row.arm, mode);
        cells.set(k, cellStatus(jobsByCell.get(k) ?? [], resultsByCell.get(k) ?? null));
      }
    }
    return { modes: modesList, rowKeys: rows, statusByCell: cells };
  }, [data.jobs, data.results]);

  if (rowKeys.length === 0) {
    return (
      <>
        <h2>Status matrix</h2>
        <p className="empty-note">No corpus × arm × mode combinations yet — run aggregator</p>
      </>
    );
  }

  return (
    <>
      <h2>Status matrix</h2>
      <p className="muted">
        Corpus × arm rows against mode columns. A cell is <em>done</em> when any job for it
        completed (or a results file exists), <em>failed</em> when attempts failed with no
        completion, <em>missing</em> when nothing is recorded for that combination.
      </p>
      <div className="table-scroll">
        <table className="matrix">
          <thead>
            <tr>
              <th>Corpus</th>
              <th>Arm</th>
              {modes.map((mode) => (
                <th key={mode}>{mode}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rowKeys.map((row) => (
              <tr key={`${row.corpus}/${row.arm}`}>
                <td>{row.corpus}</td>
                <td>{row.arm}</td>
                {modes.map((mode) => {
                  const status = statusByCell.get(`${row.corpus}\u0000${row.arm}\u0000${mode}`);
                  return (
                    <td key={mode}>
                      <span className={`cell cell-${status ?? 'missing'}`}>{status ?? 'missing'}</span>
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </>
  );
}

export default function Overview({ data }: HostCardProps) {
  return (
    <div>
      <h2>Hosts</h2>
      <HostCards data={data} />
      <StatusMatrix data={data} />
    </div>
  );
}
