import { useMemo, useState } from 'react';
import { parseJsonField } from '../api';
import type { ArtifactRow, DashboardData } from '../api';
import { formatBytes } from '../format';

function detailSummary(row: ArtifactRow): string {
  const obj = parseJsonField(row.detail_json);
  if (!obj) return row.detail_json === null ? '—' : String(row.detail_json).slice(0, 80);
  const preferred = ['sha256', 'sha', 'rows', 'n_rows', 'entries'];
  for (const key of preferred) {
    const v = obj[key];
    if (typeof v === 'string' || typeof v === 'number') return `${key}: ${v}`;
  }
  const first = Object.entries(obj)[0];
  return first ? `${first[0]}: ${String(first[1])}` : '—';
}

export default function Artifacts({ data }: { data: DashboardData }) {
  const [search, setSearch] = useState('');

  const grouped = useMemo(() => {
    const query = search.trim().toLowerCase();
    const filtered = data.artifacts.filter(
      (a) =>
        query === '' ||
        a.path.toLowerCase().includes(query) ||
        a.host.toLowerCase().includes(query) ||
        a.kind.toLowerCase().includes(query),
    );
    const groups = new Map<string, ArtifactRow[]>();
    for (const row of filtered) {
      const key = `${row.host}\u0000${row.kind}`;
      const list = groups.get(key) ?? [];
      list.push(row);
      groups.set(key, list);
    }
    return [...groups.entries()]
      .map(([key, rows]) => {
        const [host, kind] = key.split('\u0000');
        const sorted = [...rows].sort((a, b) => a.path.localeCompare(b.path));
        const totalBytes = sorted.reduce((sum, r) => sum + (r.size_bytes ?? 0), 0);
        return { host: host ?? '', kind: kind ?? '', rows: sorted, totalBytes };
      })
      .sort((a, b) => a.host.localeCompare(b.host) || a.kind.localeCompare(b.kind));
  }, [data.artifacts, search]);

  const grandTotal = grouped.reduce((sum, g) => sum + g.totalBytes, 0);

  return (
    <div>
      <h2>Artifacts</h2>
      <div className="filters">
        <label className="filter-field filter-search">
          <span>Search path, host, or kind</span>
          <input
            type="search"
            value={search}
            placeholder="e.g. entities.parquet"
            onChange={(e) => setSearch(e.target.value)}
          />
        </label>
      </div>

      {data.artifacts.length === 0 ? (
        <p className="empty-note">No artifacts yet — run aggregator</p>
      ) : grouped.length === 0 ? (
        <p className="empty-note">No artifacts match this search.</p>
      ) : (
        <>
          <p className="muted">
            {grouped.reduce((n, g) => n + g.rows.length, 0)} artifacts · {formatBytes(grandTotal)}{' '}
            total across {grouped.length} host × kind group{grouped.length === 1 ? '' : 's'}.
          </p>
          {grouped.map((group) => (
            <section key={`${group.host}/${group.kind}`} className="artifact-group">
              <h3>
                {group.host} — {group.kind}{' '}
                <span className="muted">
                  ({group.rows.length} · {formatBytes(group.totalBytes)})
                </span>
              </h3>
              <div className="table-scroll">
                <table>
                  <thead>
                    <tr>
                      <th>Path</th>
                      <th>Size</th>
                      <th>Detail</th>
                    </tr>
                  </thead>
                  <tbody>
                    {group.rows.map((row) => (
                      <tr key={`${row.host}/${row.path}`}>
                        <td className="path-cell">{row.path}</td>
                        <td>{formatBytes(row.size_bytes)}</td>
                        <td className="muted">{detailSummary(row)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </section>
          ))}
        </>
      )}
    </div>
  );
}
