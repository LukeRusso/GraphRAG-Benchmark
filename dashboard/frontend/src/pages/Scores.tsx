import { useMemo, useState } from 'react';
import { findForkSha, sortUnique } from '../api';
import type { DashboardData } from '../api';
import { formatScore } from '../format';

// Preferred column order: headline metrics first, then the top3/max and
// full/corrob chunk aggregates. Anything else in the data sorts after.
const METRIC_ORDER = [
  'context_relevancy',
  'context_relevancy_top3',
  'context_relevancy_max',
  'evidence_recall',
  'evidence_recall_full',
  'evidence_recall_corrob',
  'faithfulness',
  'faithfulness_full',
  'faithfulness_corrob',
  'answer_correctness',
  'rouge_l',
  'coverage',
];

const ALL = '';

interface FilterSelectProps {
  label: string;
  value: string;
  options: string[];
  onChange: (value: string) => void;
}

function FilterSelect({ label, value, options, onChange }: FilterSelectProps) {
  return (
    <label className="filter-field">
      <span>{label}</span>
      <select value={value} onChange={(e) => onChange(e.target.value)}>
        <option value={ALL}>All</option>
        {options.map((opt) => (
          <option key={opt} value={opt}>
            {opt}
          </option>
        ))}
      </select>
    </label>
  );
}

interface PivotCell {
  mean: number;
  count: number;
}

export default function Scores({ data }: { data: DashboardData }) {
  const [host, setHost] = useState(ALL);
  const [corpus, setCorpus] = useState(ALL);
  const [mode, setMode] = useState(ALL);
  const [judge, setJudge] = useState(ALL);
  const [metricFilter, setMetricFilter] = useState(ALL);
  const [questionType, setQuestionType] = useState(ALL);

  const forkSha = useMemo(() => findForkSha(data), [data]);

  const options = useMemo(
    () => ({
      hosts: sortUnique(data.scores.map((s) => s.host)),
      corpora: sortUnique(data.scores.map((s) => s.corpus)),
      modes: sortUnique(data.scores.map((s) => s.mode)),
      judges: sortUnique(data.scores.map((s) => s.judge)),
      metrics: sortUnique(data.scores.map((s) => s.metric)),
      questionTypes: sortUnique(data.scores.map((s) => s.question_type)),
    }),
    [data.scores],
  );

  // Rows are corpus x mode, columns are metrics. When several rows
  // collapse into one cell (e.g. two judges left unfiltered), the cell
  // shows their mean; narrowing the filters separates them again.
  const pivot = useMemo(() => {
    const filtered = data.scores.filter(
      (s) =>
        (host === ALL || s.host === host) &&
        (corpus === ALL || s.corpus === corpus) &&
        (mode === ALL || s.mode === mode) &&
        (judge === ALL || s.judge === judge) &&
        (questionType === ALL || s.question_type === questionType),
    );

    const presentMetrics = new Set(filtered.map((s) => s.metric));
    const columns = [
      ...METRIC_ORDER.filter((m) => presentMetrics.has(m)),
      ...[...presentMetrics].filter((m) => !METRIC_ORDER.includes(m)).sort(),
    ].filter((m) => metricFilter === ALL || m === metricFilter);

    const sums = new Map<string, { sum: number; count: number }>();
    const rowSet = new Map<string, { corpus: string; mode: string }>();
    for (const s of filtered) {
      rowSet.set(`${s.corpus}\u0000${s.mode}`, { corpus: s.corpus, mode: s.mode });
      if (s.value === null || s.value === undefined) continue;
      if (metricFilter !== ALL && s.metric !== metricFilter) continue;
      const cellKey = `${s.corpus}\u0000${s.mode}\u0000${s.metric}`;
      const prev = sums.get(cellKey);
      if (prev) {
        prev.sum += s.value;
        prev.count += 1;
      } else {
        sums.set(cellKey, { sum: s.value, count: 1 });
      }
    }

    const cells = new Map<string, PivotCell>();
    let averagedCells = 0;
    for (const [key, agg] of sums) {
      cells.set(key, { mean: agg.sum / agg.count, count: agg.count });
      if (agg.count > 1) averagedCells += 1;
    }

    const rows = [...rowSet.values()].sort(
      (a, b) => a.corpus.localeCompare(b.corpus) || a.mode.localeCompare(b.mode),
    );
    return { rows, columns, cells, averagedCells };
  }, [data.scores, host, corpus, mode, judge, metricFilter, questionType]);

  const cellFor = (corpusName: string, modeName: string, metric: string): PivotCell | undefined =>
    pivot.cells.get(`${corpusName}\u0000${modeName}\u0000${metric}`);

  return (
    <div>
      <h2>Scores</h2>
      <p className="era-note">
        Era / provenance:{' '}
        {forkSha ? (
          <>
            fork SHA <code>{forkSha}</code> (from exported data)
          </>
        ) : (
          'no fork SHA present in the exported data — provenance not recorded in this bundle set'
        )}
        . Metrics include chunk aggregates (<code>*_full</code>, <code>*_corrob</code>) and{' '}
        <code>top3</code>/<code>max</code> variants where the scorer emitted them.
      </p>

      <div className="filters">
        <FilterSelect label="Host" value={host} options={options.hosts} onChange={setHost} />
        <FilterSelect label="Corpus" value={corpus} options={options.corpora} onChange={setCorpus} />
        <FilterSelect label="Mode" value={mode} options={options.modes} onChange={setMode} />
        <FilterSelect label="Judge" value={judge} options={options.judges} onChange={setJudge} />
        <FilterSelect label="Metric" value={metricFilter} options={options.metrics} onChange={setMetricFilter} />
        <FilterSelect
          label="Question type"
          value={questionType}
          options={options.questionTypes}
          onChange={setQuestionType}
        />
      </div>

      {data.scores.length === 0 ? (
        <p className="empty-note">No scores yet — run aggregator</p>
      ) : pivot.rows.length === 0 ? (
        <p className="empty-note">No score rows match these filters.</p>
      ) : (
        <>
          {pivot.averagedCells > 0 && (
            <p className="muted">
              {pivot.averagedCells} cell{pivot.averagedCells === 1 ? '' : 's'} average multiple
              rows (unfiltered host/judge/question-type rows sharing a corpus × mode cell);
              counts are shown in the cell tooltip.
            </p>
          )}
          <div className="table-scroll">
            <table className="scores-table">
              <thead>
                <tr>
                  <th>Corpus</th>
                  <th>Mode</th>
                  {pivot.columns.map((metric) => (
                    <th key={metric}>{metric}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {pivot.rows.map((row) => (
                  <tr key={`${row.corpus}/${row.mode}`}>
                    <td>{row.corpus}</td>
                    <td>{row.mode}</td>
                    {pivot.columns.map((metric) => {
                      const cell = cellFor(row.corpus, row.mode, metric);
                      return (
                        <td
                          key={metric}
                          title={cell && cell.count > 1 ? `mean of ${cell.count} rows` : undefined}
                        >
                          {formatScore(cell?.mean)}
                        </td>
                      );
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}
    </div>
  );
}
