// Data contract: static JSON bundles exported by the aggregator into
// public/data/ (see spec 06-sync-and-dashboard.md). Every bundle is
// fetched independently; a missing/unreachable file degrades to an
// empty list plus a visible note, never a crash.

export interface HostRow {
  name: string;
  kind: string;
  queue_snapshot_json: string | null;
  queue_fetched_at: string | null;
  generated_at: string;
}

export interface JobRow {
  host: string;
  job_id: string;
  kind: string;
  corpus: string | null;
  arm: string | null;
  mode: string | null;
  state: string;
  priority: number | string | null;
  attempts: number | null;
  created_at: string | null;
  started_at: string | null;
  finished_at: string | null;
  exit_code: number | null;
  elapsed_s: number | null;
  profile: string | null;
  params_json: string | Record<string, unknown> | null;
}

export interface ScoreRow {
  host: string;
  corpus: string;
  mode: string;
  judge: string;
  question_type: string;
  metric: string;
  value: number | null;
}

export interface ResultRow {
  host: string;
  corpus: string;
  mode: string;
  arm_hint: string | null;
  n_answers: number | null;
  has_results_json: boolean;
}

export interface ArtifactRow {
  host: string;
  path: string;
  kind: string;
  size_bytes: number | null;
  detail_json: string | Record<string, unknown> | null;
}

export interface DashboardData {
  hosts: HostRow[];
  jobs: JobRow[];
  scores: ScoreRow[];
  results: ResultRow[];
  artifacts: ArtifactRow[];
  /** Bundle filenames that failed to load (shown as "no data yet"). */
  missing: string[];
}

const BUNDLES = ['hosts', 'jobs', 'scores', 'results', 'artifacts'] as const;
type BundleName = (typeof BUNDLES)[number];

async function fetchBundle<T>(name: BundleName): Promise<T[] | null> {
  try {
    const res = await fetch(`./data/${name}.json`, { cache: 'no-cache' });
    if (!res.ok) return null;
    const parsed: unknown = await res.json();
    if (!Array.isArray(parsed)) return null;
    return parsed as T[];
  } catch {
    return null;
  }
}

export async function loadDashboard(): Promise<DashboardData> {
  const [hosts, jobs, scores, results, artifacts] = await Promise.all([
    fetchBundle<HostRow>('hosts'),
    fetchBundle<JobRow>('jobs'),
    fetchBundle<ScoreRow>('scores'),
    fetchBundle<ResultRow>('results'),
    fetchBundle<ArtifactRow>('artifacts'),
  ]);

  const missing: string[] = [];
  if (hosts === null) missing.push('hosts.json');
  if (jobs === null) missing.push('jobs.json');
  if (scores === null) missing.push('scores.json');
  if (results === null) missing.push('results.json');
  if (artifacts === null) missing.push('artifacts.json');

  return {
    hosts: hosts ?? [],
    jobs: jobs ?? [],
    scores: scores ?? [],
    results: results ?? [],
    artifacts: artifacts ?? [],
    missing,
  };
}

/** Parse a *_json contract field that may arrive as a JSON string or an object. */
export function parseJsonField(
  value: string | Record<string, unknown> | null | undefined,
): Record<string, unknown> | null {
  if (value === null || value === undefined) return null;
  if (typeof value !== 'string') return value;
  try {
    const parsed: unknown = JSON.parse(value);
    if (parsed !== null && typeof parsed === 'object' && !Array.isArray(parsed)) {
      return parsed as Record<string, unknown>;
    }
    return null;
  } catch {
    return null;
  }
}

/**
 * Era/provenance note for the Scores page. The current export contract
 * carries no provenance bundle, so this tolerantly looks for a fork SHA
 * in queue snapshots / job params and reports its absence plainly.
 */
export function findForkSha(data: DashboardData): string | null {
  const keys = ['bench_fork_sha', 'fork_sha', 'bench_sha', 'git_sha'];
  const scan = (obj: Record<string, unknown> | null): string | null => {
    if (!obj) return null;
    for (const key of keys) {
      const v = obj[key];
      if (typeof v === 'string' && v.length > 0) return v;
    }
    return null;
  };
  for (const host of data.hosts) {
    const sha = scan(parseJsonField(host.queue_snapshot_json));
    if (sha) return sha;
  }
  for (const job of data.jobs) {
    const sha = scan(parseJsonField(job.params_json));
    if (sha) return sha;
  }
  return null;
}

/** Served-token total from a job's params, only when the data carries one. */
export function tokensFromParams(params: JobRow['params_json']): number | null {
  const obj = parseJsonField(params);
  if (!obj) return null;
  const directKeys = ['total_tokens', 'served_tokens', 'tokens', 'token_count'];
  for (const key of directKeys) {
    const v = obj[key];
    if (typeof v === 'number' && Number.isFinite(v)) return v;
  }
  const prompt = obj['prompt_tokens'];
  const completion = obj['completion_tokens'];
  if (typeof prompt === 'number' && typeof completion === 'number') {
    return prompt + completion;
  }
  return null;
}

export function sortUnique(values: Array<string | null | undefined>): string[] {
  const seen = new Set<string>();
  for (const v of values) {
    if (v !== null && v !== undefined && v !== '') seen.add(v);
  }
  return [...seen].sort((a, b) => a.localeCompare(b));
}
