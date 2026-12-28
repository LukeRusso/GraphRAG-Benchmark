"""Arm- and variant-scoped output paths under a Bench work directory."""

from pathlib import Path


def _require_scoped(value, name, kind):
    """Return value, failing loudly when a scope component is missing."""
    if not value:
        raise SystemExit(f"missing {name} for {kind} path; refusing unscoped output")
    return value


def results_dir_for(work, arm, variant, mode):
    """Return work/results/<arm>/<variant>/<mode> for one query run."""
    _require_scoped(arm, "arm", "results")
    _require_scoped(variant, "variant", "results")
    _require_scoped(mode, "mode", "results")
    return Path(work) / "results" / arm / variant / mode


def score_out_dir_for(work, judge_label, arm, variant, mode, corpus):
    """Return work/scores/<judge>/<arm>/<variant>/<mode>/<corpus> for one score run."""
    _require_scoped(arm, "arm", "score")
    _require_scoped(variant, "variant", "score")
    _require_scoped(judge_label, "judge label", "score")
    _require_scoped(mode, "mode", "score")
    _require_scoped(corpus, "corpus", "score")
    return Path(work) / "scores" / judge_label / arm / variant / mode / corpus


def legacy_results_dir_for(work, mode):
    """Return the pre-scoping results dir work/results/<mode>."""
    return Path(work) / "results" / mode


def legacy_score_out_dir_for(work, judge_label, mode, corpus):
    """Return the pre-scoping score dir work/scores/<judge>/<mode>/<corpus>."""
    return Path(work) / "scores" / judge_label / mode / corpus
