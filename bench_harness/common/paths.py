"""Arm- and variant-scoped output paths under a Bench work directory."""

from pathlib import Path

_ARM_SEGMENTS = ("leiden", "vdstar", "random")


def _require_scoped(value, name, kind):
    """Return value, failing loudly when a scope component is missing."""
    if not value:
        raise SystemExit(f"missing {name} for {kind} path; refusing unscoped output")
    return value


def _arm_segment_for_variant(variant, kind):
    """Return the arm segment derived from variant, failing loudly on unknown prefixes."""
    _require_scoped(variant, "variant", kind)
    arm = str(variant).split("-", 1)[0]
    if arm not in _ARM_SEGMENTS:
        raise SystemExit(
            f"unknown arm prefix {arm!r} in variant {variant!r} for {kind} path; "
            "refusing unscoped output"
        )
    return arm


def results_dir_for(work, variant, mode):
    """Return work/results/<arm>/<variant>/<mode> for one query run."""
    arm = _arm_segment_for_variant(variant, "results")
    _require_scoped(mode, "mode", "results")
    return Path(work) / "results" / arm / variant / mode


def score_out_dir_for(work, judge_label, variant, mode, corpus):
    """Return work/scores/<judge>/<arm>/<variant>/<mode>/<corpus> for one score run."""
    arm = _arm_segment_for_variant(variant, "score")
    _require_scoped(judge_label, "judge label", "score")
    _require_scoped(mode, "mode", "score")
    _require_scoped(corpus, "corpus", "score")
    return Path(work) / "scores" / judge_label / arm / variant / mode / corpus


def usage_manifest_name(corpus, variant, mode):
    """Return usage-<corpus>-<arm>-<variant>-<mode>.json for one query run."""
    _require_scoped(corpus, "corpus", "usage manifest")
    arm = _arm_segment_for_variant(variant, "usage manifest")
    _require_scoped(mode, "mode", "usage manifest")
    return f"usage-{corpus}-{arm}-{variant}-{mode}.json"


def query_complete_name(variant, mode):
    """Return query-complete-<arm>-<variant>-<mode>.json for one query run."""
    arm = _arm_segment_for_variant(variant, "query-complete marker")
    _require_scoped(mode, "mode", "query-complete marker")
    return f"query-complete-{arm}-{variant}-{mode}.json"


def extract_complete_name(variant):
    """Return extract-complete-<variant>.json for one extract run."""
    _require_scoped(variant, "variant", "extract-complete marker")
    return f"extract-complete-{variant}.json"


def score_log_name(corpus, variant, mode):
    """Return score-<corpus>-<arm>-<variant>-<mode>.log for one score run."""
    _require_scoped(corpus, "corpus", "score log")
    arm = _arm_segment_for_variant(variant, "score log")
    _require_scoped(mode, "mode", "score log")
    return f"score-{corpus}-{arm}-{variant}-{mode}.log"


def legacy_results_dir_for(work, mode):
    """Return the pre-scoping results dir work/results/<mode>."""
    return Path(work) / "results" / mode


def legacy_score_out_dir_for(work, judge_label, mode, corpus):
    """Return the pre-scoping score dir work/scores/<judge>/<mode>/<corpus>."""
    return Path(work) / "scores" / judge_label / mode / corpus
