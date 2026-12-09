"""gr_lab: Generative Recommendation (GR-LLM + DPO) core library."""

from gr_lab.amazon_beauty import (
    build_leave_one_out_splits,
    filter_k_core,
    load_amazon_interactions,
    load_amazon_metadata,
    save_phase1_splits,
)
from gr_lab.codebook_eval import (
    evaluate_codebook,
    format_semantic_id,
    render_codebook_comparison_markdown,
    save_semantic_ids,
)
from gr_lab.metrics import compute_ranking_metrics, evaluate_predictions_file
from gr_lab.rq_kmeans import RQKMeans, assign_disambiguation_codes, assign_nearest

__all__ = [
    "RQKMeans",
    "assign_disambiguation_codes",
    "assign_nearest",
    "build_leave_one_out_splits",
    "compute_ranking_metrics",
    "evaluate_codebook",
    "evaluate_predictions_file",
    "filter_k_core",
    "format_semantic_id",
    "load_amazon_interactions",
    "load_amazon_metadata",
    "render_codebook_comparison_markdown",
    "save_phase1_splits",
    "save_semantic_ids",
]
