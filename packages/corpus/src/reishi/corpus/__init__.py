"""ReiShI Layer 2 corpus analytics, synthetic flywheel defense, and bad-batch forensics."""

from reishi.corpus.analytics import (
    CorpusWindowRow,
    CorpusWindowTracker,
    DedupSummary,
    DocumentSample,
    PackingDiagnostics,
    TokenizerDiagnostics,
    compute_domain_loss_slope,
    compute_exact_and_fuzzy_dedup,
    compute_simhash64,
    compute_tokenizer_diagnostics,
    hamming_distance64,
    verify_packing_attention_mask,
)
from reishi.corpus.flywheel_guard import (
    CollapseRiskLevel,
    DiversityMetrics,
    FlywheelAuditReport,
    FlywheelGuard,
    audit_synthetic_flywheel,
    compute_text_diversity,
)
from reishi.corpus.forensics import (
    BadBatchForensicsIndex,
    BatchDocumentRef,
    BatchManifest,
)

__all__ = [
    "BadBatchForensicsIndex",
    "BatchDocumentRef",
    "BatchManifest",
    "CollapseRiskLevel",
    "CorpusWindowRow",
    "CorpusWindowTracker",
    "DedupSummary",
    "DiversityMetrics",
    "DocumentSample",
    "FlywheelAuditReport",
    "FlywheelGuard",
    "PackingDiagnostics",
    "TokenizerDiagnostics",
    "audit_synthetic_flywheel",
    "compute_domain_loss_slope",
    "compute_exact_and_fuzzy_dedup",
    "compute_simhash64",
    "compute_text_diversity",
    "compute_tokenizer_diagnostics",
    "hamming_distance64",
    "verify_packing_attention_mask",
]
