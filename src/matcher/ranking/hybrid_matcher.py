import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.matcher.taxonomy.normalizer import extract_skills

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[3] / "configs" / "matcher_config.json"


def load_config(path: Optional[Path] = None) -> Dict[str, Any]:
    config_path = Path(path) if path else DEFAULT_CONFIG_PATH
    with config_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _normalize_skill_set(skills: Optional[Iterable[str]], text: str = "") -> Set[str]:
    if skills:
        return {s.strip().lower() for s in skills if s and s.strip()}
    if text:
        return set(extract_skills(text)["canonical_skills"])
    return set()


def _experience_alignment(candidate_years: float, required_years: float) -> float:
    """Return 0.0–1.0 alignment score based on years of experience."""
    if required_years <= 0:
        return 1.0
    if candidate_years <= 0:
        return 0.0
    ratio = candidate_years / required_years
    return min(1.0, max(0.0, ratio))


def _tfidf_cosine_similarity(
    resume_text: str,
    job_text: str,
    tfidf_cfg: Dict[str, Any],
) -> float:
    if not resume_text.strip() or not job_text.strip():
        return 0.0
    vectorizer = TfidfVectorizer(
        sublinear_tf=bool(tfidf_cfg.get("sublinear_tf", True)),
        ngram_range=tuple(tfidf_cfg.get("ngram_range", [1, 2])),
        stop_words=tfidf_cfg.get("stop_words", "english"),
    )
    try:
        matrix = vectorizer.fit_transform([resume_text, job_text])
        score = float(cosine_similarity(matrix[0:1], matrix[1:2])[0][0])
        return min(1.0, max(0.0, score))
    except ValueError:
        # Empty vocabulary after stop-word removal
        return 0.0


class HybridMatcher:
    """Explainable CPU-only hybrid resume-to-job matcher."""

    def __init__(self, config_path: Optional[Path] = None) -> None:
        self.config = load_config(config_path)
        self.model_version: str = self.config["model_version"]
        self.weights: Dict[str, float] = self.config["weights"]
        self.guardrails: Dict[str, float] = self.config["guardrails"]
        self.tfidf_cfg: Dict[str, Any] = self.config["tfidf"]

    def score_baseline_keyword(
        self,
        candidate_text: str,
        job_text: str,
        candidate_skills: Optional[Iterable[str]] = None,
        required_skills: Optional[Iterable[str]] = None,
    ) -> float:
        """Pure keyword-overlap baseline (0.0–100.0) for offline benchmarking."""
        cand_set = _normalize_skill_set(candidate_skills, candidate_text)
        req_set = _normalize_skill_set(required_skills, job_text)
        if not req_set:
            return 100.0 if cand_set else 0.0
        overlap = len(cand_set & req_set) / len(req_set)
        return round(min(100.0, max(0.0, overlap * 100.0)), 2)

    def score_pair(
        self,
        candidate_text: str,
        job_text: str,
        candidate_skills: Optional[Iterable[str]] = None,
        required_skills: Optional[Iterable[str]] = None,
        preferred_skills: Optional[Iterable[str]] = None,
        candidate_years: float = 0.0,
        required_years: float = 0.0,
    ) -> Dict[str, Any]:
        cand_set = _normalize_skill_set(candidate_skills, candidate_text)
        req_set = _normalize_skill_set(required_skills, job_text)
        pref_set = _normalize_skill_set(preferred_skills)

        matched_required = sorted(cand_set & req_set)
        missing_required = sorted(req_set - cand_set)
        matched_preferred = sorted(cand_set & pref_set)

        mandatory_cov = (
            len(matched_required) / len(req_set)
            if req_set
            else (1.0 if cand_set else 0.0)
        )
        preferred_cov = len(matched_preferred) / len(pref_set) if pref_set else 0.0
        text_sim = _tfidf_cosine_similarity(candidate_text, job_text, self.tfidf_cfg)
        exp_align = _experience_alignment(candidate_years, required_years)

        w = self.weights
        raw_score = (
            w["mandatory_skill_coverage"] * mandatory_cov
            + w["preferred_skill_coverage"] * preferred_cov
            + w["text_similarity_cosine"] * text_sim
            + w["experience_alignment"] * exp_align
        ) * 100.0

        min_req = float(self.guardrails["min_mandatory_ratio_for_uncapped"])
        cap_val = float(self.guardrails["capped_max_score"])
        capped = mandatory_cov < min_req and raw_score > cap_val
        final_score = round(
            min(cap_val, raw_score) if capped else min(100.0, max(0.0, raw_score)),
            2,
        )

        breakdown = {
            "mandatory_skill_coverage": round(
                mandatory_cov * w["mandatory_skill_coverage"] * 100.0, 2
            ),
            "preferred_skill_coverage": round(
                preferred_cov * w["preferred_skill_coverage"] * 100.0, 2
            ),
            "text_similarity_cosine": round(
                text_sim * w["text_similarity_cosine"] * 100.0, 2
            ),
            "experience_alignment": round(
                exp_align * w["experience_alignment"] * 100.0, 2
            ),
        }

        if missing_required:
            tip = f"Add {', '.join(missing_required[:2])} to close your missing required skill gap."
        else:
            tip = "You meet all required skills—highlight measurable project impact."

        return {
            "score": final_score,
            "model_version": self.model_version,
            "cap_applied": capped,
            "matched_required": matched_required,
            "missing_required": missing_required,
            "matched_preferred": matched_preferred,
            "score_breakdown": breakdown,
            "upskilling_tip": tip,
        }