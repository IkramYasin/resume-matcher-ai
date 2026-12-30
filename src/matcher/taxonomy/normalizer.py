import json
import re
from pathlib import Path
from typing import Dict, List, Optional

DEFAULT_TAXONOMY_PATH = Path(__file__).resolve().parents[3] / "data" / "taxonomy.json"

# Keep +, #, -, and inner dots (like Node.js / .NET) part of the token,
# while allowing trailing sentence punctuation like "Python." or "Kubernetes."
_LEFT_BOUNDARY = r"(?<![A-Za-z0-9_+#-])(?<!\.[A-Za-z0-9_])"
_RIGHT_BOUNDARY = r"(?![A-Za-z0-9_+#-])(?!\.[A-Za-z0-9_])"


def load_taxonomy(path: Optional[Path] = None) -> Dict[str, List[str]]:
    """Load canonical skill -> aliases mapping from JSON."""
    taxonomy_path = Path(path) if path else DEFAULT_TAXONOMY_PATH
    with taxonomy_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _compile_patterns(taxonomy: Dict[str, List[str]]) -> List[tuple[str, str, re.Pattern]]:
    """Compile (canonical_skill, alias, regex) sorted longest-alias-first."""
    compiled: List[tuple[str, str, re.Pattern]] = []
    for canonical, aliases in taxonomy.items():
        for alias in aliases:
            cleaned = alias.strip()
            if not cleaned:
                continue
            escaped = re.escape(cleaned)
            # Allow flexible whitespace for multi-word aliases (e.g. "scikit  learn")
            escaped = escaped.replace(r"\ ", r"\s+")
            pattern = re.compile(
                rf"{_LEFT_BOUNDARY}{escaped}{_RIGHT_BOUNDARY}",
                flags=re.IGNORECASE,
            )
            compiled.append((canonical, cleaned, pattern))

    compiled.sort(key=lambda item: len(item[1]), reverse=True)
    return compiled


_DEFAULT_TAXONOMY = load_taxonomy()
_DEFAULT_PATTERNS = _compile_patterns(_DEFAULT_TAXONOMY)


def extract_skills(
    text: str,
    taxonomy: Optional[Dict[str, List[str]]] = None,
) -> Dict[str, List[str]]:
    """
    Extract unique sorted canonical_skills and matched_aliases from raw text.

    Returns:
        {
            "canonical_skills": [...],
            "matched_aliases": [...],
        }
    """
    if not text or not isinstance(text, str):
        return {"canonical_skills": [], "matched_aliases": []}

    patterns = _compile_patterns(taxonomy) if taxonomy is not None else _DEFAULT_PATTERNS

    canonical_found: set[str] = set()
    aliases_found: set[str] = set()
    occupied_spans: List[tuple[int, int]] = []

    for canonical, _alias, pattern in patterns:
        for match in pattern.finditer(text):
            start, end = match.span()
            if any(start < occ_end and end > occ_start for occ_start, occ_end in occupied_spans):
                continue
            occupied_spans.append((start, end))
            canonical_found.add(canonical)
            aliases_found.add(match.group(0).strip())

    return {
        "canonical_skills": sorted(canonical_found),
        "matched_aliases": sorted(aliases_found),
    }