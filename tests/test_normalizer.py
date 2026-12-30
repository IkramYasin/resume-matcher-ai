import pytest
from src.matcher.taxonomy.normalizer import extract_skills, load_taxonomy


def test_taxonomy_minimum_size():
    taxonomy = load_taxonomy()
    total_aliases = sum(len(v) for v in taxonomy.values())
    assert len(taxonomy) >= 60
    assert total_aliases >= 80


def test_empty_text_returns_empty_lists():
    result = extract_skills("")
    assert result == {"canonical_skills": [], "matched_aliases": []}


def test_whitespace_only_text():
    result = extract_skills("   \n\t  ")
    assert result == {"canonical_skills": [], "matched_aliases": []}


def test_none_input_handled_gracefully():
    result = extract_skills(None)  # type: ignore[arg-type]
    assert result == {"canonical_skills": [], "matched_aliases": []}


def test_cpp_punctuation_match():
    result = extract_skills("Experienced in C++ and modern cpp systems.")
    assert "cpp" in result["canonical_skills"]
    assert "C++" in result["matched_aliases"]
    assert "cpp" in result["matched_aliases"]


def test_csharp_and_dotnet_punctuation_match():
    result = extract_skills("Built backend APIs using C# and .NET Core.")
    assert "csharp" in result["canonical_skills"]
    assert "dotnet" in result["canonical_skills"]
    assert "C#" in result["matched_aliases"]
    assert ".NET Core" in result["matched_aliases"]


def test_nodejs_and_vuejs_punctuation_match():
    result = extract_skills("Full-stack with Node.js, NodeJS, Vue 3, and Vue.js.")
    assert result["canonical_skills"] == ["nodejs", "vue"]


def test_go_false_positive_trap_google_and_good():
    result = extract_skills("Used Google Sheets, good leadership, and ongoing research.")
    assert "go" not in result["canonical_skills"]


def test_go_true_positive_match():
    result = extract_skills("Built microservices in Go and Golang.")
    assert result["canonical_skills"] == ["go"]


def test_r_false_positive_trap_react_and_rest():
    result = extract_skills("Developed React frontend and REST API backend.")
    assert "r" not in result["canonical_skills"]
    assert "react" in result["canonical_skills"]
    assert "rest-api" in result["canonical_skills"]


def test_r_true_positive_match():
    result = extract_skills("Statistical modeling using R and Python.")
    assert result["canonical_skills"] == ["python", "r"]


def test_scikit_learn_aliases():
    result = extract_skills("Trained models with sklearn, scikit learn, and scikit-learn.")
    assert result["canonical_skills"] == ["scikit-learn"]
    assert len(result["matched_aliases"]) == 3


def test_duplicate_skills_deduplicated_and_sorted():
    result = extract_skills("Python, python3, py, PYTHON, Docker, docker")
    assert result["canonical_skills"] == ["docker", "python"]


def test_case_insensitivity():
    result = extract_skills("FASTAPI, postgresql, PYTORCH, k8s")
    assert result["canonical_skills"] == ["fastapi", "kubernetes", "postgresql", "pytorch"]


def test_skills_separated_by_commas_and_slashes():
    result = extract_skills("Stack: Python/FastAPI/PostgreSQL, Docker/Kubernetes.")
    assert result["canonical_skills"] == [
        "docker",
        "fastapi",
        "kubernetes",
        "postgresql",
        "python",
    ]


def test_custom_taxonomy_override():
    custom = {"mojo": ["mojo", "mojo-lang"]}
    result = extract_skills("Testing Mojo-lang kernels.", taxonomy=custom)
    assert result == {
        "canonical_skills": ["mojo"],
        "matched_aliases": ["Mojo-lang"],
    }