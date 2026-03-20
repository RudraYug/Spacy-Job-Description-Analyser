"""
spacy-jd-analyzer: Match resumes to job descriptions using spaCy NLP pipelines.

Extracts skills, roles, and organizations using NER + dependency parsing,
then scores semantic overlap between a candidate's resume and a job posting.
"""

import spacy
from spacy.matcher import PhraseMatcher
from collections import defaultdict
import json
import re


# ── Load model ────────────────────────────────────────────────────────────────
def load_model(model_name: str = "en_core_web_sm") -> spacy.Language:
    """Load a spaCy language model. Falls back with a helpful error."""
    try:
        return spacy.load(model_name)
    except OSError:
        raise OSError(
            f"Model '{model_name}' not found. Run:\n"
            f"  python -m spacy download {model_name}"
        )


# ── Skill keyword lists ───────────────────────────────────────────────────────
TECH_SKILLS = [
    "Python", "spaCy", "NLP", "machine learning", "deep learning",
    "PyTorch", "TensorFlow", "scikit-learn", "transformers", "BERT",
    "SQL", "Docker", "Kubernetes", "FastAPI", "REST API",
    "named entity recognition", "dependency parsing", "text classification",
    "information extraction", "Prodigy", "annotation",
    "Git", "Linux", "AWS", "GCP", "Azure",
]

SOFT_SKILLS = [
    "communication", "teamwork", "problem-solving", "leadership",
    "collaboration", "attention to detail", "adaptability",
]


# ── Core analyzer ─────────────────────────────────────────────────────────────
class JDAnalyzer:
    """
    Matches a resume to a job description using spaCy NER,
    PhraseMatcher, and lightweight dependency parsing heuristics.
    """

    def __init__(self, model_name: str = "en_core_web_sm"):
        self.nlp = load_model(model_name)

        # Build PhraseMatcher for skill extraction
        self.skill_matcher = PhraseMatcher(self.nlp.vocab, attr="LOWER")
        tech_patterns = list(self.nlp.tokenizer.pipe(TECH_SKILLS))
        soft_patterns = list(self.nlp.tokenizer.pipe(SOFT_SKILLS))
        self.skill_matcher.add("TECH", tech_patterns)
        self.skill_matcher.add("SOFT", soft_patterns)

    # ── helpers ───────────────────────────────────────────────────────────────

    def _extract_entities(self, doc: spacy.tokens.Doc) -> dict:
        """Pull NER labels we care about: ORG, PERSON, GPE, DATE."""
        entities = defaultdict(list)
        for ent in doc.ents:
            if ent.label_ in {"ORG", "PERSON", "GPE", "DATE"}:
                entities[ent.label_].append(ent.text.strip())
        return {k: list(set(v)) for k, v in entities.items()}

    def _extract_skills(self, doc: spacy.tokens.Doc) -> dict:
        """Use PhraseMatcher to find skill mentions."""
        matches = self.skill_matcher(doc)
        tech, soft = set(), set()
        for match_id, start, end in matches:
            label = self.nlp.vocab.strings[match_id]
            span_text = doc[start:end].text
            if label == "TECH":
                tech.add(span_text)
            else:
                soft.add(span_text)
        return {"technical": sorted(tech), "soft": sorted(soft)}

    def _extract_years_experience(self, text: str) -> list[str]:
        """Regex heuristic to pull experience requirements like '3+ years'."""
        pattern = r"\b(\d+\+?\s*(?:–|-|to)?\s*\d*)\s*years?\b"
        return re.findall(pattern, text, flags=re.IGNORECASE)

    def _extract_action_verbs(self, doc: spacy.tokens.Doc) -> list[str]:
        """
        Dependency parse: collect ROOT verbs and their direct objects.
        Great for surfacing what someone 'built', 'led', 'designed'.
        """
        actions = []
        for token in doc:
            if token.dep_ == "ROOT" and token.pos_ == "VERB":
                objs = [
                    child.text for child in token.children
                    if child.dep_ in {"dobj", "attr", "prep"}
                ]
                actions.append(
                    f"{token.lemma_} {' '.join(objs)}".strip()
                )
        return actions[:10]  # top 10

    # ── public API ────────────────────────────────────────────────────────────

    def parse(self, text: str) -> dict:
        """Run the full NLP pipeline on a block of text."""
        doc = self.nlp(text)
        return {
            "entities": self._extract_entities(doc),
            "skills": self._extract_skills(doc),
            "experience_mentions": self._extract_years_experience(text),
            "action_verbs": self._extract_action_verbs(doc),
            "sentence_count": len(list(doc.sents)),
            "token_count": len(doc),
        }

    def match(self, resume_text: str, jd_text: str) -> dict:
        """
        Compare a resume against a job description.
        Returns overlap scores and a simple recommendation.
        """
        resume_data = self.parse(resume_text)
        jd_data = self.parse(jd_text)

        resume_tech = set(resume_data["skills"]["technical"])
        jd_tech = set(jd_data["skills"]["technical"])

        resume_soft = set(resume_data["skills"]["soft"])
        jd_soft = set(jd_data["skills"]["soft"])

        tech_match = resume_tech & jd_tech
        soft_match = resume_soft & jd_soft
        tech_missing = jd_tech - resume_tech

        # Simple Jaccard-style score (0–100)
        tech_score = round(len(tech_match) / max(len(jd_tech), 1) * 100, 1)
        soft_score = round(len(soft_match) / max(len(jd_soft), 1) * 100, 1)
        overall = round((tech_score * 0.7) + (soft_score * 0.3), 1)

        recommendation = (
            "Strong match 🟢"
            if overall >= 70
            else "Moderate match 🟡"
            if overall >= 40
            else "Needs work 🔴"
        )

        return {
            "overall_score": overall,
            "tech_score": tech_score,
            "soft_score": soft_score,
            "recommendation": recommendation,
            "matched_tech_skills": sorted(tech_match),
            "missing_tech_skills": sorted(tech_missing),
            "matched_soft_skills": sorted(soft_match),
            "resume_entities": resume_data["entities"],
            "jd_experience_requirements": jd_data["experience_mentions"],
        }


# ── Demo ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    SAMPLE_RESUME = """
    Jane Doe — NLP Engineer
    5 years of experience building production NLP systems in Python.
    Proficient in spaCy, transformers (BERT, RoBERTa), and PyTorch.
    Led information extraction project at Acme Corp using named entity recognition.
    Experienced with Prodigy for data annotation and model training.
    Strong communication and collaboration skills. Worked remotely across EU teams.
    Familiar with Docker, FastAPI, and deploying models on AWS.
    """

    SAMPLE_JD = """
    We're looking for a Senior NLP Engineer to join Explosion AI.
    3+ years of experience with Python and NLP libraries, especially spaCy.
    You'll build information extraction pipelines and train custom NER models.
    Experience with machine learning frameworks (PyTorch or TensorFlow) required.
    Familiarity with Prodigy annotation tool is a big plus.
    You should be comfortable with Git, Docker, and cloud infrastructure (AWS or GCP).
    Strong attention to detail and communication skills are essential.
    """

    analyzer = JDAnalyzer()
    result = analyzer.match(SAMPLE_RESUME, SAMPLE_JD)

    print("\n" + "=" * 60)
    print("  spaCy JD Analyzer — Match Report")
    print("=" * 60)
    print(f"  Overall Score       : {result['overall_score']} / 100")
    print(f"  Tech Skills Score   : {result['tech_score']} / 100")
    print(f"  Soft Skills Score   : {result['soft_score']} / 100")
    print(f"  Recommendation      : {result['recommendation']}")
    print()
    print(f"  ✅ Matched Tech     : {', '.join(result['matched_tech_skills']) or 'None'}")
    print(f"  ❌ Missing Tech     : {', '.join(result['missing_tech_skills']) or 'None'}")
    print(f"  💬 Matched Soft     : {', '.join(result['matched_soft_skills']) or 'None'}")
    print(f"  🏢 Resume Entities  : {result['resume_entities']}")
    print(f"  📅 JD Exp. Required : {result['jd_experience_requirements']}")
    print("=" * 60 + "\n")

    # Also dump full JSON
    with open("match_report.json", "w") as f:
        json.dump(result, f, indent=2)
    print("Full report saved to match_report.json")
