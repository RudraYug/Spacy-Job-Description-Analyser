# spacy-jd-analyzer

**Match resumes to job descriptions using spaCy NLP pipelines.**

A lightweight, production-style Python tool that uses spaCy's NER, PhraseMatcher, and dependency parsing to extract skills and entities from text — then scores how well a resume fits a job description.

---

## What it does

| Feature | spaCy component used |
|---|---|
| Extract skills (Python, BERT, Docker…) | `PhraseMatcher` |
| Identify orgs, locations, dates | Named Entity Recognition (`ents`) |
| Surface action verbs ("built", "led") | Dependency parsing (`token.dep_`) |
| Spot experience requirements ("3+ years") | Regex over raw text |
| Score resume ↔ JD overlap | Jaccard-style match on extracted sets |

---

## Quickstart

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Download the spaCy model
python -m spacy download en_core_web_sm

# 3. Run the demo
python analyzer.py
```

**Example output:**

```
============================================================
  spaCy JD Analyzer — Match Report
============================================================
  Overall Score       : 82.5 / 100
  Tech Skills Score   : 85.7 / 100
  Soft Skills Score   : 75.0 / 100
  Recommendation      : Strong match 🟢

  ✅ Matched Tech     : Docker, NLP, Python, Prodigy, spaCy, transformers
  ❌ Missing Tech     : TensorFlow
  💬 Matched Soft     : collaboration, communication
  🏢 Resume Entities  : {'ORG': ['Acme Corp'], 'GPE': ['EU']}
  📅 JD Exp. Required : ['3+']
============================================================
```

---

## Use it as a library

```python
from analyzer import JDAnalyzer

analyzer = JDAnalyzer()

# Parse a single document
info = analyzer.parse("5 years of Python and spaCy experience at OpenAI.")
print(info["skills"])
# {'technical': ['Python', 'spaCy'], 'soft': []}

# Compare resume vs job description
result = analyzer.match(resume_text, jd_text)
print(result["overall_score"])   # 0–100
print(result["missing_tech_skills"])  # Skills to highlight or acquire
```

---

## Why spaCy?

spaCy's pipeline architecture makes it easy to compose NER, dependency parsing, and custom matchers into a single efficient pass over text. No redundant tokenization, clean `Doc` objects, and production-grade speed — exactly what you want for a tool running on thousands of resumes.

---

## Possible extensions

- Swap `en_core_web_sm` for a transformer model (`en_core_web_trf`) for higher NER accuracy
- Add a custom NER component trained with Prodigy to recognize domain-specific skills
- Plug in `spacy-llm` to use an LLM for semantic skill normalization
- Build a FastAPI wrapper to expose this as a REST endpoint

---

## Author

Built as a portfolio project to demonstrate practical spaCy usage — NER, PhraseMatcher, and dependency parsing working together in a real-world scenario.
