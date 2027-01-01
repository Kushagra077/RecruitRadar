"""Generate reproducible synthetic demo data.

Creates one JD + a spread of resumes of varying fit. Most are text PDFs; one is a
DOCX and one is an *image-only* PDF (so the OCR path is exercised end-to-end).

Run:  uv run python scripts/generate_fixtures.py
"""

from __future__ import annotations

import textwrap
from pathlib import Path

import fitz  # PyMuPDF

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RESUMES = DATA / "resumes"

JD = """\
# Senior Python / Machine Learning Engineer

We're a fast-paced Series-B startup building ML-powered products. You'll own models
end to end, from data to production, and mentor junior engineers.

## Must-have skills
- Strong Python engineering
- Machine Learning (model training & evaluation)
- Deep learning with PyTorch or TensorFlow
- Cloud deployment on AWS
- SQL and data modeling

## Nice-to-have
- Docker and Kubernetes
- LLMs / NLP
- Apache Spark for large-scale data
- MLOps and CI/CD for models

## Requirements
- 5+ years of professional software / ML experience
- Track record of ownership and shipping in a fast-paced environment
- Experience mentoring other engineers
"""

# (filename, kind, text). kind in {"pdf", "docx", "scanned"}
RESUMES_DATA: list[tuple[str, str, str]] = [
    (
        "priya_nair.pdf",
        "pdf",
        """\
Priya Nair
Senior Machine Learning Engineer | priya.nair@email.com | San Francisco, CA

SUMMARY
Senior ML engineer with 7 years building and deploying machine learning systems.
Owns models end to end and has mentored 5 junior engineers across two teams.

EXPERIENCE
Staff ML Engineer, Acme AI (2020 - present)
- Built and trained deep learning models in PyTorch for recommendation and ranking.
- Deployed model services on AWS (SageMaker, ECS) serving 20M requests/day.
- Designed SQL data pipelines over Postgres and Redshift for feature engineering.
- Shipped an LLM-based support assistant; led NLP fine-tuning efforts.
- Containerized workloads with Docker and orchestrated with Kubernetes.

ML Engineer, DataStart (2017 - 2020)
- Trained and evaluated machine learning models for churn prediction.
- Built CI/CD for model retraining (MLOps) using GitHub Actions.

SKILLS
Python, PyTorch, Machine Learning, AWS, SQL, Docker, Kubernetes, LLMs, NLP, MLOps

EDUCATION
M.S. Computer Science, Stanford University
""",
    ),
    (
        "marcus_bell.docx",
        "docx",
        """\
Marcus Bell
ML Platform Engineer | marcus.bell@email.com | Austin, TX

SUMMARY
ML platform engineer with 6 years of experience. Took ownership of the model
serving platform and mentored two new hires through onboarding.

EXPERIENCE
Senior ML Engineer, CloudScale (2019 - present)
- Trained deep learning models in TensorFlow for forecasting.
- Built and deployed services on AWS (EKS, Lambda).
- Authored SQL transformations on Snowflake for analytics datasets.
- Owned the MLOps stack: model registry, CI/CD, monitoring.
- Ran workloads on Kubernetes in production.

Software Engineer, FinForward (2018 - 2019)
- Built Python microservices and data ingestion jobs.

SKILLS
Python, TensorFlow, Machine Learning, AWS, SQL, Kubernetes, MLOps, CI/CD

EDUCATION
B.S. Computer Engineering, UT Austin
""",
    ),
    (
        "sofia_garcia.pdf",
        "pdf",
        """\
Sofia Garcia
Data Scientist | sofia.garcia@email.com | Remote

SUMMARY
Data scientist with 4 years of experience in machine learning and analytics.

EXPERIENCE
Data Scientist, RetailIQ (2021 - present)
- Built machine learning models in scikit-learn for demand forecasting.
- Wrote complex SQL queries against BigQuery for reporting.
- Prototyped a small model deployment on AWS EC2.

Analyst, ShopData (2020 - 2021)
- Python data analysis with pandas; dashboards in Tableau.

SKILLS
Python, Machine Learning, SQL, scikit-learn, pandas, some AWS

EDUCATION
B.S. Statistics, UCLA
""",
    ),
    (
        "tom_becker_scan.pdf",
        "scanned",
        """\
Tom Becker
Machine Learning Engineer
tom.becker@email.com

SUMMARY
ML engineer with 5 years of experience training deep learning models.

EXPERIENCE
ML Engineer, VisionWorks 2019 to present
- Trained PyTorch models for image classification.
- Deployed inference services on AWS.
- Built SQL feature tables in Postgres.

SKILLS
Python, PyTorch, Machine Learning, AWS, SQL

EDUCATION
B.S. Computer Science, University of Washington
""",
    ),
    (
        "alex_kim.pdf",
        "pdf",
        """\
Alex Kim
Frontend Engineer | alex.kim@email.com | New York, NY

SUMMARY
Frontend engineer with 5 years building web applications.

EXPERIENCE
Senior Frontend Engineer, PixelPerfect (2019 - present)
- Built responsive UIs in React, TypeScript and Next.js.
- Improved Core Web Vitals and accessibility across products.
- Wrote some Python scripts for build tooling.

SKILLS
JavaScript, TypeScript, React, Next.js, CSS, HTML, a little Python

EDUCATION
B.A. Design, RISD
""",
    ),
    (
        "wei_zhang.pdf",
        "pdf",
        """\
Wei Zhang
Data Engineer | wei.zhang@email.com | Seattle, WA

SUMMARY
Data engineer with 3 years building large-scale data pipelines.

EXPERIENCE
Data Engineer, StreamData (2021 - present)
- Built Apache Spark pipelines processing terabytes of event data.
- Trained basic machine learning models for anomaly detection.
- Wrote extensive SQL for the data warehouse.
- Strong Python engineering across batch and streaming jobs.

SKILLS
Python, Apache Spark, SQL, Machine Learning, Airflow

EDUCATION
B.S. Information Systems, University of Washington
""",
    ),
    (
        "dana_owens.pdf",
        "pdf",
        """\
Dana Owens
Senior Data Analyst | dana.owens@email.com | Chicago, IL

SUMMARY
Senior data analyst with 8 years turning data into decisions. Mentored a team of
three analysts and owned the analytics roadmap.

EXPERIENCE
Senior Data Analyst, MarketMinds (2016 - present)
- Advanced SQL across Snowflake and Redshift; owned core reporting.
- Python analysis with pandas; built some machine learning models for segmentation.
- Partnered with engineering but did not deploy production models.

SKILLS
SQL, Python, pandas, Machine Learning (intro), Tableau, Excel

EDUCATION
B.A. Economics, University of Chicago
""",
    ),
]


def _mac_font() -> str | None:
    for p in (
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/Library/Fonts/Arial.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
    ):
        if Path(p).exists():
            return p
    return None


def text_to_pdf(path: Path, text: str, fontsize: int = 11) -> None:
    doc = fitz.open()
    margin, leading = 50, fontsize * 1.5
    page = doc.new_page()
    height = page.rect.height
    y = margin
    for raw in text.split("\n"):
        for line in textwrap.wrap(raw, width=95) or [""]:
            if y > height - margin:
                page = doc.new_page()
                y = margin
            page.insert_text((margin, y), line, fontsize=fontsize, fontname="helv")
            y += leading
    doc.save(path)
    doc.close()


def text_to_scanned_pdf(path: Path, text: str, fontsize: int = 26) -> None:
    """Render text to a bitmap and wrap it in an image-only PDF (no text layer)."""
    from io import BytesIO

    from PIL import Image, ImageDraw, ImageFont

    W, H = 1240, 1754  # ~A4 at 150 dpi
    margin, leading = 70, int(fontsize * 1.6)
    font_path = _mac_font()
    font = ImageFont.truetype(font_path, fontsize) if font_path else ImageFont.load_default()

    lines: list[str] = []
    for raw in text.split("\n"):
        lines.extend(textwrap.wrap(raw, width=58) or [""])

    doc = fitz.open()
    idx = 0
    while idx < len(lines):
        img = Image.new("RGB", (W, H), "white")
        draw = ImageDraw.Draw(img)
        y = margin
        while idx < len(lines) and y < H - margin:
            draw.text((margin, y), lines[idx], fill="black", font=font)
            y += leading
            idx += 1
        buf = BytesIO()
        img.save(buf, format="PNG")
        page = doc.new_page(width=W, height=H)
        page.insert_image(fitz.Rect(0, 0, W, H), stream=buf.getvalue())
    doc.save(path, deflate=True)  # without it, a page takes 6 MB
    doc.close()


def text_to_docx(path: Path, text: str) -> None:
    from docx import Document

    doc = Document()
    for line in text.split("\n"):
        doc.add_paragraph(line)
    doc.save(str(path))


def main() -> None:
    RESUMES.mkdir(parents=True, exist_ok=True)
    (DATA / "sample_jd.md").write_text(JD, encoding="utf-8")

    for name, kind, text in RESUMES_DATA:
        out = RESUMES / name
        if kind == "pdf":
            text_to_pdf(out, text)
        elif kind == "scanned":
            text_to_scanned_pdf(out, text)
        elif kind == "docx":
            text_to_docx(out, text)
        print(f"  wrote {out.relative_to(ROOT)} ({kind})")

    print(f"\nDone. JD + {len(RESUMES_DATA)} resumes in {RESUMES.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
