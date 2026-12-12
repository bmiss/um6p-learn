"""Copy approved course PDFs into data/courses/business_statistics.

The allow-list keeps the corpus to teaching material: lectures, the
probability primer and syllabi. Examinations, unreleased solutions and
unrelated documents are never copied. Edit APPROVED to change the corpus.

Usage:  python scripts/sync_course.py [--source PATH]
"""
import argparse
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.config import COURSE_DIR  # noqa: E402

APPROVED = [
    "Lecture_01.pdf",  # Probability, random variables, distributions
    "Lecture_02.pdf",  # Estimation, CIs, hypothesis testing, A/B testing
    "Lecture_03.pdf",  # Simple linear regression
    "Lecture_04.pdf",  # Multiple linear regression
    "Lecture_05.pdf",  # Logistic regression
    "Lecture_06.pdf",  # Model selection and regularization
    "probability_primer.pdf",
    "Semester1_Business_Statistics_Syllabus.pdf",
    "MBAT3-StatisticalFoundations_Syllabus.pdf",
]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", default=os.getenv("COURSE_SOURCE_DIR"))
    args = parser.parse_args()
    if not args.source:
        sys.exit("Set COURSE_SOURCE_DIR in .env or pass --source")
    source = Path(args.source).expanduser()
    COURSE_DIR.mkdir(parents=True, exist_ok=True)
    copied, missing = 0, []
    for name in APPROVED:
        src = source / name
        if not src.exists():
            missing.append(name)
            continue
        dst = COURSE_DIR / name
        if not dst.exists() or src.stat().st_mtime > dst.stat().st_mtime:
            shutil.copy2(src, dst)
            print(f"Copied  {name}")
            copied += 1
        else:
            print(f"Current {name}")
    for name in missing:
        print(f"Missing {name}", file=sys.stderr)
    print(f"{copied} file(s) updated in {COURSE_DIR}")
    if copied:
        print("Re-run `python ingest.py` to rebuild the index.")


if __name__ == "__main__":
    main()
