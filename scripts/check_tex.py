"""Reject stale references, protruding formulas, missing glyphs, and broken figures."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parents[1] / "paper/.build"


def main(name):
    path = BASE / name
    log = path.with_suffix(".log").read_text(errors="replace")
    issues = re.findall(
        r"^(?:! |Overfull |Missing character:|LaTeX Warning:|Package (?:natbib|hyperref) Warning:|pdfTeX warning .*destination).*$",
        log,
        flags=re.MULTILINE,
    )
    if issues:
        raise ValueError("\n".join(issues))
    if re.search(r"^Warning--", path.with_suffix(".blg").read_text(), re.MULTILINE):
        raise ValueError("Check BibTeX warnings")
    pdf = path.with_suffix(".pdf")
    text = subprocess.check_output(["pdftotext", str(pdf), "-"], text=True)
    if "??" in text or "onekvcacheformanyloraexperts" not in "".join(text.lower().split()):
        raise ValueError("Invalid title or unresolved cross-reference")
    if "Daoyu Dong" not in text.split("\f")[0] or "Anonymous authors" in text:
        raise ValueError("Incorrect author byline")
    if any(x in text for x in ("Published as a conference paper", "Under review as a conference paper")):
        raise ValueError("The author preview must not claim submission or publication")
    if name == "iclr-preview" and text.count("ICLR 2027 format preview") != text.count("\f"):
        raise ValueError("An author preview page lacks its running header")
    if any(x in text for x in ("Pending table", "Pending analysis", "Chart pending", "TBD", "CHECK")):
        raise ValueError("Incomplete content in the manuscript")
    metadata = subprocess.check_output(["pdfinfo", str(pdf)], text=True)
    if not re.search(r"^Author:\s*Daoyu Dong\s*$", metadata, re.MULTILINE):
        raise ValueError("Incorrect PDF author metadata")
    links = subprocess.check_output(["pdfinfo", "-url", str(pdf)], text=True)
    bib = (BASE.parent / "references.bib").read_text()
    required = {"https://github.com/ddy314/lora-cache"}
    required.update(re.findall(r"https://arxiv\.org/abs/[0-9]{4}\.[0-9]{5}", bib))
    missing = sorted(url for url in required if url not in links)
    if missing:
        raise ValueError(f"Missing project or reference links in {pdf.name}: {missing}")
    print(f"Checked {pdf.name} ({text.count(chr(12))} pages, {len(required)} required links)")


if __name__ == "__main__":
    main(sys.argv[1])
