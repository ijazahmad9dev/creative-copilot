"""Builds samples/brand_guide.pdf from samples/brand_guide.txt (a page break is the line `=== PAGE ===`).
Needs reportlab (in requirements-dev.txt). The PDF is committed, so you only need this to regenerate it."""
from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer
from xml.sax.saxutils import escape

root = Path(__file__).resolve().parent.parent / "samples"
styles = getSampleStyleSheet()
story = []
for line in (root / "brand_guide.txt").read_text().splitlines():
    if line.strip() == "=== PAGE ===":
        story.append(PageBreak())
    elif line.startswith("# "):
        story.append(Paragraph(escape(line[2:]), styles["Title"]))
    elif line.startswith("## "):
        story += [Spacer(1, 8), Paragraph(escape(line[3:]), styles["Heading2"])]
    elif line.strip():
        story += [Paragraph(escape(line), styles["BodyText"]), Spacer(1, 4)]
SimpleDocTemplate(str(root / "brand_guide.pdf"), pagesize=A4, title="Noor Atelier Brand Guide").build(story)
print("wrote", root / "brand_guide.pdf")
