
import os
import glob
import html
import pandas as pd

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib.enums import TA_CENTER
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    Image,
    PageBreak
)

os.makedirs("submission", exist_ok=True)

output = "submission/assignment_submission.pdf"

styles = getSampleStyleSheet()

title_style = ParagraphStyle(
    "CustomTitle",
    parent=styles["Title"],
    alignment=TA_CENTER,
    fontSize=20,
    leading=25
)

body_style = styles["BodyText"]

doc = SimpleDocTemplate(
    output,
    pagesize=A4,
    rightMargin=40,
    leftMargin=40,
    topMargin=40,
    bottomMargin=40
)

story = []

story.append(Spacer(1, 1.2 * inch))

story.append(Paragraph(
    "BITS WORK INTEGRATED LEARNING PROGRAMMES",
    title_style
))

story.append(Spacer(1, 25))

story.append(Paragraph(
    "M.Tech (AIML / DSE)",
    styles["Heading2"]
))

story.append(Spacer(1, 30))

story.append(Paragraph(
    "MACHINE LEARNING ASSIGNMENT",
    title_style
))

story.append(Spacer(1, 20))

story.append(Paragraph(
    "Adult Census Income Classification",
    styles["Heading2"]
))

story.append(Spacer(1, 50))

details = [
    "Student Name: Senthil Kumar Marimuthu",
    "Student ID: 2026CT05083",
    "Programme: M.Tech (AIML/DSE)",
    "Subject: Machine Learning",
    "Submission Date: 27 November 2026",
    "GitHub Repository: https://github.com/2026ct05083/Adult-Income-Classification"
]

for line in details:
    story.append(Paragraph(html.escape(line), body_style))
    story.append(Spacer(1, 15))

story.append(PageBreak())

story.append(Paragraph(
    "Model Evaluation Results",
    styles["Title"]
))

story.append(Spacer(1, 15))

results = pd.read_csv("results/model_comparison.csv")

columns = [
    "Model", "Accuracy", "AUC",
    "Precision", "Recall", "F1", "MCC"
]

table_data = [[
    "Model", "Accuracy", "AUC",
    "Precision", "Recall", "F1", "MCC"
]]

for _, row in results.iterrows():
    table_data.append([
        str(row["Model"]),
        *[f'{row[c]:.4f}' for c in columns[1:]]
    ])

table = Table(
    table_data,
    colWidths=[
        1.45 * inch,
        0.70 * inch,
        0.55 * inch,
        0.72 * inch,
        0.62 * inch,
        0.55 * inch,
        0.55 * inch
    ],
    repeatRows=1
)

table.setStyle(TableStyle([
    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#17365D")),
    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
    ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
    ("FONTSIZE", (0, 0), (-1, -1), 7),
    ("ALIGN", (1, 1), (-1, -1), "CENTER"),
    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [
        colors.white,
        colors.HexColor("#EAF0F7")
    ])
]))

story.append(table)

story.append(Spacer(1, 20))

winner = results.loc[results["F1"].idxmax(), "Model"]

story.append(Paragraph(
    "Overall Winner: " + str(winner),
    styles["Heading2"]
))

graphs = [
    ("results/class_distribution.png", "Class Distribution"),
    ("results/model_comparison.png", "Model Comparison"),
    ("results/confusion_matrices.png", "Confusion Matrices")
]

for path, heading in graphs:
    if os.path.exists(path):
        story.append(PageBreak())
        story.append(Paragraph(
            heading,
            styles["Heading1"]
        ))
        story.append(Spacer(1, 15))
        story.append(Image(
            path,
            width=6.2 * inch,
            height=4.0 * inch,
            kind="proportional"
        ))

screenshots = sorted(
    glob.glob("submission/vlab_screenshots/*.png")
)

if screenshots:
    story.append(PageBreak())
    story.append(Paragraph(
        "BITS Virtual Lab Execution Screenshots",
        styles["Title"]
    ))

    for screenshot in screenshots:
        story.append(Spacer(1, 15))
        story.append(Image(
            screenshot,
            width=6.2 * inch,
            height=5.0 * inch,
            kind="proportional"
        ))

if os.path.exists("README.md"):
    story.append(PageBreak())

    story.append(Paragraph(
        "GitHub README Documentation",
        styles["Title"]
    ))

    story.append(Spacer(1, 15))

    with open("README.md", "r", encoding="utf-8") as file:
        for line in file:
            line = line.rstrip()

            if line.startswith("# "):
                story.append(Paragraph(
                    html.escape(line[2:]),
                    styles["Heading1"]
                ))

            elif line.startswith("## "):
                story.append(Paragraph(
                    html.escape(line[3:]),
                    styles["Heading2"]
                ))

            elif line.startswith("### "):
                story.append(Paragraph(
                    html.escape(line[4:]),
                    styles["Heading3"]
                ))

            elif line:
                story.append(Paragraph(
                    html.escape(line),
                    body_style
                ))

            else:
                story.append(Spacer(1, 5))

doc.build(story)

print("PDF created successfully:", output)
