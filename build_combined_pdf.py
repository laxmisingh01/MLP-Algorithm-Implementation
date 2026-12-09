"""Build one complete PDF from the methodology report, figures, and result CSVs."""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np
from pypdf import PdfWriter

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (BaseDocTemplate, Frame, Image, LongTable, NextPageTemplate,
    PageBreak, PageTemplate, Paragraph, Spacer, TableStyle, KeepTogether)

PARAMS = ("w", "lambda", "alpha", "beta")
MODEL_SHORT = {"MLP_histogram_parameter": "H/P", "MLP_histogram_hybrid": "H/H",
               "MLP_histogram_plus_statistics_parameter": "H+S/P",
               "MLP_histogram_plus_statistics_hybrid": "H+S/H",
               "histogram": "H", "histogram_plus_statistics": "H+S"}


def inline_markup(text: str) -> str:
    replacements = ((r"\hat{\theta}", "θ̂"), (r"\theta", "θ"), (r"\lambda", "λ"),
        (r"\alpha", "α"), (r"\beta", "β"), (r"\Gamma", "Γ"), (r"\infty", "∞"),
        (r"\times", "×"), (r"\ge", "≥"), (r"\le", "≤"), (r"\exp", "exp"),
        (r"\(", ""), (r"\)", ""))
    for source, target in replacements:
        text = text.replace(source, target)
    text = escape(text)
    text = re.sub(r"`([^`]+)`", r'<font name="DejaVuSansMono">\1</font>', text)
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"<i>\1</i>", text)
    return text


def math_text(value: str) -> str:
    value = value.replace("\\[", "").replace("\\]", "").replace("\\\\", " ")
    value = value.replace("\\qquad", "    ").replace("\\quad", " ").replace("\\;", " ").replace("\\,", " ")
    value = value.replace("\\left", "").replace("\\right", "")
    # Convert LaTeX fractions while respecting nested braces in powers/groups.
    while "\\frac{" in value:
        start = value.index("\\frac{")
        cursor = start + len("\\frac")
        groups = []
        for _ in range(2):
            if cursor >= len(value) or value[cursor] != "{":
                break
            depth = 0; end = cursor
            while end < len(value):
                if value[end] == "{": depth += 1
                elif value[end] == "}":
                    depth -= 1
                    if depth == 0: break
                end += 1
            groups.append(value[cursor+1:end])
            cursor = end + 1
        if len(groups) != 2:
            value = value.replace("\\frac", "")
        else:
            numerator = math_text(groups[0])
            denominator = math_text(groups[1])
            value = value[:start] + f"({numerator})/({denominator})" + value[cursor:]
    value = value.replace("\\theta", "θ").replace("\\lambda", "λ").replace("\\alpha", "α")
    value = value.replace("\\beta", "β").replace("\\Gamma", "Γ").replace("\\infty", "∞")
    value = value.replace("\\exp", "exp").replace("\\times", "×").replace("\\hat", "ˆ")
    value = re.sub(r"\\text\{([^{}]*)\}", r"\1", value)
    return value.strip()


def parse_report(path: Path, styles: dict, landscape_width: float) -> list:
    lines = path.read_text(encoding="utf-8").splitlines()
    story = []
    paragraph_lines: list[str] = []
    in_code = False
    code_lines: list[str] = []
    in_math = False
    equation_lines: list[str] = []

    def flush_paragraph():
        if paragraph_lines:
            story.append(Paragraph(inline_markup(" ".join(paragraph_lines)), styles["BodyTextCustom"]))
            story.append(Spacer(1, 3))
            paragraph_lines.clear()

    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith("```"):
            flush_paragraph()
            if in_code:
                code = "\n".join(code_lines)
                story.append(Paragraph(inline_markup(code).replace("\n", "<br/>"), styles["CodeCustom"]))
                story.append(Spacer(1, 5)); code_lines.clear(); in_code = False
            else:
                in_code = True
            i += 1; continue
        if in_code:
            code_lines.append(line); i += 1; continue
        if "\\[" in line:
            flush_paragraph(); in_math = True; equation_lines.append(line)
            if "\\]" in line:
                story.append(Paragraph(inline_markup(math_text(" ".join(equation_lines))), styles["EquationCustom"]))
                story.append(Spacer(1, 6)); equation_lines.clear(); in_math = False
            i += 1; continue
        if in_math:
            equation_lines.append(line)
            if "\\]" in line:
                story.append(Paragraph(inline_markup(math_text(" ".join(equation_lines))), styles["EquationCustom"]))
                story.append(Spacer(1, 6)); equation_lines.clear(); in_math = False
            i += 1; continue
        if line.startswith("|"):
            flush_paragraph(); table_lines = []
            while i < len(lines) and lines[i].startswith("|"):
                if not re.match(r"^\|\s*:?-+", lines[i]):
                    table_lines.append(lines[i])
                i += 1
            cells = [[c.strip() for c in row.strip().strip("|").split("|")] for row in table_lines]
            data = [[Paragraph(inline_markup(c), styles["TinyTable"]) for c in row] for row in cells]
            if data:
                cols = max(map(len, data)); widths = [landscape_width / cols] * cols
                table = LongTable(data, colWidths=widths, repeatRows=1, hAlign="LEFT")
                table.setStyle(TableStyle([
                    ("BACKGROUND", (0,0), (-1,0), colors.HexColor("#18324A")),
                    ("TEXTCOLOR", (0,0), (-1,0), colors.white),
                    ("FONTNAME", (0,0), (-1,0), "DejaVuSans-Bold"),
                    ("BACKGROUND", (0,1), (-1,-1), colors.HexColor("#F4F7FA")),
                    ("GRID", (0,0), (-1,-1), .25, colors.HexColor("#B5C1CB")),
                    ("VALIGN", (0,0), (-1,-1), "MIDDLE"),
                    ("LEFTPADDING", (0,0), (-1,-1), 3), ("RIGHTPADDING", (0,0), (-1,-1), 3),
                    ("TOPPADDING", (0,0), (-1,-1), 3), ("BOTTOMPADDING", (0,0), (-1,-1), 3),
                ]))
                story += [NextPageTemplate("Landscape"), PageBreak(), table, PageBreak(), NextPageTemplate("Portrait")]
            continue
        if not line.strip():
            flush_paragraph(); i += 1; continue
        if line.startswith("# "):
            flush_paragraph(); story.append(Paragraph(inline_markup(line[2:]), styles["TitleCustom"])); i += 1; continue
        if line.startswith("## "):
            flush_paragraph(); story.append(Paragraph(inline_markup(line[3:]), styles["Heading1Custom"])); i += 1; continue
        if line.startswith("### "):
            flush_paragraph(); story.append(Paragraph(inline_markup(line[4:]), styles["Heading2Custom"])); i += 1; continue
        bullet_match = re.match(r"^\s*[-*]\s+(.*)$", line)
        numbered_match = re.match(r"^\s*(\d+)\.\s+(.*)$", line)
        if bullet_match:
            flush_paragraph(); story.append(Paragraph("•  " + inline_markup(bullet_match.group(1)), styles["BulletCustom"]))
        elif numbered_match:
            flush_paragraph(); story.append(Paragraph(numbered_match.group(1) + ".  " + inline_markup(numbered_match.group(2)), styles["BulletCustom"]))
        else:
            paragraph_lines.append(line.strip())
        i += 1
    flush_paragraph()
    return story


def page_decor(canvas, doc):
    canvas.saveState()
    w, h = doc.pagesize
    canvas.setStrokeColor(colors.HexColor("#D6DEE5")); canvas.setLineWidth(.5)
    canvas.line(18*mm, 15*mm, w-18*mm, 15*mm)
    canvas.setFont("DejaVuSans", 7); canvas.setFillColor(colors.HexColor("#536270"))
    canvas.drawString(18*mm, 10*mm, "UWOC EG MLP | Synthetic simulation report")
    canvas.drawRightString(w-18*mm, 10*mm, f"Page {doc.page}")
    canvas.restoreState()


def add_cover(story: list, styles: dict):
    story.extend([Spacer(1, 38*mm), Paragraph("UWOC Channel Parameter Estimation", styles["CoverTitle"]),
        Paragraph("Combined methodology, model results, robustness study, and integration outputs", styles["CoverSubtitle"]),
        Spacer(1, 15*mm), Paragraph("Exponential-Gamma mixture | Constrained MLP | Stages 1-9", styles["CoverMeta"]),
        Spacer(1, 8*mm), Paragraph("Project results compiled 8 December 2026", styles["CoverMeta"]),
        Spacer(1, 24*mm), Paragraph("Research conclusion", styles["Heading1Custom"]),
        Paragraph("The standalone MLP shows substantial estimation errors on held-out synthetic EG data and underperforms EM on the supplied synthetic bubble-channel traces. An MLP-initialized histogram-MSE refinement improves the histogram fit over EM on all ten supplied synthetic conditions, but this is a hybrid optimizer, not a pure MLP result. The files are not the paper's raw measurements; real-world UWOC superiority is not established.", styles["CoverSummary"]),
        PageBreak()])


def data_table(rows: list[dict], columns: list[tuple[str, str]], styles: dict, width: float,
               font_size: float = 5.0, max_rows: int | None = None) -> LongTable:
    style = ParagraphStyle("DataCell", parent=styles["TinyTable"], fontName="DejaVuSans", fontSize=font_size,
                           leading=font_size+1.1, alignment=TA_LEFT, wordWrap="CJK")
    head_style = ParagraphStyle("DataHead", parent=style, fontName="DejaVuSans-Bold", textColor=colors.white)
    data = [[Paragraph(escape(label), head_style) for _, label in columns]]
    use_rows = rows if max_rows is None else rows[:max_rows]
    for row in use_rows:
        cells = []
        for key, _label in columns:
            value = row.get(key, "")
            if value is None:
                text = ""
            elif key in ("algorithm", "algorithm_a", "algorithm_b"):
                text = MODEL_SHORT.get(str(value), str(value))
            elif key == "feature_variant":
                text = MODEL_SHORT.get(str(value), str(value))
            elif key == "loss":
                text = "P" if str(value) == "parameter" else "H" if str(value) == "hybrid" else str(value)
            elif key.endswith("_comparability") and str(value).startswith("comparable"):
                text = "same definition"
            elif key.endswith("_comparability") and str(value).startswith("skipped"):
                text = "skipped"
            elif isinstance(value, float):
                text = f"{value:.5g}"
            else:
                text = str(value)
                try:
                    number = float(text)
                    if np.isfinite(number):
                        text = str(int(number)) if number.is_integer() else f"{number:.5g}"
                except ValueError:
                    pass
            cells.append(Paragraph(escape(text), style))
        data.append(cells)
    widths = [width / len(columns)] * len(columns)
    table = LongTable(data, colWidths=widths, repeatRows=1, hAlign="LEFT")
    table.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,0), colors.HexColor("#18324A")),
        ("TEXTCOLOR", (0,0), (-1,0), colors.white),
        ("ROWBACKGROUNDS", (0,1), (-1,-1), [colors.white, colors.HexColor("#F2F6F9")]),
        ("GRID", (0,0), (-1,-1), .2, colors.HexColor("#BCC7D0")),
        ("VALIGN", (0,0), (-1,-1), "MIDDLE"),
        ("LEFTPADDING", (0,0), (-1,-1), 2), ("RIGHTPADDING", (0,0), (-1,-1), 2),
        ("TOPPADDING", (0,0), (-1,-1), 2), ("BOTTOMPADDING", (0,0), (-1,-1), 2),
    ]))
    return table


def csv_rows(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def add_appendix_table(story, title, rows, columns, styles, width, note=None):
    story.extend([NextPageTemplate("Landscape"), PageBreak(), Paragraph(escape(title), styles["Heading1Custom"]),
                  Paragraph(f"Rows: {len(rows):,}. Compact model labels: H/P = histogram/parameter loss; H/H = histogram/hybrid; H+S/P and H+S/H = histogram plus statistics.", styles["SmallNote"]),
                  Spacer(1, 4)])
    if note:
        story.extend([Paragraph(escape(note), styles["SmallNote"]), Spacer(1, 4)])
    story.append(data_table(rows, columns, styles, width))


def build(args):
    reportlab_font = Path("C:/Windows/Fonts")
    pdfmetrics.registerFont(TTFont("DejaVuSans", str(reportlab_font / "arial.ttf")))
    pdfmetrics.registerFont(TTFont("DejaVuSans-Bold", str(reportlab_font / "arialbd.ttf")))
    pdfmetrics.registerFont(TTFont("DejaVuSans-Italic", str(reportlab_font / "ariali.ttf")))
    pdfmetrics.registerFont(TTFont("DejaVuSansMono", str(reportlab_font / "consola.ttf")))
    styles = getSampleStyleSheet()
    custom_styles = {
        "TitleCustom": ParagraphStyle("TitleCustom", fontName="DejaVuSans-Bold", fontSize=23, leading=28, textColor=colors.HexColor("#18324A"), spaceAfter=12),
        "Heading1Custom": ParagraphStyle("Heading1Custom", fontName="DejaVuSans-Bold", fontSize=15, leading=19, textColor=colors.HexColor("#18324A"), spaceBefore=13, spaceAfter=7, keepWithNext=True),
        "Heading2Custom": ParagraphStyle("Heading2Custom", fontName="DejaVuSans-Bold", fontSize=11.5, leading=15, textColor=colors.HexColor("#2B5A7A"), spaceBefore=10, spaceAfter=5, keepWithNext=True),
        "BodyTextCustom": ParagraphStyle("BodyTextCustom", fontName="DejaVuSans", fontSize=8.4, leading=12, alignment=TA_LEFT, spaceAfter=3),
        "BulletCustom": ParagraphStyle("BulletCustom", fontName="DejaVuSans", fontSize=8.1, leading=11, leftIndent=13, firstLineIndent=-8, spaceAfter=2),
        "EquationCustom": ParagraphStyle("EquationCustom", fontName="DejaVuSans", fontSize=9, leading=13, leftIndent=18, textColor=colors.HexColor("#263746"), backColor=colors.HexColor("#F2F6F9"), borderPadding=5),
        "CodeCustom": ParagraphStyle("CodeCustom", fontName="DejaVuSansMono", fontSize=7.3, leading=10, leftIndent=10, backColor=colors.HexColor("#F2F4F6"), borderPadding=5, spaceAfter=5),
        "TinyTable": ParagraphStyle("TinyTable", fontName="DejaVuSans", fontSize=6.7, leading=8.2, wordWrap="CJK"),
        "SmallNote": ParagraphStyle("SmallNote", fontName="DejaVuSans", fontSize=7.4, leading=10, textColor=colors.HexColor("#4D5A64")),
        "CoverTitle": ParagraphStyle("CoverTitle", fontName="DejaVuSans-Bold", fontSize=27, leading=33, alignment=TA_CENTER, textColor=colors.HexColor("#18324A")),
        "CoverSubtitle": ParagraphStyle("CoverSubtitle", fontName="DejaVuSans", fontSize=14, leading=20, alignment=TA_CENTER, textColor=colors.HexColor("#355C76")),
        "CoverMeta": ParagraphStyle("CoverMeta", fontName="DejaVuSans", fontSize=10, leading=15, alignment=TA_CENTER, textColor=colors.HexColor("#536270")),
        "CoverSummary": ParagraphStyle("CoverSummary", fontName="DejaVuSans", fontSize=11, leading=16, alignment=TA_LEFT, borderColor=colors.HexColor("#B7C7D3"), borderWidth=.7, borderPadding=10, backColor=colors.HexColor("#F5F8FA")),
        "FigureCaption": ParagraphStyle("FigureCaption", fontName="DejaVuSans", fontSize=9, leading=12, alignment=TA_CENTER, textColor=colors.HexColor("#35424C")),
    }
    for custom_style in custom_styles.values():
        styles.add(custom_style)
    portrait_w, portrait_h = A4
    landscape_w, landscape_h = landscape(A4)
    left = right = 19*mm; bottom = 22*mm; top = 18*mm
    pframe = Frame(left, bottom, portrait_w-left-right, portrait_h-top-bottom, id="portrait-frame", leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
    lframe = Frame(left, bottom, landscape_w-left-right, landscape_h-top-bottom, id="landscape-frame", leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    doc = BaseDocTemplate(str(args.output), pagesize=A4, leftMargin=left, rightMargin=right,
        topMargin=top, bottomMargin=bottom, title="UWOC EG MLP - Complete Results",
        author="UWOC EG MLP research project", subject="Combined methodology and synthetic results")
    doc.addPageTemplates([PageTemplate(id="Portrait", frames=pframe, onPage=page_decor),
                          PageTemplate(id="Landscape", frames=lframe, pagesize=landscape(A4), onPage=page_decor)])
    story = []
    add_cover(story, styles)
    story += [Paragraph("Contents", styles["Heading1Custom"]),
        Paragraph("Part I. Methodology and conclusions", styles["BodyTextCustom"]),
        Paragraph("Part II. Consolidated figures", styles["BodyTextCustom"]),
        Paragraph("Part III. Aggregate result tables", styles["BodyTextCustom"]),
        Paragraph("Part IV. Detailed per-dataset result tables", styles["BodyTextCustom"]),
        Paragraph("Part V. MLP export and estimator-comparison interface", styles["BodyTextCustom"]),
        Paragraph("Part VI. Synthetic bubble-channel EM and MLP results", styles["BodyTextCustom"]),
        Paragraph("Part VII. One-page presentation summary", styles["BodyTextCustom"]), PageBreak()]
    story += parse_report(args.report, styles, landscape_w-left-right)

    # Append high-resolution figures from Stages 5-7.
    figures = [
        (args.stage7 / "01_pdf_true_vs_estimated.png", "Figure 1. True and MLP-estimated EG PDFs on a held-out sample set."),
        (args.stage7 / "02_histogram_with_estimated_pdf.png", "Figure 2. Empirical histogram and estimated PDF for a held-out realization."),
        (args.stage7 / "03_training_validation_loss.png", "Figure 3. Training and validation loss histories for the four selected checkpoints."),
        (args.stage7 / "04_true_vs_predicted_scatter.png", "Figure 4. Parameter predictions; all points share the same held-out ground-truth combination."),
        (args.stage7 / "05_parameter_mae_rmse.png", "Figure 5. Parameter-wise held-out MAE and RMSE."),
        (args.stage7 / "06_error_vs_sample_size.png", "Figure 6. Held-out normalized parameter RMSE by sample size; bars show five-realization dispersion."),
        (args.stage7 / "07_error_vs_noise.png", "Figure 7. Held-out error by multiplicative lognormal noise level."),
        (args.stage7 / "08_inference_time.png", "Figure 8. Batch-size-one forward-pass timing on the recorded CPU."),
        (args.stage7 / "09_parameter_error_distributions.png", "Figure 9. Distribution of normalized parameter errors across held-out records."),
        (args.stage6 / "cross_validation_generalization.png", "Figure 10. Six-fold grouped held-out generalization by parameter combination and sample size."),
        (args.stage6 / "noise_robustness.png", "Figure 11. Grouped cross-validation error under measurement-noise stress."),
        (args.stage6 / "boundary_parameter_stress.png", "Figure 12. Error on near-range and extrapolated boundary combinations."),
        (args.stage5 / "example_cdf.png", "Figure 13. Example empirical CDF compared with the MLP-estimated EG CDF."),
    ]
    for figure_path, caption in figures:
        if not figure_path.exists():
            continue
        story += [NextPageTemplate("Portrait"), PageBreak()]
        img = Image(str(figure_path))
        max_w, max_h = portrait_w-2*left, portrait_h-2*bottom-20*mm
        scale = min(max_w/img.imageWidth, max_h/img.imageHeight)
        img.drawWidth = img.imageWidth*scale; img.drawHeight = img.imageHeight*scale
        story.extend([img, Spacer(1, 4), Paragraph(escape(caption), styles["FigureCaption"])])

    st5, st6, st7 = args.stage5, args.stage6, args.stage7
    tables = [
        ("Stage 5 aggregate held-out results", csv_rows(st5 / "mlp_test_summary.csv"),
         [("feature_variant","Feature"),("loss","Loss"),("sample_size","n"),("noise_log_sigma","Noise σ"),("independent_realizations","N"),
          ("parameter_normalized_mae_mean","Norm MAE μ"),("parameter_normalized_mae_std","Norm MAE SD"),
          ("parameter_normalized_rmse_mean","Norm RMSE μ"),("parameter_normalized_rmse_std","Norm RMSE SD"),
          ("ks_distance_mean","KS μ"),("negative_log_likelihood_per_sample_mean","NLL μ"),
          ("pdf_integrated_absolute_error_finite_grid_mean","PDF IAE μ"),("inference_time_ms_mean","Time ms μ")]),
        ("Stage 6 leave-one-combination-out summary", csv_rows(st6 / "leave_one_combo_out_summary.csv"),
         [("holdout_combo","Held-out group"),("feature_variant","Feature"),("loss","Loss"),("sample_size","n"),("noise_log_sigma","Noise σ"),("realization_count","N"),
          ("parameter_normalized_mae_mean","Norm MAE μ"),("parameter_normalized_mae_std","Norm MAE SD"),
          ("parameter_normalized_rmse_mean","Norm RMSE μ"),("parameter_normalized_rmse_std","Norm RMSE SD"),
          ("ks_distance_mean","KS μ"),("negative_log_likelihood_per_sample_mean","NLL μ"),
          ("w_mae","w MAE"),("lambda_mae","λ MAE"),("alpha_mae","α MAE"),("beta_mae","β MAE")]),
        ("Stage 6 boundary-stress summary", csv_rows(st6 / "boundary_stress_summary.csv"),
         [("parameter_combo_id","Stress group"),("feature_variant","Feature"),("loss","Loss"),("sample_size","n"),("noise_log_sigma","Noise σ"),("realization_count","N"),
          ("parameter_normalized_rmse_mean","Norm RMSE μ"),("parameter_normalized_rmse_std","Norm RMSE SD"),
          ("ks_distance_mean","KS μ"),("negative_log_likelihood_per_sample_mean","NLL μ"),
          ("w_mae","w MAE"),("lambda_mae","λ MAE"),("alpha_mae","α MAE"),("beta_mae","β MAE")]),
        ("Stage 8 method summary (MLP variants only; no EM/MoM input supplied)", csv_rows(args.integration / "comparison" / "method_summary.csv"),
         [("algorithm","Algorithm"),("sample_size","n"),("noise_model","Noise model"),("noise_level","Noise level"),("dataset_count","N"),
          ("parameter_mae_mean","MAE μ"),("parameter_rmse_mean","RMSE μ"),("ks_distance_mean","KS μ"),
          ("negative_log_likelihood_per_sample_mean","NLL μ"),("inference_time_ms_mean","Time ms μ")]),
        ("Stage 8 matched method-pair comparison", csv_rows(args.integration / "comparison" / "matched_comparisons.csv"),
         [("dataset_id","Dataset"),("algorithm_a","Method A"),("algorithm_b","Method B"),("sample_size","n"),("noise_model","Noise model"),("noise_level","Noise"),
          ("parameter_mae_delta_b_minus_a","MAE Δ B-A"),("parameter_rmse_delta_b_minus_a","RMSE Δ B-A"),
          ("ks_distance_delta_b_minus_a","KS Δ B-A"),("negative_log_likelihood_per_sample_delta_b_minus_a","NLL Δ B-A"),
          ("inference_time_ms_delta_b_minus_a","Time Δ ms"),("pdf_integrated_absolute_error_comparability","PDF comparability")]),
    ]
    body_w = landscape_w - 2*left
    for title, rows, cols in tables:
        add_appendix_table(story, title, rows, cols, styles, body_w, "Aggregate means/standard deviations use the independent realizations within each condition. Stage 8 comparisons currently cover MLP variants only.")

    # Detailed per-dataset parameter estimates and errors from all result records.
    detailed_sets = [
        ("Stage 5 per-dataset parameter estimates and absolute errors", csv_rows(st5 / "mlp_test_results.csv"), "dataset_id", None),
        ("Stage 6 grouped-CV per-dataset parameter estimates and errors", csv_rows(st6 / "leave_one_combo_out_results.csv"), "dataset_id", "holdout_combo"),
        ("Stage 6 boundary per-dataset parameter estimates and errors", csv_rows(st6 / "boundary_stress_results.csv"), "dataset_id", "parameter_combo_id"),
    ]
    for title, rows, id_key, group_key in detailed_sets:
        cols = [(id_key,"Dataset")]
        if group_key: cols.append((group_key,"Group"))
        cols += [("feature_variant","Feature"),("loss","Loss"),("sample_size","n"),("noise_log_sigma","Noise σ")]
        for p, glyph in zip(PARAMS,("w","λ","α","β")):
            cols += [(f"{p}_true",f"{glyph} true"),(f"{p}_pred",f"{glyph} pred"),(f"{p}_absolute_error",f"|{glyph} err|")]
        add_appendix_table(story, title, rows, cols, styles, body_w, "Parameter values and absolute errors are reported per generated sample set; the dataset ID identifies the realization.")

    # Detailed fit, likelihood, distribution, and runtime results for all test/CV/boundary rows.
    metrics_sets = [
        ("Stage 5 per-dataset fit and runtime metrics", csv_rows(st5 / "mlp_test_results.csv"), "dataset_id", None, True),
        ("Stage 6 grouped-CV per-dataset fit metrics", csv_rows(st6 / "leave_one_combo_out_results.csv"), "dataset_id", "holdout_combo", False),
        ("Stage 6 boundary per-dataset fit metrics", csv_rows(st6 / "boundary_stress_results.csv"), "dataset_id", "parameter_combo_id", False),
    ]
    for title, rows, id_key, group_key, stage5 in metrics_sets:
        cols = [(id_key,"Dataset")]
        if group_key: cols.append((group_key,"Group"))
        cols += [("feature_variant","Feature"),("loss","Loss"),("sample_size","n"),("noise_log_sigma","Noise σ"),
                 ("parameter_normalized_mae","Norm MAE"),("parameter_normalized_rmse","Norm RMSE"),
                 ("ks_distance","KS"),("negative_log_likelihood_per_sample","NLL/sample")]
        if stage5:
            cols += [("pdf_integrated_absolute_error_finite_grid","PDF IAE"),("pdf_integrated_squared_error_finite_grid","PDF ISE"),("inference_time_ms","Time ms")]
        add_appendix_table(story, title, rows, cols, styles, body_w, "PDF distances use the finite grid documented in the methods; Stage 6 does not include PDF distance or timing columns.")

    story += [NextPageTemplate("Portrait"), PageBreak(), Paragraph("Appendix: comparison interface status", styles["Heading1Custom"]),
        Paragraph("The standardized MLP file contains 400 records. The comparison smoke run produced 80 method-condition summaries and 600 matched pairs among four MLP variants. No external EM or MoM result file was available; therefore the pairwise rows in this PDF are MLP-variant comparisons only and do not compare traditional estimators.", styles["BodyTextCustom"]),
        Paragraph("External CSV requirements and command examples are documented in the project integration schema and README. The canonical matching key is dataset_id, sample_size, noise_model, and noise_level. PDF distances are compared only when their metric-definition strings match.", styles["BodyTextCustom"])]
    # Append the supplied bubble-channel data comparison, distinguishing the
    # standalone MLP from MLP-initialized histogram-MSE refinement.
    paper_dir = Path("paper_dataset_mlp")
    if (paper_dir / "comparison_summary.md").exists():
        story += [NextPageTemplate("Portrait"), PageBreak(),
                  Paragraph("Part VI. Synthetic bubble-channel EM and MLP results", styles["TitleCustom"]), Spacer(1, 6)]
        story += parse_report(paper_dir / "comparison_summary.md", styles, landscape_w-left-right)
        for rel, caption in [
            ("three_method_comparison.png", "Figure 14. Fit MSE and R-squared across EM, standalone MLP, and MLP-initialized MSE refinement."),
            ("eg_fit_overlay.png", "Figure 15. Empirical synthetic irradiance histograms with fitted EM and standalone MLP EG densities.")]:
            img_path = paper_dir / rel
            if img_path.exists():
                story += [NextPageTemplate("Landscape"), PageBreak()]
                img = Image(str(img_path))
                max_w, max_h = landscape_w-2*left, landscape_h-2*bottom-18*mm
                scale = min(max_w/img.imageWidth, max_h/img.imageHeight)
                img.drawWidth = img.imageWidth*scale; img.drawHeight = img.imageHeight*scale
                story.extend([img, Spacer(1, 4), Paragraph(escape(caption), styles["FigureCaption"])])
        metric_rows = csv_rows(paper_dir / "condition_results.csv")
        refined_rows = {r["dataset"]: r for r in csv_rows(paper_dir / "refinement_results.csv")}
        combined = []
        for row in metric_rows:
            ref = refined_rows[row["dataset"]]
            combined.append({**row, "refined_mse": ref["mse"], "refined_r_squared": ref["r_squared"],
                             "refinement_ms": ref["refinement_ms"]})
        story += [NextPageTemplate("Landscape"), PageBreak()]
        add_appendix_table(story, "Bubble-channel per-condition goodness of fit", combined,
            [("water_type","Water"),("bubble_flow_L_min","BL L/min"),("em_mse","EM MSE"),("em_r_squared","EM R²"),
             ("mlp_mse","MLP MSE"),("mlp_r_squared","MLP R²"),("refined_mse","MLP+refine MSE"),
             ("refined_r_squared","MLP+refine R²"),("refinement_ms","Refine ms")], styles, body_w,
            "All methods use identical bins within each condition. MLP-only is under EM; MLP-initialized direct histogram-MSE refinement is a separate hybrid method.")
        parameter_rows = []
        for row in metric_rows:
            for method, prefix in (("EM","em"),("MLP only","mlp")):
                parameter_rows.append({"water_type":row["water_type"],"bubble_flow_L_min":row["bubble_flow_L_min"],
                    "method":method, **{p:row[f"{prefix}_{p}"] for p in PARAMS}})
        for row in combined:
            ref=refined_rows[row["dataset"]]
            parameter_rows.append({"water_type":row["water_type"],"bubble_flow_L_min":row["bubble_flow_L_min"],
                "method":"MLP + MSE refine", **{p:ref[p] for p in PARAMS}})
        add_appendix_table(story, "Bubble-channel per-condition EG parameter estimates", parameter_rows,
            [("water_type","Water"),("bubble_flow_L_min","BL L/min"),("method","Estimator"),
             ("w","w"),("lambda","lambda"),("alpha","alpha"),("beta","beta")], styles, body_w,
            "The MLP + MSE refine rows follow per-condition nonlinear fitting initialized from the MLP output; they are not raw neural-network predictions.")
    doc.build(story)
    # Include the paper-style Exponential-Gamma/Exponential-Lognormal figures
    # and grouped fit table as vector PDF pages in the single combined output.
    paper_pages = [Path("paper_dataset_mlp/paper_style_water_plots.pdf"),
                   Path("paper_dataset_mlp/paper_style_fit_table.pdf"),
                   Path("paper_dataset_mlp/mlp_pipeline_and_metrics_one_page.pdf")]
    existing_pages = [p for p in paper_pages if p.exists()]
    if existing_pages:
        temp_output = args.output.with_name(args.output.stem + "_combined_tmp.pdf")
        writer = PdfWriter()
        writer.append(str(args.output))
        for appendix_pdf in existing_pages:
            writer.append(str(appendix_pdf))
        with temp_output.open("wb") as stream:
            writer.write(stream)
        temp_output.replace(args.output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=Path("reports/uwoc_eg_mlp_methodology_results.md"))
    parser.add_argument("--stage5", type=Path, default=Path("results/stage5"))
    parser.add_argument("--stage6", type=Path, default=Path("results/stage6"))
    parser.add_argument("--stage7", type=Path, default=Path("results/stage7"))
    parser.add_argument("--integration", type=Path, default=Path("integration"))
    parser.add_argument("--output", type=Path, default=Path("output/pdf/uwoc_eg_mlp_complete_results.pdf"))
    args = parser.parse_args()
    build(args)
    print(f"Created {args.output}")


if __name__ == "__main__":
    main()
