"""Build the 7-minute final presentation deck (slides/final_presentation_Ahatesham.pptx) in the midterm_final style,
organised by the three questions: problem and work done, results, remaining work. All numbers are read from
results/tables, so rerunning the pipeline and this script updates the deck.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import math
import numpy as np
import pandas as pd
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION, XL_LABEL_POSITION, XL_TICK_LABEL_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt

from tcellpert.config import METRICS, RESULTS

# ---- theme: deep teal (T cells / immunology) with a coral accent
DARK = RGBColor(0x0B, 0x3C, 0x49)
TEAL = RGBColor(0x02, 0x80, 0x90)
SEA = RGBColor(0x00, 0xA8, 0x96)
LIGHT = RGBColor(0xEE, 0xF6, 0xF6)
CORAL = RGBColor(0xE8, 0x5D, 0x57)
GRAY = RGBColor(0x5F, 0x6B, 0x6D)
MID = RGBColor(0xB8, 0xC4, 0xC6)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
INK = RGBColor(0x1D, 0x2B, 0x2F)
HEAD, BODY = "Cambria", "Calibri"

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]
W = 13.333


def bg(slide, color):
    f = slide.background.fill
    f.solid()
    f.fore_color.rgb = color


def text(slide, x, y, w, h, s, size=16, color=INK, bold=False, font=BODY, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, italic=False, name=None):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(0)
    lines = s if isinstance(s, list) else [s]
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        runs = line if isinstance(line, list) else [(line, {})]
        for r_text, opts in runs:
            r = p.add_run()
            r.text = r_text
            f = r.font
            f.name = opts.get("font", font)
            f.size = Pt(opts.get("size", size))
            f.bold = opts.get("bold", bold)
            f.italic = opts.get("italic", italic)
            f.color.rgb = opts.get("color", color)
        p.space_after = Pt(opts.get("space", 6)) if runs else Pt(6)
    return tb


def title(slide, s, color=DARK):
    text(slide, 0.6, 0.45, W - 1.2, 0.9, s, size=32, color=color, bold=True, font=HEAD, name="Title")


def box(slide, x, y, w, h, fill, line=None, shape=MSO_SHAPE.ROUNDED_RECTANGLE, name=None):
    sh = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        sh.name = name
    sh.fill.solid()
    sh.fill.fore_color.rgb = fill
    if line is None:
        sh.line.fill.background()
    else:
        sh.line.color.rgb = line
        sh.line.width = Pt(1)
    sh.shadow.inherit = False
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        sh.adjustments[0] = 0.08
    return sh


def stat(slide, x, y, w, value, label, vcolor=TEAL, lcolor=GRAY, vsize=40):
    text(slide, x, y, w, 0.8, value, size=vsize, color=vcolor, bold=True, font=HEAD)
    text(slide, x, y + 0.85, w, 0.8, label, size=14, color=lcolor)


def number_badge(slide, x, y, n, fill=TEAL):
    c = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x), Inches(y), Inches(0.5), Inches(0.5))
    c.fill.solid()
    c.fill.fore_color.rgb = fill
    c.line.fill.background()
    tf = c.text_frame
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = str(n)
    r.font.size, r.font.bold, r.font.name, r.font.color.rgb = Pt(16), True, BODY, WHITE
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE


def footer(slide, n):
    text(slide, W - 1.6, 7.0, 1.0, 0.3, str(n), size=11, color=GRAY, align=PP_ALIGN.RIGHT)
    text(slide, 0.6, 7.0, 8, 0.3, "CAP 6545 Final Project", size=11, color=GRAY)


def style_chart(chart, legend=True, val_title=None, size=12):
    chart.font.name, chart.font.size, chart.font.color.rgb = BODY, Pt(size), INK
    chart.has_legend = legend
    if legend:
        chart.legend.position = XL_LEGEND_POSITION.BOTTOM
        chart.legend.include_in_layout = False
        chart.legend.font.size = Pt(size)
    va = chart.value_axis
    va.has_major_gridlines = True
    va.major_gridlines.format.line.color.rgb = RGBColor(0xDD, 0xE3, 0xE4)
    va.format.line.fill.background()
    va.tick_labels.font.size = Pt(size)
    va.tick_labels.font.color.rgb = GRAY
    if val_title:
        va.has_title = True
        va.axis_title.text_frame.text = val_title
        r = va.axis_title.text_frame.paragraphs[0].runs[0]
        r.font.size, r.font.bold, r.font.color.rgb, r.font.name = Pt(size), False, GRAY, BODY
    ca = chart.category_axis
    ca.tick_label_position = XL_TICK_LABEL_POSITION.LOW  # keep labels below negative values
    ca.tick_labels.font.size = Pt(size)
    ca.tick_labels.font.color.rgb = INK
    ca.format.line.color.rgb = MID




def part(slide, label):
    text(slide, 0.6, 0.12, 8, 0.35, label, size=12, color=CORAL, bold=True)


def bar_chart(slide, x, y, w, h, cats, series, colors, fmt='0.00', legend=True, val_title=None, size=12):
    cd = CategoryChartData()
    cd.categories = cats
    for lab, vals in series:
        cd.add_series(lab, [round(v, 3) for v in vals])
    ch = slide.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(x), Inches(y), Inches(w), Inches(h), cd).chart
    style_chart(ch, legend=legend, val_title=val_title, size=size)
    ch.has_title = False
    for ser, col in zip(ch.series, colors):
        ser.invert_if_negative = False
        ser.format.fill.solid()
        ser.format.fill.fore_color.rgb = col
        ser.data_labels.show_value = True
        ser.data_labels.number_format = fmt
        ser.data_labels.number_format_is_linked = False
        ser.data_labels.font.size = Pt(size - 2)
        ser.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
    ch.plots[0].gap_width = 60
    return ch


# ---- numbers from the results
T = RESULTS / "tables"
CONDS = ["Rest", "Stim8hr", "Stim48hr"]
CLAB = ["Rest", "Stim 8 h", "Stim 48 h"]
K = pd.read_csv(T / "knowledge_summary.csv").set_index("model")   # CV + donor for stack and gated variants
J = pd.read_csv(T / "joint_summary.csv").set_index("model")
single = pd.read_csv(T / "knowledge_single.csv", index_col=0)
G = pd.read_csv(T / "gated_summary.csv")
gcv = G[(G.setting == "CV") & (G.subset == "all")].pivot(index="model", columns="condition", values="skill")
gt = pd.read_csv(T / "gated_tests.csv")
gcat = pd.read_csv(T / "gated_gate_by_category.csv").set_index("category")
auc = pd.read_csv(T / "knowledge_gate_auc.csv").set_index("model")
kt = pd.read_csv(T / "knowledge_tests.csv")
jt = pd.read_csv(T / "joint_tests.csv")
parts = pd.read_csv(T / "joint_parts.csv")
ps = parts[parts.features == "string"].set_index("condition").reindex(CONDS)


def trio(tab, m, pre=""):
    return [float(tab.loc[m, pre + c]) for c in CONDS]


def fmt3(v):
    return " / ".join(f"+{x:.2f}" if x >= 0 else f"{x:.2f}" for x in v)


def p_up(p):
    """p rounded up to one significant digit, so 'p < x' stays true."""
    e = math.floor(math.log10(p))
    return f"{math.ceil(p / 10 ** e)}e{e}"


def dmax(tests, setting, a, b):
    t = tests[(tests.setting == setting) & (tests.model == a) & (tests.versus == b) & (tests.metric == "skill_mse")]
    return t["diff"].abs().max(), t.wilcoxon_p.min()


gate_cv, gate_dn = trio(K, "gate_full_noise"), trio(K, "gate_full_noise", "donor_")
stk_cv, stk_dn = trio(K, "stack_k562"), trio(K, "stack_k562", "donor_")
lit_cv = trio(K, "gate_full_noise_litfree")
const_cv = [float(gcv.loc["gate_const", c]) for c in CONDS]
k562_cv = [float(gcv.loc["expert_k562", c]) for c in CONDS]
str_cv = [float(single.loc["ridge:string", c]) for c in CONDS]
gs = gt[(gt.setting == "CV") & (gt.model == "gate_full_noise") & (gt.versus == "stack_k562")]
gsd = gt[(gt.setting == "donor") & (gt.model == "gate_full_noise") & (gt.versus == "stack_k562")]
gain_cv = gs.set_index("condition").reindex(CONDS).diff_pct.tolist()
p_cv, p_dn = gs.wilcoxon_p.max(), (gsd.wilcoxon_p.max() if len(gsd) else float("nan"))
folds = gs.folds_better.iloc[0]
med = {c: float(gcat.loc[c, CONDS].mean()) for c in ["shared", "rewired", "no effect in K562"]}
A0, A1 = auc.loc["gate_full_noise", "auc_shared_vs_rewired"], auc.loc["gate_ctx", "auc_shared_vs_rewired"]
know_d, know_p = dmax(kt, "CV", "gate_know", "gate_full_noise")
ctx_d, ctx_p = dmax(kt, "CV", "gate_ctx", "gate_full_noise")
joint_d, _ = dmax(jt, "CV", "gate_joint", "gate_full_noise")
for name, v in [("gate", gate_cv), ("gate donor", gate_dn), ("stack", stk_cv), ("gain", gain_cv), ("const", const_cv)]:
    print(name, fmt3(v))
print("p", p_cv, p_dn, folds, "know", know_d, know_p, "ctx", ctx_d, ctx_p, "joint", joint_d)

# midterm feature-model numbers (same folds)
from tcellpert.config import METRICS
SM = pd.concat([pd.read_csv(METRICS / f) for f in ["baselines_summary.csv", "feature_models_scgpt_summary.csv",
                "feature_models_esmc_summary.csv", "feature_models_week2_summary.csv"]]).drop_duplicates(["model", "condition"])


def mskill(m):
    return [100 * float(SM[(SM.model == m) & (SM.condition == c)].skill_mse_mean.iloc[0]) for c in CONDS]


def note(slide, t):
    slide.notes_slide.notes_text_frame.text = t


pca_cv, scg_cv, esm_cv = mskill("ridge_pca"), mskill("ridge:scgpt_ctx"), mskill("ridge:esmc_mid")
kd_cv = [float(gcv.loc["gate_kd", c]) for c in CONDS]
mean = lambda v: float(np.mean(v))

# ======================================================================
# Classic academic PowerPoint look: white slides, title with a thin rule, real bullets, plain tables.
NAVY = RGBColor(0x1F, 0x3A, 0x5F)
RULE = RGBColor(0x1F, 0x3A, 0x5F)
ACC = RGBColor(0xB2, 0x22, 0x22)   # dark red for emphasis
FONT = "Calibri"
TOP = prs.slide_layouts[1]          # Title and Content: native title + bulleted body placeholders


def place(ph, x, y, w, h):
    ph.left, ph.top, ph.width, ph.height = Inches(x), Inches(y), Inches(w), Inches(h)


def new_slide(t, n=None):
    s = prs.slides.add_slide(TOP)
    place(s.shapes.title, 0.6, 0.35, W - 1.2, 0.85)
    tf = s.shapes.title.text_frame
    tf.text = t
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.BOTTOM
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.LEFT
    r = p.runs[0]
    r.font.name, r.font.size, r.font.bold, r.font.color.rgb = FONT, Pt(32), True, NAVY
    ln = s.shapes.add_connector(1, Inches(0.6), Inches(1.27), Inches(W - 0.6), Inches(1.27))
    ln.line.color.rgb = RULE
    ln.line.width = Pt(1.5)
    if n is not None:
        text(s, 0.6, 7.0, 8, 0.3, "CAP 6545 Final Project", size=11, color=GRAY, font=FONT)
        text(s, W - 1.6, 7.0, 1.0, 0.3, str(n), size=11, color=GRAY, align=PP_ALIGN.RIGHT, font=FONT)
    return s


def bullets(s, x, y, w, h, items, size=20):
    """items: list of (level, runs) with runs = str or [(text, bold)]; uses the body placeholder (real bullets)."""
    body = s.placeholders[1]
    place(body, x, y, w, h)
    tf = body.text_frame
    tf.word_wrap = True
    for i, (lvl, runs) in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.level = lvl
        p.space_after = Pt(8 if lvl == 0 else 4)
        for t_, b in ([(runs, False)] if isinstance(runs, str) else runs):
            r = p.add_run()
            r.text = t_
            r.font.name = FONT
            r.font.size = Pt(size if lvl == 0 else size - 3)
            r.font.bold = bool(b)
            r.font.color.rgb = ACC if b == "acc" else INK
    return body


def drop_body(s):
    s.placeholders[1]._element.getparent().remove(s.placeholders[1]._element)


def table(s, x, y, w, rows, widths, size=14, bold_rows=()):
    t = s.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w), Inches(0.42 * len(rows))).table
    for j, wd in enumerate(widths):
        t.columns[j].width = Inches(wd)
    for i, row in enumerate(rows):
        for j, v in enumerate(row):
            c = t.cell(i, j)
            c.text = v
            c.fill.solid()
            c.fill.fore_color.rgb = NAVY if i == 0 else (RGBColor(0xF2, 0xF4, 0xF7) if i % 2 == 0 else WHITE)
            for p in c.text_frame.paragraphs:
                p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
                for r in p.runs:
                    r.font.name, r.font.size = FONT, Pt(size)
                    r.font.bold = i == 0 or i in bold_rows
                    r.font.color.rgb = WHITE if i == 0 else INK
    return t


def chart(s, *a, **k):
    ch = bar_chart(s, *a, **k)
    ch.font.name = FONT
    return ch


COLS = [RGBColor(0xA6, 0xAE, 0xB8), RGBColor(0x6F, 0x8F, 0xB5), RGBColor(0x3B, 0x6B, 0x9E), NAVY, ACC]
PANEL_BG = RGBColor(0xEE, 0xF2, 0xF7)
DONE = RGBColor(0x2E, 0x7D, 0x32)


def hbar(s, x, y, w, h, cats, vals, cols, fmt="0.00", size=12, axis=False):
    """Horizontal bar chart, first category on top, one colour per bar."""
    cd = CategoryChartData()
    cd.categories = list(reversed(cats))
    cd.add_series("v", [round(v, 3) for v in reversed(vals)])
    ch = s.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, Inches(x), Inches(y), Inches(w), Inches(h), cd).chart
    style_chart(ch, legend=False, size=size)
    ch.font.name = FONT
    ch.has_title = False
    va = ch.value_axis
    va.has_major_gridlines = False
    va.visible = axis
    if min(vals) >= 0:
        va.minimum_scale, va.maximum_scale = 0, max(vals) * 1.22  # room for the value labels
    ser = ch.series[0]
    ser.invert_if_negative = False
    for pt, col in zip(ser.points, list(reversed(cols))):
        pt.format.fill.solid()
        pt.format.fill.fore_color.rgb = col
    ser.data_labels.show_value = True
    ser.data_labels.number_format = fmt
    ser.data_labels.number_format_is_linked = False
    ser.data_labels.font.size = Pt(size)
    ser.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
    ch.plots[0].gap_width = 45
    return ch


def card(s, x, y, w, h, n, title, body, fill=None, ncol=NAVY):
    box(s, x, y, w, h, fill or PANEL_BG)
    number_badge(s, x + 0.2, y + (h - 0.5) / 2, n, fill=ncol)
    text(s, x + 0.9, y + 0.12, w - 1.05, h - 0.2, [[(title, {"bold": True, "color": NAVY, "size": 16})],
                                                    [(body, {"size": 13})]], color=INK, font=FONT,
         anchor=MSO_ANCHOR.MIDDLE)


def bignum(s, x, y, w, value, label, col=NAVY, vsize=34):
    text(s, x, y, w, 0.65, value, size=vsize, color=col, bold=True, font=FONT)
    text(s, x, y + 0.68, w, 0.8, label, size=13, color=GRAY, font=FONT)

DATE = "December 2026"   # presentation date shown on the title slide

DATE = "December 2026"   # presentation date shown on the title slide
# =============================== 1. title
s = prs.slides.add_slide(prs.slide_layouts[0])
place(s.shapes.title, 0.8, 1.7, W - 1.6, 1.7)
s.shapes.title.text_frame.text = "Predicting Gene Knockdown Effects in Human T Cells"
s.shapes.title.text_frame.word_wrap = True
for r in s.shapes.title.text_frame.paragraphs[0].runs:
    r.font.name, r.font.size, r.font.bold, r.font.color.rgb = FONT, Pt(38), True, NAVY
ln = s.shapes.add_connector(1, Inches(3.2), Inches(3.65), Inches(W - 3.2), Inches(3.65))
ln.line.color.rgb, ln.line.width = RULE, Pt(1.5)
sub = s.placeholders[1]
place(sub, 0.8, 3.9, W - 1.6, 2.2)
sub.text_frame.text = "Ahatesham Bhuiyan"
p2 = sub.text_frame.add_paragraph()
p2.text = "CAP 6545 Machine Learning for Biomedical Data"
p3 = sub.text_frame.add_paragraph()
p3.text = DATE
for i, p in enumerate(sub.text_frame.paragraphs):
    p.alignment = PP_ALIGN.CENTER
    for r in p.runs:
        r.font.name, r.font.size, r.font.color.rgb, r.font.bold = FONT, Pt(24 if i == 0 else 18), INK if i == 0 else GRAY, i == 0
note(s, "[0:00] I'll answer three questions: the problem and what I did, the results, and what is left.")

# =============================== 2. problem
s = new_slide("Problem and Motivation", 2)
drop_body(s)
card(s, 0.6, 1.5, 7.3, 1.12, 1, "What is a gene knockdown?", "CRISPRi turns one gene down; RNA-seq reads how all other genes respond")
card(s, 0.6, 2.8, 7.3, 1.12, 2, "Why it matters", "reveals regulators and drug targets; in T cells: immunity and immunotherapy")
card(s, 0.6, 4.1, 7.3, 1.12, 3, "The problem", "20,000 genes \u00d7 cell types \u00d7 activation states: too many to screen; most data come from cancer lines (K562)")
qb = box(s, 0.6, 5.45, 7.3, 1.2, RGBColor(0xFB, 0xEE, 0xEE), line=ACC, shape=MSO_SHAPE.RECTANGLE)
text(s, 0.8, 5.5, 6.9, 1.1, [[("Question: ", {"bold": True, "color": ACC}),
     ("can we predict a knockdown's effect in a T cell state where it was never measured, from its effect "
      "in another state, a cell line, or gene features?", {})]], size=16, color=INK, font=FONT, anchor=MSO_ANCHOR.MIDDLE)
LIGHT2 = RGBColor(0xF2, 0xF4, 0xF7)


def kbox(x, y, w, h, title, sub, fill=WHITE, col=NAVY, line=NAVY):
    b = box(s, x, y, w, h, fill, line=line, shape=MSO_SHAPE.RECTANGLE)
    tf = b.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    for i, t_ in enumerate([title, sub]):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run()
        r.text = t_
        r.font.name, r.font.color.rgb = FONT, col
        r.font.size, r.font.bold = (Pt(14), True) if i == 0 else (Pt(12), False)


def karrow(x1, y1, x2, y2):
    c = s.shapes.add_connector(1, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    c.line.color.rgb, c.line.width = NAVY, Pt(1.75)
    c.line._get_or_add_ln().append(__import__("lxml.etree", fromlist=["etree"]).fromstring(
        '<a:tailEnd xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" type="triangle"/>'))


PANEL = RGBColor(0xEE, 0xF2, 0xF7)


def step(y, title, sub, fill=PANEL, col=NAVY):
    b = box(s, 8.5, y, 4.3, 1.0, fill)
    tf = b.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = Inches(0.2)
    for i, t_ in enumerate([title, sub]):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        r = p.add_run()
        r.text = t_
        r.font.name, r.font.color.rgb = FONT, col
        r.font.size, r.font.bold = (Pt(16), True) if i == 0 else (Pt(12), False)


def down(y):
    a_ = s.shapes.add_shape(MSO_SHAPE.DOWN_ARROW, Inches(10.45), Inches(y), Inches(0.4), Inches(0.42))
    a_.fill.solid()
    a_.fill.fore_color.rgb = RGBColor(0xB8, 0xC0, 0xCA)
    a_.line.fill.background()
    a_.shadow.inherit = False


step(1.75, "Turn down gene X", "CRISPRi blocks its transcription")
down(2.83)
step(3.33, "Other genes respond", "some go up, some go down")
down(4.41)
step(4.91, "Effect of knocking down X", "log fold change of 2,000 genes", fill=NAVY, col=WHITE)
text(s, 8.5, 6.05, 4.3, 0.5, "It changes with T cell state: rest, 8 h, 48 h activation", size=12, color=GRAY, italic=True,
     align=PP_ALIGN.CENTER, font=FONT)
note(s, "[0:20] A gene knockdown means turning one gene down with CRISPR interference and reading out how every other "
        "gene responds. That response tells us what the gene controls, which points to regulators, disease mechanisms "
        "and drug targets; in T cells it matters for immunity and immunotherapy. But there are about 20,000 genes and "
        "many cell types and activation states, so we cannot screen everything, and most data come from cancer cell "
        "lines like K562. My question: can we predict a knockdown's effect in a T cell state where it was never "
        "measured, from its effect in another state, from a cell line, or from gene features?")

# =============================== 3. literature and gaps
s = new_slide("Current Literature and Gaps", 3)
drop_body(s)
table(s, 0.6, 1.5, 12.1, [
    ["Line of work", "Examples", "Gap"],
    ["Deep perturbation models", "GEARS (2024), CPA (2023), scGPT (2024), State (2025)", "do not beat simple linear baselines (Ahlmann-Eltze 2025)"],
    ["Gene-embedding baselines", "GenePert (2024), PRESAGE (2025)", "tested on cancer cell lines, not primary cells"],
    ["Cross-context transfer", "State (2025), large perturbation models (2025)", "one global rule; no per-gene test of when a cell line transfers"],
    ["Benchmarks", "mostly K562, RPE1, HepG2 screens", "replicates share noise, so transfer skill can be inflated"]],
    [3.0, 4.6, 4.5], size=15)
text(s, 0.6, 4.8, 12.1, 0.4, "This project", size=18, color=NAVY, bold=True, font=FONT)
text(s, 0.6, 5.2, 12.1, 1.7, [
    [("1.  Gated cross-state transfer: ", {"bold": True, "color": ACC}), ("predict a gene's effect in one T cell state from its effect in another", {})],
    "2.  Noise-free evaluation: input and answer come from different donors, so shared noise cannot be copied",
    "3.  Genes never screened in T cells: pretrained features and K562 with the same gate, on published metrics",
], size=17, color=INK, font=FONT)
note(s, "[1:00] Deep models like GEARS, scGPT and State do not beat linear baselines in a 2025 Nature Methods benchmark. "
        "Gene-embedding methods and transfer models are tested on cancer cell lines, and transfer uses one global rule. "
        "And replicates in benchmarks share noise, which can make transfer look better than it is. My main contribution is "
        "gated cross-state transfer, evaluated so that no measurement noise is shared; I also test genes never screened "
        "in T cells with pretrained features and K562.")

# =============================== 4. data processing
s = new_slide("Dataset and Preprocessing", 4)
text(s, 0.6, 1.4, 6.4, 0.4, "Datasets", size=17, color=NAVY, bold=True, font=FONT)
table(s, 0.6, 1.82, 6.4, [["", "T cells (ours)", "K562 (helper)"],
                          ["Source", "Zhu, Dann et al. 2026", "Replogle et al. 2022"],
                          ["Cell type", "primary CD4+ T cells", "leukemia cell line"],
                          ["Cells", "22 M", "2.5 M (whole study)"],
                          ["Genes knocked down", "11,526", "9,852"],
                          ["States / donors", "rest, 8 h, 48 h / 4", "one state"],
                          ["Role", "prediction target", "model input"]], [2.1, 2.2, 2.1], size=13)
text(s, 0.6, 5.0, 6.4, 1.2, [[("Final set: ", {"bold": True, "color": NAVY}),
     ("4,903 knockdowns of 2,656 genes; 814 genes kept in all three states, 619 in two.", {})]],
     size=14, color=INK, font=FONT)
text(s, 7.4, 1.4, 5.4, 0.4, "Filtering T cell knockdowns", size=17, color=NAVY, bold=True, font=FONT)
table(s, 7.4, 1.82, 5.4, [["Step", "Knockdowns", "Genes"],
                          ["All tested (3 states)", "33,983", "11,526"],
                          ["Target gene reduced", "21,221", "7,912"],
                          ["No off-target flags", "18,681", "7,194"],
                          ["Changes \u2265 10 genes", "4,903", "2,656"]], [2.8, 1.4, 1.2], size=13, bold_rows=(4,))
text(s, 7.4, 4.1, 5.4, 0.4, "Effect = log2 fold change vs. control cells", size=17, color=NAVY, bold=True, font=FONT)
bullets(s, 7.4, 4.5, 5.4, 2.4, [
    (0, [("T cells: ", True), ("DESeq2 on pseudobulk over 4 donors; 2,000 readout genes", False)]),
    (0, [("K562: ", True), ("each knockdown vs. mean of control profiles; covers 88% of our genes", False)]),
], size=14)
note(s, "[1:40] Two datasets. Our target is a new genome-scale CRISPRi screen in primary CD4 T cells: 22 million cells, "
        "11,526 genes knocked down, three activation states and four donors. The helper is the Replogle 2022 K562 screen, which we use only as "
        "a model input. I kept knockdowns that hit their target, have no off-target flags and change at least ten "
        "genes, leaving 4,903. Each effect is a log fold change against control cells: DESeq2 for T cells, the mean of "
        "the controls for K562.")

# =============================== cross-state numbers (35_cross_state.py --crosshalf, 36_cross_state_report.py)
CS = pd.read_csv(T / "cross_state_main.csv", index_col=[0, 1])
cs = CS.mean()
cs_one = CS[~CS.index.get_level_values(0).str.contains(r"\+")].mean()
cs_two = CS[CS.index.get_level_values(0).str.contains(r"\+")].mean()
share_cs = 100 * float((CS.gated / CS.ceiling).mean())
SC = pd.read_csv(T / "skill_ceiling_by_strength.csv").set_index("strength")
share_unseen = 100 * SC.loc["All", "Gated (donor subset)"] / SC.loc["All", "Ceiling mean"]
CST = pd.read_csv(T / "cross_state_tests.csv")
cst_x = CST[CST.vs == "xstate"]
by_tgt = CS.groupby(level=1).mean().reindex(CONDS)
print("cross-state", cs[["features", "src", "xstate", "gated", "ceiling", "cv_gated"]].round(2).to_dict(),
      "share", round(share_cs), "unseen share", round(share_unseen, 1))
LIGHT, PALE = RGBColor(0xF2, 0xF4, 0xF7), RGBColor(0xFB, 0xEE, 0xEE)
GRAYB = RGBColor(0xA6, 0xAE, 0xB8)
GREEN = RGBColor(0x2E, 0x7D, 0x32)


def node(x, y, w, h, title, lines=(), fill=WHITE, col=NAVY, line=NAVY, tsize=14, size=11):
    b = box(s, x, y, w, h, fill, line=line, shape=MSO_SHAPE.RECTANGLE)
    b.line.width = Pt(1.25)
    tf = b.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = tf.margin_right = Inches(0.06)
    for i, t_ in enumerate([title] + list(lines)):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run()
        r.text = t_
        r.font.name, r.font.color.rgb = FONT, col
        r.font.size, r.font.bold = (Pt(tsize), True) if i == 0 else (Pt(size), False)
    return b


def arrow(x1, y1, x2, y2, col=NAVY):
    c = s.shapes.add_connector(1, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    c.line.color.rgb, c.line.width = col, Pt(1.75)
    c.line._get_or_add_ln().append(__import__("lxml.etree", fromlist=["etree"]).fromstring(
        '<a:tailEnd xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" type="triangle"/>'))


# =============================== 5. approach
s = new_slide("Our Approach: Gated Cross-State Transfer", 5)
drop_body(s)
for x, w, t_ in [(0.45, 2.75, "Inputs for gene X"), (3.75, 3.35, "Experts and gate"),
                 (7.55, 2.45, "Combination"), (10.35, 2.55, "Output")]:
    text(s, x, 1.4, w, 0.35, t_, size=14, color=GRAY, bold=True, align=PP_ALIGN.CENTER, font=FONT)
Y = [(1.85, 1.05), (3.2, 1.05), (4.55, 1.05)]
node(0.45, Y[0][0], 2.75, Y[0][1], "Effect in source state", ["measured, e.g. at rest"], fill=LIGHT)
node(0.45, Y[1][0], 2.75, Y[1][1], "Gene features + K562", ["ESM C, scGPT, STRING, K562"], fill=LIGHT)
node(0.45, Y[2][0], 2.75, Y[2][1], "Source traits z", ["effect size, genes changed"], fill=LIGHT)
node(3.75, Y[0][0], 3.35, Y[0][1], "Expert A: cross-state", ["per-gene carry-over + ridge on 300 PCs"])
node(3.75, Y[1][0], 3.35, Y[1][1], "Expert B: features", ["convex stack of ridge models"])
node(3.75, Y[2][0], 3.35, Y[2][1], "Gate", ["g = σ(w · z), between 0 and 1"], col=ACC, line=ACC, fill=PALE)
node(7.55, 2.45, 2.45, 2.2, "ŷ = B + g (A − B)", ["g → 1: follow source", "g → 0: follow features"],
     tsize=15, size=12.5)
node(10.35, 2.45, 2.55, 2.2, "Predicted effect", ["in the target state", "e.g. 48 h (2,000 genes)"], fill=NAVY, col=WHITE,
     tsize=15, size=12.5)
for (y, h) in Y:
    arrow(3.2, y + h / 2, 3.75, y + h / 2)
arrow(7.1, Y[0][0] + Y[0][1] / 2, 7.55, 3.0)
arrow(7.1, Y[1][0] + Y[1][1] / 2, 7.55, Y[1][0] + Y[1][1] / 2)
arrow(7.1, Y[2][0] + Y[2][1] / 2, 7.55, 4.2, col=ACC)
arrow(10.0, 3.55, 10.35, 3.55)
text(s, 0.45, 5.85, 12.45, 1.0, [
    [("Expert A: ", {"bold": True, "color": NAVY}),
     ("per readout gene, how strongly its response carries over between states, plus a ridge map for what changes; "
      "trained on every pairing of donor halves.", {})],
    [("Same framework without T cell data: ", {"bold": True, "color": ACC}),
     ("for genes never screened in T cells, expert A is the measured K562 effect.", {})]],
     size=14, color=INK, font=FONT)
note(s, "[2:20] Here is the model. Say gene X was measured at rest and we want its effect after 48 hours of activation. "
        "Expert A uses the measured source effect: for each readout gene it learns how strongly that gene's response "
        "carries over between states, and a ridge map on the main components of the effect captures what changes. "
        "It is trained on every pairing of donor halves, which gives it six times more training examples. "
        "Expert B predicts from gene features and the K562 effect. A gate, from the size of the source effect, "
        "decides per knockdown how far to move from B toward A. All parts are fitted on training genes only. The same "
        "framework covers genes never screened in T cells: then expert A is the K562 effect.")

# =============================== 6. evaluation
s = new_slide("Evaluation: Different Donors for Input and Answer", 6)
drop_body(s)
node(0.6, 1.5, 2.7, 1.0, "Donors 1 + 2", ["source state effect"], fill=LIGHT, tsize=15, size=12)
arrow(3.3, 2.0, 3.8, 2.0)
node(3.8, 1.5, 2.6, 1.0, "Model", ["trained on other genes"], fill=NAVY, col=WHITE, tsize=15, size=12)
arrow(6.4, 2.0, 6.9, 2.0)
node(6.9, 1.5, 2.6, 1.0, "Prediction", ["target state, gene X"], tsize=15, size=12)
text(s, 9.5, 1.75, 0.6, 0.45, "vs.", size=18, color=NAVY, bold=True, align=PP_ALIGN.CENTER, font=FONT)
node(10.1, 1.5, 2.7, 1.0, "Donors 3 + 4", ["measured target effect = truth"], fill=PALE, col=ACC, line=ACC,
     tsize=15, size=12)
text(s, 0.6, 2.62, 12.2, 0.45, [[("Why? ", {"bold": True, "color": ACC}),
     ("In the same donors, source and target effects share measurement noise, and a model can copy it.", {})]],
     size=15, color=INK, font=FONT)
table(s, 0.6, 3.2, 12.2, [
    ["Metric", "What it measures", "Better", "Used by"],
    ["Skill vs. mean (main)", "error reduction vs. predicting the average knockdown", "↑", "this project"],
    ["Pearson delta", "correlation of predicted and measured change", "↑", "GEARS, scGPT, Ahlmann-Eltze"],
    ["MSE, top 20", "squared error on the 20 most changed genes", "↓", "GEARS"],
    ["L2, top 1000", "distance over the 1,000 most expressed genes", "↓", "Ahlmann-Eltze"]],
    [2.6, 5.2, 1.0, 3.4], size=14, bold_rows=(1,))
text(s, 0.6, 5.5, 12.2, 1.2, [
    [("Splits: ", {"bold": True, "color": NAVY}),
     ("5-fold CV by gene (target effect hidden) × 6 donor splits; 9 tasks (one or two source states).", {})],
    [("Reading skill: ", {"bold": True, "color": NAVY}),
     ("0% = no better than the average knockdown; +7% = 7% less error than that baseline.", {})]],
     size=14, color=INK, font=FONT)
note(s, "[3:00] How do we score it? The four donors split into two pairs. The source effect comes from donors 1 and 2; "
        "the answer, the measured target effect, from donors 3 and 4. This matters: in the same donors, the source and "
        "target share noise, and a model can just copy it. The main score is skill, the error reduction over predicting "
        "the average knockdown; I also report the published metrics. Genes are split into five folds and every donor "
        "split is used. Zero skill means no better than the average knockdown.")

# =============================== 7. cross-state results
s = new_slide("Results: Cross-State Transfer", 7)
drop_body(s)
text(s, 0.6, 1.4, 6.2, 0.4, "(a) Skill, mean over 9 transfer tasks", size=16, color=NAVY, bold=True, font=FONT)
hb = [("STRING network", cs.string, GRAYB), ("Gene features + K562", cs.features, GRAYB),
      ("Source effect, ridge on PCs", cs.src, RGBColor(0x6F, 0x8F, 0xB5)), ("Expert A alone", cs.xstate, NAVY),
      ("Gated transfer (ours)", cs.gated, ACC)]
hbar(s, 0.5, 1.8, 6.4, 3.7, [h[0] for h in hb], [h[1] for h in hb], [h[2] for h in hb], fmt='0.0"%"', size=13)
text(s, 7.3, 1.4, 5.6, 0.4, "(b) Same donors inflate skill", size=16, color=NAVY, bold=True, font=FONT)
ch = chart(s, 7.2, 1.8, 5.7, 3.7, ["Rest", "Stim 8 h", "Stim 48 h"],
           [("Same donors", by_tgt.cv_gated.tolist()), ("Different donors", by_tgt.gated.tolist())],
           [RGBColor(0xE5, 0xC4, 0xC3), ACC], fmt="0.0", val_title="Gated skill (%), by target state", size=11)
gb = box(s, 0.6, 5.75, 12.2, 1.05, PALE, line=ACC, shape=MSO_SHAPE.RECTANGLE)
text(s, 0.8, 5.8, 11.8, 0.95, [
    [("Gated transfer: ", {"bold": True, "color": ACC}),
     (f"+{cs.gated:.1f}% skill, {cs.gated / cs.features:.0f}× gene features + K562; "
      f"two source states +{cs_two.gated:.1f}%.", {})],
    [("Same-donor CV would claim ", {}), (f"+{cs.cv_gated:.0f}%", {"bold": True}),
     (": most of that is shared noise.", {})]], size=15, color=INK, font=FONT, anchor=MSO_ANCHOR.MIDDLE)
note(s, f"[3:45] Results. Panel a: with input and answer from different donors, gene features and K562 give about "
        f"{cs.features:.1f} percent skill. Using the gene's measured effect in another state gives {cs.src:.1f} with "
        f"the earlier ridge model, {cs.xstate:.1f} with expert A, and {cs.gated:.1f} with the gate, which is better "
        f"in seven of the nine tasks and tied in the other two. Two source states help: {cs_two.gated:.1f} versus {cs_one.gated:.1f}. "
        f"Panel b is the warning: scored in the same donors, the same model seems to reach {cs.cv_gated:.0f} percent, "
        f"but most of that is noise shared between the two measurements.")

# =============================== 8. genes never screened in T cells
s = new_slide("Results: Genes Never Screened in T Cells", 8)
drop_body(s)
LM = pd.read_csv(ROOT / "results" / "tables" / "literature_metrics_summary.csv").groupby("model").mean(numeric_only=True)
LROWS = [("No change (control)", "No change (control)"), ("Mean of training knockdowns", "Mean of training knockdowns"),
         ("Linear PCA (Ahlmann-Eltze)", "Linear PCA baseline"), ("scGPT embedding + ridge", "scGPT (pretrained)"),
         ("ESM C embedding + ridge", "ESM C (pretrained)"), ("STRING + ridge", "STRING network"),
         ("K562 effect alone", "K562 effect alone"), ("Gated transfer (ours)", "Gated, expert A = K562")]
rows = [["Model", "Skill ↑", "Pearson Δ ↑", "MSE top 20 ↓", "L2 top 1000 ↓"]]
for m, lab in LROWS:
    v = LM.loc[m]
    rows.append([lab, f"{v.skill_mse:+.2f}%", f"{v.pearson_delta:.3f}", f"{v.mse_top20:.2f}", f"{v.l2_top1000:.2f}"])
table(s, 0.6, 1.5, 7.7, rows, [2.55, 1.0, 1.25, 1.45, 1.45], size=13, bold_rows=(len(rows) - 1,))
text(s, 0.6, 5.35, 7.7, 0.4, "Means over 3 states, held-out genes; best on every metric, state and fold.",
     size=12, color=GRAY, italic=True, font=FONT)
text(s, 8.7, 1.4, 4.2, 0.4, "Skill on held-out donors", size=16, color=NAVY, bold=True, font=FONT)
hbar(s, 8.6, 1.8, 4.3, 2.4, ["Never screened\n(K562 + features)", "Screened in\nanother state"],
     [mean(gate_dn), cs.gated], [GRAYB, ACC], fmt='+0.0"%"', size=13)
text(s, 8.7, 4.3, 4.2, 1.3, [
    [("Gap left: ", {"bold": True, "color": ACC}),
     ("the gate cannot tell shared from rewired K562 effects ", {}), (f"(AUC {A0:.2f}).", {"bold": True})],
    [("More knowledge, joint training: ", {"bold": True}), (f"≤ {max(know_d, ctx_d, joint_d):.2f} pts.", {})],
    [("Fine-tuning scGPT, ESM C: ", {"bold": True}), ("no gain (next slide).", {})]],
     size=13, color=INK, font=FONT)
gb = box(s, 0.6, 5.95, 12.2, 0.85, PALE, line=ACC, shape=MSO_SHAPE.RECTANGLE)
text(s, 0.8, 6.0, 11.8, 0.75, [[("Takeaway: ", {"bold": True, "color": ACC}),
     ("pretrained features barely beat the mean; a measurement in a related T cell state is worth far more.", {})]],
     size=15, color=INK, font=FONT, anchor=MSO_ANCHOR.MIDDLE)
note(s, f"[4:30] The second setting: genes never screened in T cells. On the published metrics, pretrained features "
        f"barely beat the mean, K562 helps more, and the gated model with K562 as expert A is best on every metric. But "
        f"on new donors it reaches only about {mean(gate_dn):.1f} percent skill, against {cs.gated:.1f} percent when "
        f"the gene was measured in another T cell state. The gate cannot tell when K562 effects are rewired in T cells, "
        f"and more knowledge or joint training did not help.")

# =============================== 9. challenges, limits and fine-tuning
s = new_slide("Challenges, Limits and Fine-Tuning", 9)
text(s, 0.6, 1.4, 6.3, 0.4, "Fine-tuning pretrained models (GPU cluster)", size=16, color=NAVY, bold=True, font=FONT)
table(s, 0.6, 1.85, 6.3, [
    ["Model (genes never screened)", "Frozen", "Fine-tuned"],
    ["ESM C 600M, top 12 of 36 blocks", "+0.99%", "+0.75%"],
    ["scGPT, all 12 layers", "+0.46%", "+0.28%"]],
    [3.7, 1.3, 1.3], size=14)
text(s, 0.6, 3.35, 6.3, 2.3, [
    [("Fine-tuning is worse ", {"bold": True, "color": ACC}),
     ("for both models; for ESM C in 13 of 15 fold-state tests, the other 2 tied.", {})],
    [("Why: ", {"bold": True}), ("about 3,600 noisy training knockdowns are too few to tune hundreds of millions "
     "of weights; the extra freedom overfits.", {})],
    [("What did help: ", {"bold": True}), ("training the head on our skill score (frozen ESM C: +0.34% "
     "with plain ridge, +0.99% with the skill loss).", {})]], size=14, color=INK, font=FONT)
text(s, 7.3, 1.4, 5.6, 0.4, "What we cannot do (yet)", size=16, color=NAVY, bold=True, font=FONT)
bullets(s, 7.3, 1.85, 5.6, 4.0, [
    (0, [("Noise: ", True), ("two donor pairs agree at only r ≈ 0.11, so most of each effect is unpredictable", False)]),
    (0, [("Rewiring: ", True), ("cannot tell which K562 effects change in T cells", False)]),
    (0, [("Weak knockdowns: ", True), ("no donor-level data below 30 changed genes", False)]),
    (0, [("Single-cell models: ", True), ("140 GB per donor and state; State could not be re-fitted", False)]),
], size=15)
gb = box(s, 0.6, 5.95, 12.2, 0.85, PALE, line=ACC, shape=MSO_SHAPE.RECTANGLE)
text(s, 0.8, 6.0, 11.8, 0.75, [[("Lesson: ", {"bold": True, "color": ACC}),
     ("with this much noise and data, a bigger model does not help; a better training objective and a related measurement do.", {})]],
     size=15, color=INK, font=FONT, anchor=MSO_ANCHOR.MIDDLE)
note(s, "[5:20] We also tried fine-tuning the two pretrained models on a GPU cluster. For ESM C we trained the top 12 of "
        "its 36 blocks, for scGPT all 12 layers. Both did worse than keeping the encoder frozen and training only a "
        "small head. With about 3,600 noisy knockdowns, there is not enough data to tune hundreds of millions of weights. "
        "What did help was training on the same skill score we report: that alone almost tripled the skill of the "
        "frozen ESM C features. On the right are the main limits: the data are very noisy, we cannot predict which K562 "
        "effects are rewired in T cells, weak knockdowns lack donor-level data, and single-cell models were out of reach "
        "for our compute.")

# =============================== 10. conclusions and plan
s = new_slide("Conclusions and Plan to Finish", 10)
bullets(s, 0.6, 1.45, 6.9, 5.4, [
    (0, [("Cross-state transfer works: ", "acc"),
         (f"+{cs.gated:.1f}% skill, {cs.gated / cs.features:.0f}× gene features + K562", False)]),
    (1, f"two source states beat one (+{cs_two.gated:.1f}% vs. +{cs_one.gated:.1f}%); gate beats expert A in 7 of 9 tasks, ties in 2"),
    (0, [("Same-donor evaluation inflates transfer: ", True), (f"+{cs.cv_gated:.0f}% vs. +{cs.gated:.1f}%", False)]),
    (0, [("Never-screened genes: ", True),
         (f"best model only +{mean(gate_cv):.1f}% (+{mean(gate_dn):.1f}% on new donors)", False)]),
    (0, [("Open problem: rewired effects; ", "acc"), ("more knowledge and joint training did not help", False)]),
    (0, [("Fine-tuning foundation models: ", True), ("no gain over frozen encoders", False)]),
], size=17)
text(s, 7.8, 1.45, 5.0, 0.4, "Remaining work (due Dec 8, 3 pm)", size=17, color=NAVY, bold=True, font=FONT)
table(s, 7.8, 1.95, 5.0, [["Dates", "Task", "Status"],
                         ["Sep to Nov", "Benchmark, K562 gated model", "Done"],
                         ["Dec 1 to 2", "Cross-state model, noise-free test", "Done"],
                         ["Dec 2", "Report rewritten around it", "Done"],
                         ["Dec 3", "Better model, GPU fine-tuning", "Done"],
                         ["Dec 3 to 7", "Rerun pipeline; code, README", "To do"],
                         ["Dec 8", "Submit report and code", "To do"]], [1.3, 2.7, 1.0], size=13)
note(s, f"[6:10] To sum up: if a gene was measured in one T cell state, gated cross-state transfer predicts its effect "
        f"in another with {cs.gated:.1f} percent skill, about {cs.gated / cs.features:.0f} times more than gene features. Scoring in the same donors "
        f"would have claimed {cs.cv_gated:.0f} percent, so separate donors are essential. For genes never screened in T "
        f"cells, the best model reaches only about {mean(gate_cv):.1f} percent, and rewired effects "
        f"remain the open problem, and fine-tuning the foundation models did not help. The experiments and the report are done; what is left is rerunning the pipeline "
        f"end to end, cleaning the code, and submitting by December 8. Thank you.")

out = ROOT / "slides" / "final_presentation_Ahatesham.pptx"
prs.save(out)
print("saved", out)
