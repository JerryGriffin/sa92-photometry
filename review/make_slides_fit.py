#!/usr/bin/env python3
"""把 RESULTS_fit 报告（docx/pdf）原样铺成 PPT：同一套内容块、同一批图表、同样的编号。

内容直接复用 review/make_report_fit.py 里的块列表 B（h1/h2/p/bullets/quote/code/image/table），
因此文字、表格、图号、数值与 docx/pdf 完全一致，不做任何额外的版式装饰。

  <bundled python> review/make_slides_fit.py
输出：dsh_fit/RESULTS_fit.pptx
"""

from __future__ import annotations

import math
import re
from datetime import datetime
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

import make_report_fit as REP  # 同目录，已在 sys.path（脚本从 review/ 运行）

OUT = Path(REP.OUT)
FONT = "Microsoft YaHei"
INK = RGBColor(0x1A, 0x1A, 0x1A)
GRAY = RGBColor(0x55, 0x55, 0x55)
LIGHT = RGBColor(0xF2, 0xF2, 0xF2)
HEAD = RGBColor(0xE8, 0xE8, 0xE8)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)

SW, SH = 13.333, 7.5
MX = 0.6                     # 左右边距
CW = SW - 2 * MX             # 内容宽度
TOP = 1.18                   # 正文起始 y
BOT = 7.18                   # 正文下限

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(SW), Inches(SH)
BLANK = prs.slide_layouts[6]


# --------------------------------------------------------------------------- #
def em_width(text: str) -> float:
    return sum(1.0 if ord(c) > 0x2E80 else 0.55 for c in text)


def text_h(text: str, size: float, width: float, spacing: float = 1.35) -> float:
    per_line = max(width * 72.0 / size, 8.0)
    lines = max(1, math.ceil(em_width(text) / per_line))
    return (lines * size * spacing + 4) / 72.0


def style(run, size, bold=False, color=INK, italic=False, mono=False):
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = color
    name = "Consolas" if mono else FONT
    run.font.name = name
    rPr = run._r.get_or_add_rPr()
    ea = rPr.find(qn("a:ea"))
    if ea is None:
        ea = rPr.makeelement(qn("a:ea"), {})
        rPr.append(ea)
    ea.set("typeface", FONT)


def add_runs(p, text, size, color=INK, bold=False):
    for part in re.split(r"(\*\*.+?\*\*)", text):
        if not part:
            continue
        r = p.add_run()
        if part.startswith("**") and part.endswith("**"):
            r.text = part[2:-2]
            style(r, size, True, color)
        else:
            r.text = part.replace("`", "")
            style(r, size, bold, color)


# --------------------------------------------------------------------------- #
class Deck:
    def __init__(self):
        self.slide = None
        self.y = TOP
        self.title = ""
        self.page = 0

    # -- 新建一页 -------------------------------------------------------------
    def new_slide(self, title: str, big: bool = False):
        self.slide = prs.slides.add_slide(BLANK)
        self.page += 1
        self.title = title
        self.y = TOP
        tb = self.slide.shapes.add_textbox(Inches(MX), Inches(0.34), Inches(CW),
                                          Inches(0.78))
        tf = tb.text_frame
        tf.word_wrap = True
        tf.margin_left = tf.margin_right = 0
        tf.margin_top = tf.margin_bottom = 0
        p = tf.paragraphs[0]
        p.line_spacing = 1.05
        r = p.add_run()
        r.text = title
        style(r, 21 if not big else 30, True, INK)
        # 页码
        pn = self.slide.shapes.add_textbox(Inches(SW - 1.0), Inches(7.12),
                                           Inches(0.5), Inches(0.28))
        pp = pn.text_frame.paragraphs[0]
        pp.alignment = PP_ALIGN.RIGHT
        rr = pp.add_run()
        rr.text = str(self.page)
        style(rr, 8.5, False, GRAY)
        return self.slide

    def cont(self):
        base = self.title.replace("（续）", "")
        self.new_slide(base + "（续）")

    def need(self, h: float):
        if self.y + h > BOT:
            self.cont()

    def avail(self) -> float:
        return BOT - self.y

    # -- 文本 -----------------------------------------------------------------
    def para(self, text: str, size: float = 11.0, color=INK, indent: float = 0.0,
             italic: bool = False, space: float = 0.10):
        width = CW - indent
        h = text_h(text, size, width, 1.4)
        self.need(h)
        tb = self.slide.shapes.add_textbox(Inches(MX + indent), Inches(self.y),
                                           Inches(width), Inches(h))
        tf = tb.text_frame
        tf.word_wrap = True
        tf.margin_left = tf.margin_right = 0
        tf.margin_top = tf.margin_bottom = 0
        p = tf.paragraphs[0]
        p.line_spacing = 1.4
        add_runs(p, text, size, color)
        if italic:
            for r in p.runs:
                r.font.italic = True
        self.y += h + space

    def bullet_list(self, items: list[str], size: float = 11.0):
        for item in items:
            h = text_h("▪ " + item, size, CW, 1.4)
            self.need(h)
            tb = self.slide.shapes.add_textbox(Inches(MX), Inches(self.y),
                                               Inches(CW), Inches(h))
            tf = tb.text_frame
            tf.word_wrap = True
            tf.margin_left = tf.margin_right = 0
            tf.margin_top = tf.margin_bottom = 0
            p = tf.paragraphs[0]
            p.line_spacing = 1.4
            r = p.add_run()
            r.text = "▪ "
            style(r, size, True, INK)
            add_runs(p, item, size)
            self.y += h + 0.06
        self.y += 0.06

    def code_block(self, text: str):
        lines = text.split("\n")
        h = len(lines) * 0.19 + 0.16
        self.need(h)
        box = self.slide.shapes.add_shape(1, Inches(MX), Inches(self.y), Inches(CW),
                                          Inches(h))  # 1 = RECTANGLE
        box.fill.solid()
        box.fill.fore_color.rgb = LIGHT
        box.line.color.rgb = RGBColor(0xD8, 0xD8, 0xD8)
        box.line.width = Pt(0.5)
        box.shadow.inherit = False
        tf = box.text_frame
        tf.word_wrap = False
        tf.margin_left = Inches(0.12)
        tf.margin_top = Inches(0.07)
        tf.margin_bottom = Inches(0.05)
        tf.vertical_anchor = MSO_ANCHOR.TOP
        for i, line in enumerate(lines):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.line_spacing = 1.15
            p.alignment = PP_ALIGN.LEFT
            r = p.add_run()
            r.text = line if line else " "
            style(r, 8.5, False, INK, mono=True)
        self.y += h + 0.14

    # -- 表格 -----------------------------------------------------------------
    def table(self, block: dict):
        caption, cols, rows = block["caption"], block["cols"], block["rows"]
        fs = min(float(block.get("fs") or 9.0), 10.0)
        widths = block.get("widths") or [1.0] * len(cols)
        tot = sum(widths)
        col_w = [CW * w / tot for w in widths]

        def row_h(row) -> float:
            lines = 1
            for i, val in enumerate(row):
                per = max(col_w[i] * 72 / fs - 2.0, 6.0)
                lines = max(lines, math.ceil(em_width(str(val)) / per))
            return max(0.20, lines * fs * 1.28 / 72 + 0.075)

        heights = [row_h(cols)] + [row_h(r) for r in rows]
        cap_h = text_h(caption, 10.0, CW) + 0.04
        page_cap = (BOT - TOP) - cap_h - 0.02
        total_h = heights[0] + sum(heights[1:])

        remaining = list(range(len(rows)))
        first = True
        while remaining:
            if first and total_h <= page_cap and (cap_h + total_h) > self.avail():
                self.cont()
            avail = self.avail() - cap_h
            take, used = [], heights[0]
            for k in remaining:
                h = heights[1 + k]
                if used + h > avail and take:
                    break
                used += h
                take.append(k)
            if not take:                      # 单行就超过整页，硬放一行
                take = [remaining[0]]
                used = heights[0] + heights[1 + remaining[0]]

            tb = self.slide.shapes.add_textbox(Inches(MX), Inches(self.y),
                                               Inches(CW), Inches(cap_h))
            tf = tb.text_frame
            tf.word_wrap = True
            tf.margin_left = tf.margin_right = 0
            tf.margin_top = tf.margin_bottom = 0
            p = tf.paragraphs[0]
            r = p.add_run()
            r.text = caption if first else caption + "（续）"
            style(r, 10.0, True, INK)
            self.y += cap_h

            data = [cols] + [rows[k] for k in take]
            row_hs = [heights[0]] + [heights[1 + k] for k in take]
            gf = self.slide.shapes.add_table(len(data), len(cols), Inches(MX),
                                             Inches(self.y), Inches(CW),
                                             Inches(sum(row_hs)))
            tbl = gf.table
            tbl.horz_banding = False
            for i, w in enumerate(widths):
                tbl.columns[i].width = Emu(int(Inches(CW) * w / tot))
            for j, h in enumerate(row_hs):
                tbl.rows[j].height = Inches(h)
            for j, row in enumerate(data):
                for i, val in enumerate(row):
                    cell = tbl.cell(j, i)
                    cell.text = ""
                    cell.margin_left = cell.margin_right = Inches(0.05)
                    cell.margin_top = cell.margin_bottom = Inches(0.01)
                    cell.vertical_anchor = MSO_ANCHOR.MIDDLE
                    p = cell.text_frame.paragraphs[0]
                    txt = str(val)
                    left = (len(cols) == 2) or (i == 0) or (len(txt) > 22)
                    p.alignment = PP_ALIGN.LEFT if left else PP_ALIGN.CENTER
                    p.line_spacing = 1.0
                    r = p.add_run()
                    r.text = txt
                    if j == 0:
                        style(r, fs, True, INK)
                        cell.fill.solid()
                        cell.fill.fore_color.rgb = HEAD
                    else:
                        style(r, fs, False, INK)
                        cell.fill.solid()
                        cell.fill.fore_color.rgb = WHITE
            self.y += used * 1.02 + 0.24

            remaining = remaining[len(take):]
            first = False
            if remaining:
                self.cont()

    # -- 图片 -----------------------------------------------------------------
    def image(self, path: str, caption: str, width_cm: float):
        with Image.open(path) as im:
            iw, ih = im.size
        w = CW
        h = w * ih / iw
        cap_h = text_h(caption, 9.0, CW, 1.25)
        max_h = BOT - TOP - cap_h - 0.12
        if h > max_h:
            h = max_h
            w = h * iw / ih
        room = self.avail() - cap_h - 0.12
        if room < h:
            if room >= 4.2:            # 还剩 ≥4.2 英寸才按比例缩小塞进来
                h = room
                w = h * iw / ih
            else:
                self.cont()
        x = MX + (CW - w) / 2
        self.slide.shapes.add_picture(path, Inches(x), Inches(self.y), Inches(w),
                                      Inches(h))
        self.y += h + 0.05
        tb = self.slide.shapes.add_textbox(Inches(MX), Inches(self.y), Inches(CW),
                                           Inches(cap_h))
        tf = tb.text_frame
        tf.word_wrap = True
        tf.margin_left = tf.margin_right = 0
        tf.margin_top = tf.margin_bottom = 0
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        p.line_spacing = 1.25
        r = p.add_run()
        r.text = caption
        style(r, 9.0, False, GRAY)
        self.y += cap_h + 0.16


# --------------------------------------------------------------------------- #
def build():
    deck = Deck()
    pending_title_slide = False
    for block in REP.B:
        kind = block[0]
        if kind == "h1":
            deck.new_slide(block[1], big=True)
            deck.y = 1.55
            pending_title_slide = True
            continue
        if kind == "h2":
            deck.new_slide(block[1])
            pending_title_slide = False
            continue
        if pending_title_slide:
            # 标题页后面的元信息与导语
            if kind == "p":
                deck.para(block[1], size=12.0, color=GRAY)
                deck.y += 0.05
                continue
        if kind == "h3":
            deck.para(block[1], size=12.5, color=INK)
            continue
        if kind == "p":
            deck.para(block[1], size=11.0)
        elif kind == "bullets":
            deck.bullet_list(block[1], size=11.0)
        elif kind == "quote":
            deck.para(block[1], size=10.0, color=GRAY, indent=0.25, italic=True)
        elif kind == "code":
            deck.code_block(block[1])
        elif kind == "table":
            deck.table(block[1])
        elif kind == "image":
            deck.image(block[1], block[2], block[3])
        else:
            raise SystemExit(f"未知内容块: {kind}")
    return deck


deck = build()
cp = prs.core_properties
cp.author = "SA92 pipeline"
cp.title = "SA92 视场测光结果"
cp.subject = "FITS 线性定标 + 叠加 + Landolt 零点定标"
cp.comments = ""
cp.last_modified_by = ""
cp.created = datetime.now()
cp.modified = datetime.now()

out = OUT / "RESULTS_fit.pptx"
prs.save(str(out))
print(f"written {out} ({out.stat().st_size / 1024:.0f} KB, {len(prs.slides)} slides)")
