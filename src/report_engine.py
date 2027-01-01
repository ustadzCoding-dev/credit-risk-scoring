"""Unified Structured Document AST & Dual Renderer (Markdown + Academic Word .docx).

Provides 1:1 narrative parity between Markdown (.md) and Microsoft Word (.docx)
using formal Indonesian academic thesis formatting (Times New Roman 12 pt,
1.5 line spacing, justified body text, A4 margins, styled tables, equations,
figures, page numbering, and hanging-indent APA 7th Edition references).
"""

from __future__ import annotations

import copy
import re
import shutil
import subprocess
import tempfile
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Inches, Pt, RGBColor
from lxml import etree


# ---------------------------------------------------------------------------
# Formatting helpers (Indonesian locale decimals & safe LaTeX output)
# ---------------------------------------------------------------------------


def fmt_num(val: Any, decimals: int = 4) -> str:
    """Format numeric value with Indonesian comma decimal separator."""
    if isinstance(val, (int, float)):
        return f"{val:.{decimals}f}".replace(".", ",")
    return str(val)


def fmt_int(val: Any) -> str:
    """Format integer with Indonesian thousand-dot separator."""
    if isinstance(val, (int, float)):
        return f"{int(round(val)):,}".replace(",", ".")
    return str(val)


def fmt_pct(val: float, decimals: int = 2) -> str:
    """Format proportion (0..1) as percentage string with comma decimal."""
    return f"{val * 100:.{decimals}f}%".replace(".", ",")


def fmt_pct_tex(val: float, decimals: int = 2) -> str:
    """Format proportion (0..1) as escaped LaTeX percentage string."""
    return f"{val * 100:.{decimals}f}\\%".replace(".", ",")


def fmt_usd(val: float, decimals: int = 0) -> str:
    """Format USD amount safely for prose (avoiding raw unescaped $ pairs)."""
    if decimals == 0:
        return f"USD {int(round(val)):,}".replace(",", ".")
    return f"USD {val:,.{decimals}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def fmt_idr_from_usd(val_usd: float, rate: int = 16_000) -> str:
    """Convert USD value to formatted IDR string."""
    idr_val = int(round(val_usd * rate))
    return f"Rp {idr_val:,}".replace(",", ".")


def compute_cm_math(cm: Dict[str, int], c_fn: float, c_fp: float) -> Dict[str, Any]:
    """Compute exact step-by-step classification metrics from confusion matrix counts."""
    tn, fp, fn, tp = int(cm["tn"]), int(cm["fp"]), int(cm["fn"]), int(cm["tp"])
    total = tn + fp + fn + tp
    acc = (tp + tn) / total
    prec = tp / (tp + fp)
    rec = tp / (tp + fn)
    spec = tn / (tn + fp)
    fpr = fp / (tn + fp)
    fnr = fn / (tp + fn)
    f1 = (2.0 * prec * rec) / (prec + rec)
    cost = c_fn * fn + c_fp * fp
    return {
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "total": total,
        "tp_tn": tp + tn,
        "tp_fp": tp + fp,
        "tp_fn": tp + fn,
        "tn_fp": tn + fp,
        "tn_fn": tn + fn,
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "specificity": spec,
        "fpr": fpr,
        "fnr": fnr,
        "f1": f1,
        "cost": cost,
        "fn_cost_total": c_fn * fn,
        "fp_cost_total": c_fp * fp,
    }


# ---------------------------------------------------------------------------
# Unified Document AST Blocks
# ---------------------------------------------------------------------------


@dataclass
class CoverPageBlock:
    main_title: str
    project_title: str
    theme: str
    problem_type: str
    author_name: str
    author_nim: str
    course_name: str
    university_name: str
    dataset_ref: str
    notebook_ref: str
    year_label: str = "2026"
    logo_path: Optional[Path] = None
    doc_code: str = "LAPORAN MINI CAPSTONE PROJECT"


@dataclass
class HeadingBlock:
    level: int
    text: str
    page_break_before: bool = False


@dataclass
class ParagraphBlock:
    text: str
    align: str = "justify"  # "justify", "left", "center"
    italic: bool = False
    bold: bool = False
    space_after_pt: float = 6.0


@dataclass
class BulletListBlock:
    items: List[str]
    ordered: bool = False


@dataclass
class EquationBlock:
    latex_md: str
    docx_text: str
    label: str = ""


@dataclass
class TableBlock:
    caption: str
    headers: List[str]
    rows: List[List[str]]
    col_widths_in: Optional[List[float]] = None
    font_size_pt: float = 9.5


@dataclass
class FigureBlock:
    image_path: Path
    md_rel_path: str
    caption: str
    width_inches: float = 6.1


@dataclass
class ReferenceListBlock:
    references: List[str]


@dataclass
class PageBreakBlock:
    pass


DocBlock = Union[
    CoverPageBlock,
    HeadingBlock,
    ParagraphBlock,
    BulletListBlock,
    EquationBlock,
    TableBlock,
    FigureBlock,
    ReferenceListBlock,
    PageBreakBlock,
]


# ---------------------------------------------------------------------------
# Inline Markdown Parser for Word (.docx)
# ---------------------------------------------------------------------------

_INLINE_TOKEN_RE = re.compile(
    r"(\*\*\*[^*]+\*\*\*|\*\*[^*]+\*\*|\*[^*\n]+\*|`[^`]+`|\$[^$\n]+\$)"
)
_INLINE_MATH_RE = re.compile(r"\$([^$\n]+)\$")
_M_NS = "http://schemas.openxmlformats.org/officeDocument/2006/math"
_W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"


def _find_pandoc_exe() -> Optional[str]:
    """Locate pandoc executable on PATH or standard Windows install path."""
    found = shutil.which("pandoc")
    if found:
        return found
    default_win = Path(r"C:\Program Files\Pandoc\pandoc.EXE")
    if default_win.exists():
        return str(default_win)
    return None


def _compile_omml_math_bank(
    blocks: Sequence[DocBlock],
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Batch-convert all display EquationBlock LaTeX and inline $...$ formulas into
    native Microsoft Word OMML (<m:oMathPara> and <m:oMath>) via Pandoc.
    """
    pandoc_exe = _find_pandoc_exe()
    if not pandoc_exe:
        return {}, {}

    disp_tex_list: List[str] = []
    inl_tex_list: List[str] = []

    def _collect_inline(s: str) -> None:
        for m in _INLINE_MATH_RE.finditer(s):
            expr = m.group(1).strip()
            if expr and expr not in inl_tex_list:
                inl_tex_list.append(expr)

    for blk in blocks:
        if isinstance(blk, EquationBlock):
            tex = f"{blk.latex_md} \\qquad \\text{{{blk.label}}}" if blk.label else blk.latex_md
            if tex not in disp_tex_list:
                disp_tex_list.append(tex)
        elif isinstance(blk, ParagraphBlock):
            _collect_inline(blk.text)
        elif isinstance(blk, BulletListBlock):
            for it in blk.items:
                _collect_inline(it)
        elif isinstance(blk, TableBlock):
            _collect_inline(blk.caption)
            for h in blk.headers:
                _collect_inline(h)
            for r in blk.rows:
                for c in r:
                    _collect_inline(str(c))
        elif isinstance(blk, FigureBlock):
            _collect_inline(blk.caption)

    if not disp_tex_list and not inl_tex_list:
        return {}, {}

    md_lines: List[str] = []
    for i, tex in enumerate(disp_tex_list):
        md_lines.append(f"DISPKEY{i}:")
        md_lines.append(f"$$\n{tex}\n$$")
    for i, tex in enumerate(inl_tex_list):
        md_lines.append(f"INLKEY{i}: ${tex}$")

    with tempfile.TemporaryDirectory() as tmpd:
        md_f = Path(tmpd) / "math_batch.md"
        docx_f = Path(tmpd) / "math_batch.docx"
        md_f.write_text("\n\n".join(md_lines), encoding="utf-8")
        res = subprocess.run(
            [pandoc_exe, str(md_f), "-f", "markdown", "-t", "docx", "-o", str(docx_f)],
            capture_output=True,
            text=True,
        )
        if res.returncode != 0 or not docx_f.exists():
            return {}, {}
        with zipfile.ZipFile(docx_f) as zf:
            xml_bytes = zf.read("word/document.xml")

    root = etree.fromstring(xml_bytes)
    body = root.find(f"{{{_W_NS}}}body")
    if body is None:
        return {}, {}

    paras = list(body.findall(f"{{{_W_NS}}}p"))
    disp_map: Dict[str, Any] = {}
    inl_map: Dict[str, Any] = {}

    def _p_text(p_el: Any) -> str:
        return "".join(t.text or "" for t in p_el.findall(f".//{{{_W_NS}}}t")).strip()

    for idx, p_el in enumerate(paras):
        txt = _p_text(p_el)
        if txt.startswith("DISPKEY") and idx + 1 < len(paras):
            m = re.match(r"DISPKEY(\d+):", txt)
            if m:
                k_idx = int(m.group(1))
                next_p = paras[idx + 1]
                omp = next_p.find(f".//{{{_M_NS}}}oMathPara")
                if omp is not None:
                    disp_map[disp_tex_list[k_idx]] = etree.fromstring(etree.tostring(omp))
        elif txt.startswith("INLKEY"):
            m = re.match(r"INLKEY(\d+):", txt)
            if m:
                k_idx = int(m.group(1))
                om = p_el.find(f".//{{{_M_NS}}}oMath")
                if om is not None:
                    inl_map[inl_tex_list[k_idx]] = etree.fromstring(etree.tostring(om))

    return disp_map, inl_map


def _latex_inline_to_unicode(expr: str) -> str:
    """Convert inline LaTeX expression to crisp academic Unicode text for Word."""
    s = expr
    s = s.replace("{,}", ",")
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\mathbf\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\mathcal\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\mathbb\{R\}", "ℝ", s)
    s = re.sub(r"\\mathbb\{E\}", "E", s)
    s = re.sub(r"\\mathbb\{I\}", "I", s)
    s = re.sub(r"\\hat\{([a-zA-Z])\}", lambda m: m.group(1) + "\u0302", s)
    s = re.sub(r"\\sqrt\{([a-zA-Z0-9_]+)\}", r"√\1", s)
    s = re.sub(r"\\sqrt\{([^}]*)\}", r"√(\1)", s)
    replacements = [
        (r"\sqrt", "√"),
        (r"\_", "_"),
        (r"\;", " "),
        (r"\,", " "),
        (r"\tau", "τ"),
        (r"\theta", "θ"),
        (r"\Omega", "Ω"),
        (r"\ell", "l"),
        (r"\Sigma", "Σ"),
        (r"\sigma", "σ"),
        (r"\rho", "ρ"),
        (r"\lambda", "λ"),
        (r"\gamma", "γ"),
        (r"\nu", "ν"),
        (r"\phi", "φ"),
        (r"\eta", "η"),
        (r"\Delta", "Δ"),
        (r"\in", "∈"),
        (r"\le", "≤"),
        (r"\ge", "≥"),
        (r"\neq", "≠"),
        (r"\approx", "≈"),
        (r"\times", "×"),
        (r"\cdot", "·"),
        (r"\mid", "|"),
        (r"\setminus", "\\"),
        (r"\subseteq", "⊆"),
        (r"\forall", "∀"),
        (r"\partial", "∂"),
        (r"\sum", "Σ"),
        (r"\arg\min", "argmin"),
        (r"\min", "min"),
        (r"\max", "max"),
        (r"\ln", "ln"),
        (r"\frac", ""),
        (r"\big(", "("),
        (r"\big)", ")"),
        (r"\big[", "["),
        (r"\big]", "]"),
        (r"\{", "{"),
        (r"\}", "}"),
        ("^{", "^"),
        ("_{", "_"),
    ]
    for pat, rep in replacements:
        s = s.replace(pat, rep)
    s = s.replace("{", "").replace("}", "")
    return re.sub(r"\s{2,}", " ", s).strip()


def _docx_clean_math_notation(text: str) -> str:
    """Replace inline $...$ LaTeX segments with clean Unicode math for Word."""
    cleaned = _INLINE_MATH_RE.sub(lambda m: _latex_inline_to_unicode(m.group(1)), text)
    return cleaned.replace("\\_", "_").replace("\\%", "%")


def _find_closing_star_delim(text: str, start: int, delim: str) -> int:
    """Find matching closing '*', '**', or '***' while skipping `code` and $math$ spans."""
    n = len(text)
    k = start
    while k < n:
        ch = text[k]
        if ch in ("`", "$"):
            end = text.find(ch, k + 1)
            k = (end + 1) if end != -1 else (k + 1)
            continue
        if ch == "*":
            if delim == "***" and text.startswith("***", k):
                return k
            if delim == "**" and text.startswith("**", k):
                # If closing *...* meets closing ** as '***', yield inner '*' to inner span
                if text.startswith("***", k):
                    return k + 1
                return k
            if delim == "*" and not text.startswith("**", k):
                return k
            # Skip run of unmatched stars so we don't rescan inside it
            while k < n and text[k] == "*":
                k += 1
            continue
        k += 1
    return -1


def _add_formatted_runs(
    paragraph: Any,
    text: str,
    base_font: str = "Times New Roman",
    base_size_pt: float = 12.0,
    force_bold: bool = False,
    force_italic: bool = False,
    color_rgb: Optional[RGBColor] = None,
    inline_omml_map: Optional[Dict[str, Any]] = None,
) -> None:
    """Recursively parse `code`, $math$, ***bold+italic***, **bold**, and *italic* spans."""
    n = len(text)
    pos = 0
    while pos < n:
        # Locate next special opening marker among `, $, or *
        next_pos = n
        for ch in ("`", "$", "*"):
            idx = text.find(ch, pos)
            if idx != -1 and idx < next_pos:
                next_pos = idx

        if next_pos > pos:
            plain = _docx_clean_math_notation(text[pos:next_pos])
            if plain:
                run = paragraph.add_run(plain)
                run.font.name = base_font
                run.font.size = Pt(base_size_pt)
                run.bold = force_bold
                run.italic = force_italic
                if color_rgb:
                    run.font.color.rgb = color_rgb
            pos = next_pos
            if pos >= n:
                break

        ch = text[pos]
        if ch == "`":
            end = text.find("`", pos + 1)
            if end != -1:
                inner = text[pos + 1 : end]
                run = paragraph.add_run(inner)
                run.font.name = "Consolas"
                run.font.size = Pt(max(base_size_pt - 1.5, 8.5))
                run.bold = force_bold
                run.italic = force_italic
                run.font.color.rgb = color_rgb or RGBColor(0x1D, 0x35, 0x57)
                pos = end + 1
                continue
        elif ch == "$":
            end = text.find("$", pos + 1)
            if end != -1 and "\n" not in text[pos + 1 : end]:
                expr = text[pos + 1 : end].strip()
                if inline_omml_map and expr in inline_omml_map:
                    paragraph._p.append(copy.deepcopy(inline_omml_map[expr]))
                else:
                    fallback = _latex_inline_to_unicode(expr)
                    run = paragraph.add_run(fallback)
                    run.font.name = "Cambria Math"
                    run.font.size = Pt(base_size_pt)
                    run.bold = force_bold
                    run.italic = force_italic
                    if color_rgb:
                        run.font.color.rgb = color_rgb
                pos = end + 1
                continue
        elif ch == "*":
            for delim, b_flag, i_flag in (
                ("***", True, True),
                ("**", True, force_italic),
                ("*", force_bold, True),
            ):
                if text.startswith(delim, pos):
                    end = _find_closing_star_delim(text, pos + len(delim), delim)
                    if end != -1:
                        _add_formatted_runs(
                            paragraph,
                            text[pos + len(delim) : end],
                            base_font=base_font,
                            base_size_pt=base_size_pt,
                            force_bold=b_flag,
                            force_italic=i_flag,
                            color_rgb=color_rgb,
                            inline_omml_map=inline_omml_map,
                        )
                        pos = end + len(delim)
                        break
            else:
                run = paragraph.add_run("*")
                run.font.name = base_font
                run.font.size = Pt(base_size_pt)
                run.bold = force_bold
                run.italic = force_italic
                if color_rgb:
                    run.font.color.rgb = color_rgb
                pos += 1
            continue

        # Fallback literal single char if unclosed marker
        run = paragraph.add_run(ch)
        run.font.name = base_font
        run.font.size = Pt(base_size_pt)
        run.bold = force_bold
        run.italic = force_italic
        if color_rgb:
            run.font.color.rgb = color_rgb
        pos += 1


# ---------------------------------------------------------------------------
# XML Helpers for Academic Word (.docx)
# ---------------------------------------------------------------------------


def _set_cell_shading(cell: Any, hex_color: str) -> None:
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{hex_color}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def _set_cell_margins(cell: Any, top: int = 80, bottom: int = 80, left: int = 110, right: int = 110) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for side, val in [("top", top), ("bottom", bottom), ("left", left), ("right", right)]:
        node = OxmlElement(f"w:{side}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def _set_table_academic_borders(table: Any, border_color: str = "CBD5E1") -> None:
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="8" w:space="0" w:color="1D3557"/>'
        f'<w:bottom w:val="single" w:sz="8" w:space="0" w:color="1D3557"/>'
        f'<w:insideH w:val="single" w:sz="4" w:space="0" w:color="{border_color}"/>'
        f'<w:insideV w:val="single" w:sz="4" w:space="0" w:color="{border_color}"/>'
        f'<w:left w:val="none"/>'
        f'<w:right w:val="none"/>'
        f"</w:tblBorders>"
    )
    tblPr.append(borders)


def _set_repeat_table_header(row: Any) -> None:
    trPr = row._tr.get_or_add_trPr()
    tblHeader = OxmlElement("w:tblHeader")
    trPr.append(tblHeader)


def _prevent_row_split(row: Any) -> None:
    trPr = row._tr.get_or_add_trPr()
    cantSplit = OxmlElement("w:cantSplit")
    trPr.append(cantSplit)


def _add_page_number_field(run: Any) -> None:
    fldChar1 = parse_xml(r'<w:fldChar %s w:fldCharType="begin"/>' % nsdecls("w"))
    instrText = parse_xml(r'<w:instrText %s xml:space="preserve"> PAGE </w:instrText>' % nsdecls("w"))
    fldChar2 = parse_xml(r'<w:fldChar %s w:fldCharType="separate"/>' % nsdecls("w"))
    fldChar3 = parse_xml(r'<w:fldChar %s w:fldCharType="end"/>' % nsdecls("w"))
    run._r.append(fldChar1)
    run._r.append(instrText)
    run._r.append(fldChar2)
    run._r.append(fldChar3)


# ---------------------------------------------------------------------------
# Dual Renderers: Markdown (.md) and Microsoft Word (.docx)
# ---------------------------------------------------------------------------


def render_markdown(blocks: Sequence[DocBlock]) -> str:
    """Render Unified AST blocks to clean academic Markdown string."""
    parts: List[str] = []

    for blk in blocks:
        if isinstance(blk, CoverPageBlock):
            cover_lines = [
                f"# {blk.main_title}",
                "",
                f"**{blk.doc_code} | Ujian Akhir Semester (UAS) Mata Kuliah {blk.course_name}**  ",
                f"**Judul Proyek:** {blk.project_title}  ",
                f"**Tema:** {blk.theme}  ",
                f"**Jenis Permasalahan:** {blk.problem_type}  ",
                f"**Penulis / Peneliti:** {blk.author_name} (`NIM: {blk.author_nim}`)  ",
                f"**Program Studi / Institusi:** {blk.university_name}  ",
                f"**Dataset Sumber:** `{blk.dataset_ref}`  ",
                f"**Lingkungan Eksperimen:** Kaggle Notebook (`{blk.notebook_ref}`) & Prototipe Streamlit  ",
                f"**Tahun Akademik:** {blk.year_label}",
                "",
                "---",
            ]
            parts.append("\n".join(cover_lines))

        elif isinstance(blk, HeadingBlock):
            prefix = "#" * min(max(blk.level, 1), 4)
            parts.append(f"{prefix} {blk.text}")

        elif isinstance(blk, ParagraphBlock):
            parts.append(blk.text)

        elif isinstance(blk, BulletListBlock):
            lines = []
            for idx, item in enumerate(blk.items, start=1):
                marker = f"{idx}." if blk.ordered else "-"
                lines.append(f"{marker} {item}")
            parts.append("\n".join(lines))

        elif isinstance(blk, EquationBlock):
            if blk.label:
                parts.append(f"$${blk.latex_md} \\qquad \\text{{{blk.label}}}$$")
            else:
                parts.append(f"$${blk.latex_md}$$")

        elif isinstance(blk, TableBlock):
            lines = [f"**{blk.caption}**", ""]
            lines.append("| " + " | ".join(blk.headers) + " |")
            lines.append("| " + " | ".join(":---" for _ in blk.headers) + " |")
            for row in blk.rows:
                safe_cells = [str(c).replace("\n", " ") for c in row]
                lines.append("| " + " | ".join(safe_cells) + " |")
            parts.append("\n".join(lines))

        elif isinstance(blk, FigureBlock):
            parts.append(f"![{blk.caption}]({blk.md_rel_path})\n*{blk.caption}*")

        elif isinstance(blk, ReferenceListBlock):
            lines = [f"{idx}. {ref}" for idx, ref in enumerate(blk.references, start=1)]
            parts.append("\n".join(lines))

        elif isinstance(blk, PageBreakBlock):
            parts.append("---")

    return "\n\n".join(parts) + "\n"


def render_docx(blocks: Sequence[DocBlock], out_path: Path, header_label: str) -> None:
    """Render Unified AST blocks to formal Indonesian academic Microsoft Word (.docx)."""
    disp_omml_map, inl_omml_map = _compile_omml_math_bank(blocks)
    doc = Document()

    # Configure A4 page & academic margins (Left 3.0 cm, Top/Bottom/Right 2.54 cm)
    section = doc.sections[0]
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.top_margin = Cm(2.54)
    section.bottom_margin = Cm(2.54)
    section.left_margin = Cm(3.0)
    section.right_margin = Cm(2.54)
    section.different_first_page_header_footer = True

    # Subtle running header & footer page numbers on content pages
    hdr = section.header.paragraphs[0]
    hdr.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    hrun = hdr.add_run(header_label)
    hrun.font.name = "Times New Roman"
    hrun.font.size = Pt(9)
    hrun.font.italic = True
    hrun.font.color.rgb = RGBColor(0x64, 0x74, 0x8B)

    ftr = section.footer.paragraphs[0]
    ftr.alignment = WD_ALIGN_PARAGRAPH.CENTER
    frun_pre = ftr.add_run("Halaman ")
    frun_pre.font.name = "Times New Roman"
    frun_pre.font.size = Pt(10)
    frun_pre.font.color.rgb = RGBColor(0x47, 0x55, 0x69)
    frun_pg = ftr.add_run()
    frun_pg.font.name = "Times New Roman"
    frun_pg.font.size = Pt(10)
    frun_pg.font.color.rgb = RGBColor(0x47, 0x55, 0x69)
    _add_page_number_field(frun_pg)

    # Configure Base Normal & Heading styles (Times New Roman 12 pt, 1.5 line spacing)
    normal_style = doc.styles["Normal"]
    normal_style.font.name = "Times New Roman"
    normal_style.font.size = Pt(12)
    normal_style.font.color.rgb = RGBColor(0x11, 0x18, 0x27)
    normal_style.paragraph_format.line_spacing = 1.5
    normal_style.paragraph_format.space_after = Pt(6)

    heading_specs = {
        "Heading 1": (14, RGBColor(0x1D, 0x35, 0x57), 14, 6),
        "Heading 2": (12, RGBColor(0x1E, 0x3A, 0x5F), 10, 4),
        "Heading 3": (12, RGBColor(0x33, 0x41, 0x55), 8, 3),
    }
    for style_name, (size_pt, color, sb, sa) in heading_specs.items():
        st = doc.styles[style_name]
        st.font.name = "Times New Roman"
        st.font.size = Pt(size_pt)
        st.font.bold = True
        st.font.color.rgb = color
        st.paragraph_format.line_spacing = 1.25
        st.paragraph_format.space_before = Pt(sb)
        st.paragraph_format.space_after = Pt(sa)
        st.paragraph_format.keep_with_next = True

    align_map = {
        "justify": WD_ALIGN_PARAGRAPH.JUSTIFY,
        "left": WD_ALIGN_PARAGRAPH.LEFT,
        "center": WD_ALIGN_PARAGRAPH.CENTER,
        "right": WD_ALIGN_PARAGRAPH.RIGHT,
    }

    for blk in blocks:
        if isinstance(blk, CoverPageBlock):
            p_top = doc.add_paragraph()
            p_top.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p_top.paragraph_format.line_spacing = 1.25
            r_code = p_top.add_run(f"{blk.doc_code}\nUJIAN AKHIR SEMESTER (UAS) MATA KULIAH {blk.course_name.upper()}")
            r_code.font.name = "Times New Roman"
            r_code.font.size = Pt(14)
            r_code.bold = True
            r_code.font.color.rgb = RGBColor(0x1D, 0x35, 0x57)

            doc.add_paragraph()
            p_title = doc.add_paragraph()
            p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p_title.paragraph_format.line_spacing = 1.35
            r_t = p_title.add_run(blk.main_title)
            r_t.font.name = "Times New Roman"
            r_t.font.size = Pt(16)
            r_t.bold = True
            r_t.font.color.rgb = RGBColor(0x0F, 0x17, 0x2A)

            p_sub = doc.add_paragraph()
            p_sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p_sub.paragraph_format.line_spacing = 1.3
            r_s = p_sub.add_run(blk.project_title)
            r_s.font.name = "Times New Roman"
            r_s.font.size = Pt(12.5)
            r_s.italic = True
            r_s.font.color.rgb = RGBColor(0x33, 0x41, 0x55)

            if blk.logo_path and blk.logo_path.exists():
                p_logo = doc.add_paragraph()
                p_logo.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p_logo.paragraph_format.space_before = Pt(16)
                p_logo.paragraph_format.space_after = Pt(16)
                p_logo.add_run().add_picture(str(blk.logo_path), width=Inches(1.15))

            p_meta = doc.add_paragraph()
            p_meta.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p_meta.paragraph_format.line_spacing = 1.4
            p_meta.paragraph_format.space_before = Pt(12)
            meta_text = (
                f"Tema Proyek: {blk.theme}\n"
                f"Jenis Permasalahan: {blk.problem_type}\n\n"
                f"Disusun Oleh:\n"
                f"{blk.author_name}\n"
                f"NIM: {blk.author_nim}\n\n"
                f"Mata Kuliah: {blk.course_name}\n"
                f"{blk.university_name}\n"
                f"Tahun Akademik {blk.year_label}\n\n"
                f"Dataset: {blk.dataset_ref}\n"
                f"Kaggle Notebook: {blk.notebook_ref}"
            )
            r_m = p_meta.add_run(meta_text)
            r_m.font.name = "Times New Roman"
            r_m.font.size = Pt(12)
            doc.add_page_break()

        elif isinstance(blk, HeadingBlock):
            if blk.page_break_before:
                doc.add_page_break()
            lvl = min(max(blk.level - 1, 1), 3) if blk.level >= 2 else 1
            h = doc.add_heading(blk.text, level=lvl)
            if blk.level == 2 and blk.text.startswith("BAB "):
                h.alignment = WD_ALIGN_PARAGRAPH.CENTER
            else:
                h.alignment = WD_ALIGN_PARAGRAPH.LEFT
            for r in h.runs:
                r.font.name = "Times New Roman"

        elif isinstance(blk, ParagraphBlock):
            p = doc.add_paragraph()
            p.alignment = align_map.get(blk.align, WD_ALIGN_PARAGRAPH.JUSTIFY)
            p.paragraph_format.line_spacing = 1.5
            p.paragraph_format.space_after = Pt(blk.space_after_pt)
            _add_formatted_runs(
                p,
                blk.text,
                base_font="Times New Roman",
                base_size_pt=12.0,
                force_bold=blk.bold,
                force_italic=blk.italic,
                inline_omml_map=inl_omml_map,
            )

        elif isinstance(blk, BulletListBlock):
            for idx, item in enumerate(blk.items, start=1):
                p = doc.add_paragraph()
                p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
                p.paragraph_format.line_spacing = 1.5
                p.paragraph_format.left_indent = Cm(1.0)
                p.paragraph_format.first_line_indent = Cm(-0.5)
                p.paragraph_format.space_after = Pt(4)
                prefix = f"{idx}.  " if blk.ordered else "•  "
                r_pre = p.add_run(prefix)
                r_pre.font.name = "Times New Roman"
                r_pre.font.size = Pt(12)
                r_pre.bold = True
                _add_formatted_runs(
                    p,
                    item,
                    base_font="Times New Roman",
                    base_size_pt=12.0,
                    inline_omml_map=inl_omml_map,
                )

        elif isinstance(blk, EquationBlock):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.line_spacing = 1.25
            p.paragraph_format.space_before = Pt(6)
            p.paragraph_format.space_after = Pt(6)
            tex_key = f"{blk.latex_md} \\qquad \\text{{{blk.label}}}" if blk.label else blk.latex_md
            if tex_key in disp_omml_map:
                p._p.append(copy.deepcopy(disp_omml_map[tex_key]))
            else:
                eq_display = f"{blk.docx_text}    {blk.label}".strip() if blk.label else blk.docx_text
                r = p.add_run(eq_display)
                r.font.name = "Cambria Math"
                r.font.size = Pt(11.5)
                r.font.color.rgb = RGBColor(0x0F, 0x17, 0x2A)

        elif isinstance(blk, TableBlock):
            p_cap = doc.add_paragraph()
            p_cap.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p_cap.paragraph_format.line_spacing = 1.25
            p_cap.paragraph_format.space_before = Pt(8)
            p_cap.paragraph_format.space_after = Pt(3)
            p_cap.paragraph_format.keep_with_next = True
            _add_formatted_runs(
                p_cap,
                blk.caption,
                base_font="Times New Roman",
                base_size_pt=11.0,
                force_bold=True,
                color_rgb=RGBColor(0x1D, 0x35, 0x57),
                inline_omml_map=inl_omml_map,
            )

            table = doc.add_table(rows=1, cols=len(blk.headers))
            table.alignment = WD_TABLE_ALIGNMENT.CENTER
            table.autofit = blk.col_widths_in is None
            _set_table_academic_borders(table)

            hdr_row = table.rows[0]
            _set_repeat_table_header(hdr_row)
            _prevent_row_split(hdr_row)
            for i, h_text in enumerate(blk.headers):
                cell = hdr_row.cells[i]
                if blk.col_widths_in and i < len(blk.col_widths_in):
                    cell.width = Inches(blk.col_widths_in[i])
                cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
                _set_cell_shading(cell, "1D3557")
                _set_cell_margins(cell, top=75, bottom=75, left=85, right=85)
                cp = cell.paragraphs[0]
                cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
                cp.paragraph_format.line_spacing = 1.15
                cp.paragraph_format.space_after = Pt(0)
                _add_formatted_runs(
                    cp,
                    h_text,
                    base_font="Times New Roman",
                    base_size_pt=blk.font_size_pt,
                    force_bold=True,
                    color_rgb=RGBColor(0xFF, 0xFF, 0xFF),
                    inline_omml_map=inl_omml_map,
                )

            for r_idx, row_vals in enumerate(blk.rows):
                row_obj = table.add_row()
                _prevent_row_split(row_obj)
                bg_hex = "F8FAFC" if r_idx % 2 == 1 else "FFFFFF"
                for i, val in enumerate(row_vals):
                    cell = row_obj.cells[i]
                    if blk.col_widths_in and i < len(blk.col_widths_in):
                        cell.width = Inches(blk.col_widths_in[i])
                    cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
                    _set_cell_shading(cell, bg_hex)
                    _set_cell_margins(cell, top=60, bottom=60, left=85, right=85)
                    cp = cell.paragraphs[0]
                    cp.alignment = WD_ALIGN_PARAGRAPH.LEFT
                    cp.paragraph_format.line_spacing = 1.15
                    cp.paragraph_format.space_after = Pt(0)
                    _add_formatted_runs(
                        cp,
                        str(val),
                        base_font="Times New Roman",
                        base_size_pt=blk.font_size_pt,
                        inline_omml_map=inl_omml_map,
                    )

            p_sp = doc.add_paragraph()
            p_sp.paragraph_format.space_after = Pt(4)

        elif isinstance(blk, FigureBlock):
            if blk.image_path.exists():
                p_img = doc.add_paragraph()
                p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p_img.paragraph_format.space_before = Pt(8)
                p_img.paragraph_format.space_after = Pt(3)
                p_img.paragraph_format.keep_with_next = True
                p_img.add_run().add_picture(str(blk.image_path), width=Inches(blk.width_inches))

                p_cap = doc.add_paragraph()
                p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p_cap.paragraph_format.line_spacing = 1.2
                p_cap.paragraph_format.space_after = Pt(8)
                _add_formatted_runs(
                    p_cap,
                    blk.caption,
                    base_font="Times New Roman",
                    base_size_pt=10.5,
                    force_italic=True,
                    color_rgb=RGBColor(0x33, 0x41, 0x55),
                    inline_omml_map=inl_omml_map,
                )

        elif isinstance(blk, ReferenceListBlock):
            for ref in blk.references:
                p_ref = doc.add_paragraph()
                p_ref.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
                p_ref.paragraph_format.line_spacing = 1.5
                p_ref.paragraph_format.left_indent = Cm(1.27)
                p_ref.paragraph_format.first_line_indent = Cm(-1.27)
                p_ref.paragraph_format.space_after = Pt(6)
                _add_formatted_runs(p_ref, ref, base_font="Times New Roman", base_size_pt=12.0)

        elif isinstance(blk, PageBreakBlock):
            doc.add_page_break()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out_path))
