"""Generate official Mini Capstone technical report (MD & DOCX) with 1:1 full parity."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from src.config import AUTHOR_INFO, METRICS_PATH, REPORT_DIR
from src.report_credit_part_a import (
    build_credit_part_a_blocks,
    compute_credit_risk_empirical_stats,
)
from src.report_credit_part_b import build_credit_part_b_blocks
from src.report_engine import DocBlock, render_docx, render_markdown


def assemble_credit_report_blocks(metrics: Dict[str, Any]) -> List[DocBlock]:
    """Combine Part A (Cover..BAB III) and Part B (BAB IV..25 APA References) into one AST."""
    stats_bundle = compute_credit_risk_empirical_stats()
    blocks_a = build_credit_part_a_blocks(metrics, stats_bundle)
    blocks_b = build_credit_part_b_blocks(metrics)
    return blocks_a + blocks_b


def build_markdown_report(metrics: Dict[str, Any]) -> str:
    """Build complete Markdown report from the unified AST."""
    return render_markdown(assemble_credit_report_blocks(metrics))


def build_docx_report(metrics: Dict[str, Any], out_path: Path) -> None:
    """Build formal academic Word (.docx) report with 100% parity to Markdown."""
    header_label = (
        f"CekLayak AI — Laporan Mini Capstone Project ({AUTHOR_INFO['name']} | {AUTHOR_INFO['university']})"
    )
    render_docx(assemble_credit_report_blocks(metrics), out_path, header_label=header_label)


def main() -> None:
    if not METRICS_PATH.exists():
        raise FileNotFoundError(f"Metrics JSON belum ditemukan di {METRICS_PATH}")
    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        metrics = json.load(f)

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    blocks = assemble_credit_report_blocks(metrics)

    md_path = REPORT_DIR / "Laporan_Teknis_UAS_ML_Credit_Risk.md"
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(render_markdown(blocks))

    docx_path = REPORT_DIR / "Laporan_Teknis_UAS_ML_Credit_Risk.docx"
    header_label = (
        f"CekLayak AI — Laporan Mini Capstone Project ({AUTHOR_INFO['name']} | {AUTHOR_INFO['university']})"
    )
    render_docx(blocks, docx_path, header_label=header_label)
    print("Generated:", md_path)
    print("Generated:", docx_path)


if __name__ == "__main__":
    main()
