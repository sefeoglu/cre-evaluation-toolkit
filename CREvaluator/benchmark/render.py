"""Render the CRE methods table as Markdown or LaTeX."""

from __future__ import annotations

from .methods import list_methods


def to_markdown() -> str:
    """Render the methods table as Markdown."""
    rows = ["| Method | Repository | Random Seed / Configuration |", "|---|---|---|"]
    for m in list_methods():
        rows.append(f"| {m.name} | {m.repository or '--'} | {m.configuration} |")
    return "\n".join(rows)


def to_latex() -> str:
    """Render the methods table as a LaTeX ``tabular`` environment."""
    lines = [
        r"\begin{tabular}{@{}llp{4.2cm}@{}}",
        r"\toprule",
        r"Method & Repository & Random Seed / Configuration \\",
        r"\midrule",
    ]
    for m in list_methods():
        repo = rf"\url{{{m.repository}}}" if m.repository else "--"
        config = (
            "Follows the settings of \\cite{cui-etal-2021-refining}, as reported in the paper"
            if m.seed is None
            else m.configuration
        )
        lines.append(f"{m.name} & {repo} & {config} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)
