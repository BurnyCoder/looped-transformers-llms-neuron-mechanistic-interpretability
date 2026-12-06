"""One model-free command that regenerates every table, figure, summary image, README block and the website.

Usage: `uv run python -m loopneuron.render` (no GPU, no model download; it reads results/Ouro-1.4B/*.json only).
Local: `render_all` writes reports/tables/*.md (reporting.write_tables), figures/*.png (plots.all_figures), and, when the
full set of results exists, figures/comparison.png, figures/steering_examples.gif, figures/summary_x.png,
figures/poster.{png,pdf}, the generated blocks of README.md (reporting.sync_readme) and docs/index.html (site.write_site).
Global context: run_pipeline.report calls it after the model-dependent pages (docs/viewer/, neuron_loops_*.png);
every number in those outputs comes from loopneuron.headline.load, so editing a results file and re-running this
module updates all of them consistently. Generated README blocks must never be edited by hand.
"""
from __future__ import annotations

import sys
from pathlib import Path

from loopneuron import headline, plots, posters, reporting, site

# Results files that headline.load and the README/site blocks read; without all of them only tables and figures render
NEEDED = ("confirm.json", "followups.json", "extras.json", "llm_judge.json", "replication.json", "replication_fresh.json",
          "candidates.json", "screen.json", "loop_structure.json", "audit.json", "setup_check.json",
          "cross_loop_corr.npz", "confirm_examples.jsonl", "replication_examples.jsonl", "featured_neurons.jsonl")


def render_all(res_dir: Path, root: Path, table_dir: Path | None = None, publish: bool = True) -> list[Path]:
    """Regenerate outputs under `root`; `publish=False` (dry runs) leaves README.md and docs/index.html untouched."""
    fig_dir = root / "figures"
    made = reporting.write_tables(res_dir, table_dir or root / "reports" / "tables") + plots.all_figures(res_dir, fig_dir)
    if not all((res_dir / n).exists() for n in NEEDED):
        return made  # partial run: summary images, README blocks and the site need the complete set of results
    h = headline.load(res_dir)
    made += [plots.comparison(h, fig_dir / "comparison.png"), plots.examples_gif(res_dir, h, fig_dir / "steering_examples.gif"),
             posters.x_card(res_dir, h, fig_dir / "summary_x.png"),
             posters.poster(res_dir, h, fig_dir, fig_dir / "poster.png", fig_dir / "poster.pdf"), fig_dir / "poster.pdf"]
    if publish:
        reporting.sync_readme(root / "README.md", reporting.readme_blocks(res_dir, h))
        made += [root / "README.md", site.write_site(res_dir, h, root / "docs" / "index.html")]
    return made


if __name__ == "__main__":
    repo = Path(__file__).resolve().parents[2]  # src/loopneuron/render.py -> repository root
    res = Path(sys.argv[1]) if len(sys.argv) > 1 else repo / "results" / "Ouro-1.4B"
    for p in render_all(res, repo):
        print(p.relative_to(repo) if p.is_relative_to(repo) else p)
