"""The website generator must emit a self-contained page whose embedded JSON parses and carries every chart input."""
import json
import re
from pathlib import Path

from loopneuron import headline, site

RES = Path(__file__).resolve().parents[1] / "results" / "Ouro-1.4B"  # committed results of the finished run


def test_md_table_html_escapes_and_bolds():
    out = site.md_table_html("| a | b |\n|---|---|\n| **x** | 1 \\| 2 <3 |\n")
    assert out.count("<tr>") == 2 and "<b>x</b>" in out and "1 | 2 &lt;3" in out


def test_write_site_embeds_parsable_data(tmp_path):
    h = headline.load(RES)
    page = site.write_site(RES, h, tmp_path / "index.html").read_text(encoding="utf-8")
    assert "/*DATA*/" not in page
    js = re.search(r"const D = (.*?);\n", page).group(1)
    d = json.loads(js.replace("<\\/", "</"))
    assert len([n for n in d["neurons"] if n["confirmatory"]]) == h["study"]["K"]
    assert all(len(n["examples"]) == 8 for n in d["neurons"] if n["confirmatory"])  # 8 saved prompts per neuron
    used = set(re.findall(r'data-k="(\w+)"', page))
    assert used <= set(d["fmt"]), f"template uses fmt keys missing from site._fmt: {used - set(d['fmt'])}"


def test_render_skips_summary_outputs_when_a_neuron_lacks_followups(tmp_path):
    """A run where a confirm candidate is not significant has no follow-ups for it: render must skip, not crash."""
    import shutil

    from loopneuron import render

    assert render.missing_inputs(RES) == []
    res = tmp_path / "res"
    shutil.copytree(RES, res, ignore=shutil.ignore_patterns("atlas.pt"))
    fu = json.loads((res / "followups.json").read_text(encoding="utf-8"))
    key = json.loads((res / "confirm.json").read_text(encoding="utf-8"))["results"][0]["key"]
    del fu[key]
    (res / "followups.json").write_text(json.dumps(fu), encoding="utf-8")
    assert render.missing_inputs(res) == [f"follow-ups/judge for {key}"]
    (res / "featured_neurons.jsonl").unlink()
    assert render.missing_inputs(res) == ["featured_neurons.jsonl"]
