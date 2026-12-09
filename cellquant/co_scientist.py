"""Multimodal Phenotype-Grounded Co-Scientist Agent with Experiment-Conditioned Elo Ranking.

Innovates beyond text-only tournament co-scientist agents for live-cell microscopy:
1. Multimodal Experiment Digest: pairs compact distribution-preserving statistical profiles
   (capturing bulk shifts, upper/lower distribution tails, and time-course trends without
   overflowing context windows) with automatically selected representative cell overlay
   images (median and tail exemplars across conditions) fed directly to a VLM.
2. Two-Stage Literature Grounding & Critique: queries Europe PMC and NCBI PubMed broadly
   to seed diverse candidate hypotheses, followed by targeted retrieval of supporting and
   contradicting mechanistic papers.
3. Experiment-Conditioned Pairwise Elo Tournament: ranks competing hypotheses through
   pairwise VLM debates coupled with an explicit Experimental Consistency Score evaluating
   dose/intensity monotonicity, multi-genotype knockout specificity, and visual-morphological
   congruence.
"""

from __future__ import annotations

import csv
import json
import math
import re
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple


def _clean_floats(values: Iterable[Any]) -> List[float]:
    out: List[float] = []
    for v in values:
        if v is None or v == "":
            continue
        try:
            fv = float(v)
            if math.isfinite(fv):
                out.append(fv)
        except (ValueError, TypeError):
            continue
    return out


def _percentile(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = max(0.0, min(1.0, float(q))) * (len(sorted_vals) - 1)
    lo, hi = int(math.floor(pos)), int(math.ceil(pos))
    if lo == hi:
        return float(sorted_vals[lo])
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def mann_whitney_pvalue(u_vals: Sequence[float], v_vals: Sequence[float]) -> float:
    n1, n2 = len(u_vals), len(v_vals)
    if n1 < 2 or n2 < 2:
        return 1.0
    combined = sorted([(val, 0) for val in u_vals] + [(val, 1) for val in v_vals], key=lambda x: x[0])
    n = n1 + n2
    ranks = [0.0] * n
    tie_sum = 0.0
    i = 0
    while i < n:
        j = i + 1
        while j < n and combined[j][0] == combined[i][0]:
            j += 1
        avg_r = 0.5 * ((i + 1) + j)
        for k in range(i, j):
            ranks[k] = avg_r
        t = j - i
        if t > 1:
            tie_sum += (t ** 3 - t)
        i = j
    r1 = sum(ranks[k] for k in range(n) if combined[k][1] == 0)
    u1 = r1 - n1 * (n1 + 1) / 2.0
    mu = 0.5 * n1 * n2
    var = (n1 * n2 / 12.0) * ((n + 1) - (tie_sum / (n * (n - 1)) if n > 1 else 0.0))
    if var <= 1e-12:
        return 1.0
    z = max(0.0, (abs(u1 - mu) - 0.5) / math.sqrt(var))
    return max(0.0, min(1.0, math.erfc(z / math.sqrt(2.0))))


def _extract_numeric_dose(condition_name: str) -> Optional[float]:
    """Extract numeric dose/concentration/laser-power value from condition label if present."""
    m = re.search(
        r"(\d+(?:\.\d+)?)\s*(?:um|µm|nm|mm|mg|ug|µg|mw|%|intensity)?\b",
        condition_name.lower(),
    )
    if not m:
        m = re.search(r"(?:intensity|dose|power|conc)[_-]?(\d+(?:\.\d+)?)", condition_name.lower())
    if m:
        try:
            return float(m.group(1))
        except ValueError:
            return None
    return None


class DistributionSummarizer:
    """Compiles compact distribution profiles, dose/genotype signals, and selects exemplar images."""

    CONTROL_HINTS = ("ctrl", "control", "wt", "vehicle", "dmso", "untreated")
    IMAGE_PATTERNS = ("*structure_chan*.png", "*_analysis_cell_seg*.png", "*_seg.png")

    def summarize_values(self, values: Sequence[float]) -> Optional[Dict[str, float]]:
        clean = _clean_floats(values)
        n = len(clean)
        if n == 0:
            return None
        s = sorted(clean)
        mean = sum(s) / n
        std = math.sqrt(sum((v - mean) ** 2 for v in s) / (n - 1)) if n > 1 else 0.0
        sem = std / math.sqrt(n)
        q25, med, q75 = _percentile(s, 0.25), _percentile(s, 0.50), _percentile(s, 0.75)
        return {
            "n": n,
            "mean": mean,
            "std": std,
            "sem": sem,
            "median": med,
            "iqr": q75 - q25,
            "lower_tail": _percentile(s, 0.10),
            "upper_tail": _percentile(s, 0.95),
            "extreme_tail": _percentile(s, 0.99),
        }

    def compare_conditions(self, cond_vals: Sequence[float], ref_vals: Sequence[float]) -> Optional[Dict[str, float]]:
        c = _clean_floats(cond_vals)
        r = _clean_floats(ref_vals)
        if len(c) < 2 or len(r) < 2:
            return None
        sc = self.summarize_values(c)
        sr = self.summarize_values(r)
        assert sc is not None and sr is not None
        pooled_var = ((sc["n"] - 1) * sc["std"] ** 2 + (sr["n"] - 1) * sr["std"] ** 2) / max(1, sc["n"] + sr["n"] - 2)
        cohens_d = (sc["mean"] - sr["mean"]) / math.sqrt(max(1e-12, pooled_var))
        p_val = mann_whitney_pvalue(c, r)
        tail_enrichment = (sum(1 for v in c if v > sr["upper_tail"]) / sc["n"]) / 0.05
        return {
            "cohens_d": cohens_d,
            "p_value": p_val,
            "fold_change": sc["mean"] / sr["mean"] if abs(sr["mean"]) > 1e-9 else float("nan"),
            "upper_tail_enrichment": tail_enrichment,
        }

    def select_representative_images(self, root: Path, max_per_condition: int = 2) -> List[str]:
        """Select representative median and tail-phenotype cell overlay PNGs across conditions for VLM input."""
        if not root.exists():
            return []
        selected: List[str] = []
        for sub in sorted(p for p in root.iterdir() if p.is_dir()):
            candidates: List[Path] = []
            for pat in self.IMAGE_PATTERNS:
                candidates.extend(sorted(sub.rglob(pat)))
                if candidates:
                    break
            if not candidates:
                continue
            # Pick middle (typical) and upper-end exemplar
            picks = [candidates[len(candidates) // 2]]
            if len(candidates) > 2 and max_per_condition >= 2:
                picks.append(candidates[-1])
            for pk in picks[:max_per_condition]:
                selected.append(str(pk))
        return selected[:6]

    def compute_dose_monotonicity(self, summaries: Dict[str, Dict[int, Dict[str, Dict[str, float]]]]) -> Dict[str, float]:
        """Detect monotonic dose / laser-intensity response across conditions carrying numeric doses."""
        dosed: List[Tuple[float, str]] = []
        for cname in summaries:
            d = _extract_numeric_dose(cname)
            if d is not None:
                dosed.append((d, cname))
        if len(dosed) < 3:
            return {}
        dosed.sort(key=lambda x: x[0])
        feature_monotonicity: Dict[str, float] = {}
        first_cond_tps = summaries[dosed[0][1]]
        if not first_cond_tps:
            return {}
        rep_tp = sorted(first_cond_tps.keys())[-1]
        for feat in first_cond_tps[rep_tp]:
            ys = []
            for _, cname in dosed:
                tp_map = summaries[cname]
                tp = rep_tp if rep_tp in tp_map else sorted(tp_map.keys())[-1]
                if feat in tp_map[tp]:
                    ys.append(tp_map[tp][feat]["mean"])
            if len(ys) >= 3:
                diffs = [ys[i + 1] - ys[i] for i in range(len(ys) - 1)]
                pos = sum(1 for df in diffs if df > 0) / len(diffs)
                neg = sum(1 for df in diffs if df < 0) / len(diffs)
                feature_monotonicity[feat] = round(max(pos, neg), 3)
        return feature_monotonicity

    def summarize_folder(self, base_folder: str | Path) -> Dict[str, Any]:
        root = Path(base_folder)
        raw_by_cond: Dict[str, Dict[int, Dict[str, List[float]]]] = {}
        if root.exists():
            for sub in sorted(p for p in root.iterdir() if p.is_dir()):
                tp_data = self._read_condition_csvs(sub)
                if tp_data:
                    raw_by_cond[sub.name] = tp_data

        cond_names = list(raw_by_cond.keys())
        ref_cond = next(
            (c for c in cond_names if any(h in c.lower() for h in self.CONTROL_HINTS)),
            cond_names[0] if cond_names else None,
        )

        summaries: Dict[str, Dict[int, Dict[str, Dict[str, float]]]] = {}
        comparisons: List[Dict[str, Any]] = []
        time_trends: List[Dict[str, Any]] = []

        for cname, tp_map in raw_by_cond.items():
            summaries[cname] = {}
            features = sorted({f for cols in tp_map.values() for f in cols.keys()})
            for tp in sorted(tp_map.keys()):
                summaries[cname][tp] = {}
                for feat, vals in tp_map[tp].items():
                    st = self.summarize_values(vals)
                    if st is not None:
                        summaries[cname][tp][feat] = st

            if len(tp_map) >= 2:
                tps = sorted(tp_map.keys())
                for feat in features:
                    v0 = _clean_floats(tp_map[tps[0]].get(feat, []))
                    v1 = _clean_floats(tp_map[tps[-1]].get(feat, []))
                    if v0 and v1:
                        m0, m1 = sum(v0) / len(v0), sum(v1) / len(v1)
                        time_trends.append({
                            "condition": cname, "feature": feat,
                            "n_timepoints": len(tps), "start_mean": m0, "end_mean": m1,
                            "net_change": m1 - m0,
                        })

        if ref_cond and ref_cond in raw_by_cond:
            ref_tp = sorted(raw_by_cond[ref_cond].keys())[-1]
            for cname in cond_names:
                if cname == ref_cond:
                    continue
                target_tp = ref_tp if ref_tp in raw_by_cond[cname] else sorted(raw_by_cond[cname].keys())[-1]
                for feat in sorted(set(raw_by_cond[ref_cond][ref_tp]) & set(raw_by_cond[cname][target_tp])):
                    cmp_res = self.compare_conditions(
                        raw_by_cond[cname][target_tp][feat],
                        raw_by_cond[ref_cond][ref_tp][feat],
                    )
                    if cmp_res is not None:
                        comparisons.append({"condition": cname, "reference": ref_cond, "feature": feat, **cmp_res})

        comparisons.sort(key=lambda x: abs(x["cohens_d"]), reverse=True)
        return {
            "reference_condition": ref_cond,
            "summaries": summaries,
            "comparisons": comparisons,
            "time_trends": time_trends,
            "dose_monotonicity": self.compute_dose_monotonicity(summaries),
            "exemplar_images": self.select_representative_images(root),
        }

    @staticmethod
    def _read_condition_csvs(subfolder: Path) -> Dict[int, Dict[str, List[float]]]:
        files = list(subfolder.glob("statistic_time*.csv")) or list(subfolder.glob("*/statistic_time*.csv"))
        tp_map: Dict[int, Dict[str, List[float]]] = {}
        for p in files:
            m = re.search(r"statistic_time(-?\d+)", p.stem)
            if not m:
                continue
            tp = int(m.group(1))
            try:
                with open(p, "r", encoding="utf-8", errors="ignore") as f:
                    for row in csv.DictReader(f):
                        for k, v in row.items():
                            if not k or k.lower() == "name":
                                continue
                            try:
                                fv = float(v)
                                if math.isfinite(fv):
                                    tp_map.setdefault(tp, {}).setdefault(k, []).append(fv)
                            except (ValueError, TypeError):
                                continue
            except OSError:
                continue
        return tp_map

    def format_for_prompt(self, data_summary: Dict[str, Any], max_features: int = 10) -> str:
        lines = ["## Quantitative Organelle Distribution & Perturbation Profile"]
        for c in (data_summary.get("comparisons") or [])[:max_features]:
            lines.append(
                f"- **{c['condition']} vs {c['reference']}** ({c['feature']}): "
                f"fold-change={c['fold_change']:.2f}, Cohen's d={c['cohens_d']:+.2f}, "
                f"p={c['p_value']:.2e}, upper-tail enrichment={c['upper_tail_enrichment']:.2f}x"
            )
        dose_mono = data_summary.get("dose_monotonicity") or {}
        if dose_mono:
            lines.append(f"- **Dose / intensity monotonicity score**: {dose_mono}")
        for tr in (data_summary.get("time_trends") or [])[:max_features]:
            lines.append(
                f"- **Trajectory {tr['condition']}** ({tr['feature']}, {tr['n_timepoints']} frames): "
                f"{tr['start_mean']:.2f} -> {tr['end_mean']:.2f} (Δ={tr['net_change']:+.2f})"
            )
        for cname, tp_map in (data_summary.get("summaries") or {}).items():
            if not tp_map:
                continue
            rep_tp = sorted(tp_map.keys())[-1]
            lines.append(f"### {cname} (t={rep_tp})")
            for feat, st in list(tp_map[rep_tp].items())[:max_features]:
                lines.append(
                    f"- {feat} (n={st['n']}): mean={st['mean']:.2f}±{st['sem']:.2f}, "
                    f"median={st['median']:.2f} [IQR={st['iqr']:.2f}], "
                    f"upper-tail={st['upper_tail']:.2f}, extreme-tail={st['extreme_tail']:.2f}"
                )
        return "\n".join(lines)


@dataclass
class PaperSummary:
    pmid: str
    title: str
    abstract: str
    journal: str
    year: str
    score: float = 0.0


class LiteratureSearchClient:
    """Queries Europe PMC and NCBI PubMed REST APIs and ranks papers by relevance."""

    EUROPE_PMC_URL = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
    PUBMED_SEARCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
    PUBMED_FETCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"

    def __init__(self, timeout_sec: float = 8.0):
        self.timeout_sec = float(timeout_sec)

    def search(self, queries: Sequence[str], keywords: Sequence[str], top_k: int = 8) -> List[PaperSummary]:
        merged: Dict[str, PaperSummary] = {}
        for q in queries:
            if not q.strip():
                continue
            for paper in self._query_europe_pmc(q) + self._query_pubmed(q):
                key = paper.pmid or paper.title.lower()[:80]
                if key not in merged or len(paper.abstract) > len(merged[key].abstract):
                    merged[key] = paper
        return self.rank_papers(list(merged.values()), keywords)[:top_k]

    @staticmethod
    def rank_papers(papers: Sequence[PaperSummary], keywords: Sequence[str]) -> List[PaperSummary]:
        kw_list = [k.lower() for k in keywords if len(k) >= 3]
        scored: List[PaperSummary] = []
        for p in papers:
            tt, ta = p.title.lower(), p.abstract.lower()
            sc = sum((2.5 if kw in tt else 0.0) + (1.0 if kw in ta else 0.0) for kw in set(kw_list))
            scored.append(PaperSummary(p.pmid, p.title, p.abstract, p.journal, p.year, sc))
        scored.sort(key=lambda item: item.score, reverse=True)
        return scored

    def _query_europe_pmc(self, query: str, page_size: int = 12) -> List[PaperSummary]:
        params = urllib.parse.urlencode({"query": query, "format": "json", "resultType": "core", "pageSize": page_size})
        try:
            req = urllib.request.Request(f"{self.EUROPE_PMC_URL}?{params}", headers={"User-Agent": "Micro-Copilot/2.0"})
            with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                data = json.loads(resp.read().decode("utf-8", errors="ignore"))
        except Exception:
            return []
        out: List[PaperSummary] = []
        for item in data.get("resultList", {}).get("result", []) or []:
            title = str(item.get("title") or "").strip()
            abstract = re.sub(r"<[^>]+>", " ", str(item.get("abstractText") or "")).strip()
            if title:
                out.append(PaperSummary(
                    str(item.get("pmid") or item.get("id") or ""), title, abstract,
                    str(item.get("journalTitle") or ""), str(item.get("pubYear") or ""),
                ))
        return out

    def _query_pubmed(self, query: str, retmax: int = 8) -> List[PaperSummary]:
        try:
            sp = urllib.parse.urlencode({"db": "pubmed", "term": query, "retmode": "json", "retmax": retmax})
            with urllib.request.urlopen(f"{self.PUBMED_SEARCH_URL}?{sp}", timeout=self.timeout_sec) as r:
                ids = json.loads(r.read().decode("utf-8", errors="ignore")).get("esearchresult", {}).get("idlist", [])
            if not ids:
                return []
            fp = urllib.parse.urlencode({"db": "pubmed", "id": ",".join(ids), "retmode": "xml"})
            with urllib.request.urlopen(f"{self.PUBMED_FETCH_URL}?{fp}", timeout=self.timeout_sec) as r:
                root = ET.fromstring(r.read())
        except Exception:
            return []
        out: List[PaperSummary] = []
        for art in root.findall(".//PubmedArticle"):
            pmid = (art.findtext(".//PMID") or "").strip()
            t_el = art.find(".//ArticleTitle")
            title = "".join(t_el.itertext()).strip() if t_el is not None else ""
            abstract = " ".join("".join(el.itertext()).strip() for el in art.findall(".//AbstractText")).strip()
            if title:
                out.append(PaperSummary(
                    pmid, title, abstract,
                    (art.findtext(".//Journal/Title") or "").strip(),
                    (art.findtext(".//PubDate/Year") or "").strip(),
                ))
        return out


@dataclass
class CandidateHypothesis:
    hyp_id: str
    mechanism: str
    visual_fit: float = 0.75        # congruence with VLM exemplar morphology & tail distribution [0, 1]
    perturbation_score: float = 0.75  # dose/concentration monotonicity, kinetics, genotype specificity [0, 1]
    literature_balance: float = 0.75  # net supporting vs contradicting literature support [0, 1]
    elo_rating: float = 1200.0
    composite_rank_score: float = 0.0
    follow_up_experiment: str = ""


class ExperimentConditionedEloTournament:
    """Ranks candidate hypotheses via pairwise debates coupled with experimental consistency priors."""

    def __init__(self, k_factor: float = 32.0, prior_scale: float = 120.0):
        self.k_factor = float(k_factor)
        self.prior_scale = float(prior_scale)

    def experimental_consistency_score(self, h: CandidateHypothesis) -> float:
        return 0.40 * h.visual_fit + 0.35 * h.perturbation_score + 0.25 * h.literature_balance

    def seed_initial_elo(self, hypotheses: Sequence[CandidateHypothesis]) -> None:
        for h in hypotheses:
            ec = self.experimental_consistency_score(h)
            h.elo_rating = 1200.0 + self.prior_scale * (ec - 0.5)

    def update_match(self, h_a: CandidateHypothesis, h_b: CandidateHypothesis, outcome_a: float) -> None:
        """Update Elo ratings after pairwise comparison (`outcome_a` in {1.0, 0.5, 0.0} or [0, 1])."""
        expected_a = 1.0 / (1.0 + 10.0 ** ((h_b.elo_rating - h_a.elo_rating) / 400.0))
        expected_b = 1.0 - expected_a
        outcome_b = 1.0 - outcome_a
        h_a.elo_rating += self.k_factor * (outcome_a - expected_a)
        h_b.elo_rating += self.k_factor * (outcome_b - expected_b)

    def run_tournament(
        self,
        hypotheses: List[CandidateHypothesis],
        pairwise_winners: Optional[Sequence[Tuple[str, str, float]]] = None,
    ) -> List[CandidateHypothesis]:
        if not hypotheses:
            return []
        self.seed_initial_elo(hypotheses)
        by_id = {h.hyp_id: h for h in hypotheses}

        if pairwise_winners:
            for id_a, id_b, out_a in pairwise_winners:
                if id_a in by_id and id_b in by_id:
                    self.update_match(by_id[id_a], by_id[id_b], float(out_a))
        else:
            # Deterministic round-robin anchored on experimental consistency when LLM match matrix omitted
            for i in range(len(hypotheses)):
                for j in range(i + 1, len(hypotheses)):
                    sa = self.experimental_consistency_score(hypotheses[i])
                    sb = self.experimental_consistency_score(hypotheses[j])
                    outcome_a = 1.0 if sa > sb + 0.03 else (0.0 if sb > sa + 0.03 else 0.5)
                    self.update_match(hypotheses[i], hypotheses[j], outcome_a)

        for h in hypotheses:
            h.composite_rank_score = round(h.elo_rating, 1)
        return sorted(hypotheses, key=lambda item: item.elo_rating, reverse=True)


class CoScientistAgent:
    """Multimodal VLM + two-stage literature + experiment-conditioned Elo hypothesis engine."""

    def __init__(
        self,
        llm_caller: Callable[..., str],
        summarizer: Optional[DistributionSummarizer] = None,
        literature_client: Optional[LiteratureSearchClient] = None,
        tournament: Optional[ExperimentConditionedEloTournament] = None,
    ):
        self.llm_caller = llm_caller
        self.summarizer = summarizer or DistributionSummarizer()
        self.literature = literature_client or LiteratureSearchClient()
        self.tournament = tournament or ExperimentConditionedEloTournament()

    def _call_vlm(self, prompt: str, sys_msg: str, image_paths: Optional[Sequence[str]] = None) -> str:
        try:
            return self.llm_caller(prompt, sys_msg, image_paths=image_paths)
        except TypeError:
            return self.llm_caller(prompt, sys_msg)

    @staticmethod
    def extract_keywords(metadata: str) -> List[str]:
        stop = {
            "the", "and", "with", "for", "from", "cell", "cells", "condition", "first",
            "second", "channel", "focus", "studying", "used", "treated", "structure",
            "intensity", "number", "ratio", "data",
        }
        out: List[str] = []
        for w in re.findall(r"[A-Za-z0-9_-]{3,}", metadata or ""):
            if w.lower() not in stop and w not in out:
                out.append(w)
        return out[:10]

    def analyze_and_hypothesize(
        self,
        user_metadata: str,
        data_summary: Dict[str, Any],
        enable_literature: bool = True,
    ) -> Dict[str, Any]:
        quant_text = self.summarizer.format_for_prompt(data_summary)
        exemplar_imgs = data_summary.get("exemplar_images") or []
        keywords = self.extract_keywords(user_metadata)
        broad_queries = (
            [" ".join(keywords[:5]), " ".join(keywords[:3] + ["lysosome", "mechanism"])]
            if keywords else ["lysosome autophagy microscopy"]
        )

        stage1_papers = self.literature.search(broad_queries, keywords, top_k=8) if enable_literature else []
        lit1_text = self._format_papers(stage1_papers, "Stage 1: Broad Literature Search")

        sys_msg = (
            "You are the Micro-Copilot Multimodal Co-Scientist. Jointly inspect representative "
            "cell images, distribution profiles, perturbation dose/genotype responses, and "
            "scientific literature to generate and tournament-rank testable mechanistic hypotheses."
        )

        stage1_prompt = f"""# Experimental Metadata
{user_metadata}

{quant_text}

{lit1_text}

Inspect any attached representative cell images alongside the distribution summary and Stage-1 literature:
1. Propose 3 distinct candidate mechanistic hypotheses (`H1`, `H2`, `H3`).
2. Provide 2 focused PubMed search queries on a line starting with `FOCUSED_QUERIES:` (separated by `;`) to retrieve supporting and potentially contradicting mechanistic studies."""

        initial_output = self._call_vlm(stage1_prompt, sys_msg, image_paths=exemplar_imgs)
        focused_queries = self._parse_focused_queries(initial_output, fallback_keywords=keywords)

        stage2_papers = (
            self.literature.search(focused_queries, keywords + ["pathway", "regulation"], top_k=6)
            if enable_literature else []
        )
        lit2_text = self._format_papers(stage2_papers, "Stage 2: Focused Supporting & Contradicting Evidence")

        stage2_prompt = f"""# Experimental Metadata
{user_metadata}

{quant_text}

# Candidate Hypotheses (H1, H2, H3)
{initial_output}

{lit2_text}

Conduct a pairwise tournament debate and self-reflection across H1, H2, and H3:
1. Score each hypothesis on (a) visual & subpopulation tail congruence with the images/distributions, (b) quantitative perturbation consistency (dose dependence, time-course kinetics, and wild-type vs. knockout specificity), and (c) net supporting vs. contradicting literature evidence.
2. Perform pairwise comparisons (H1 vs H2, H2 vs H3, H1 vs H3) to determine the top-ranked Elo hypothesis and rule out inconsistent mechanisms.
3. Include a ```json``` block with `"hypotheses": [{{"id": "H1", "mechanism": "...", "visual_fit": 0.0-1.0, "perturbation_score": 0.0-1.0, "literature_balance": 0.0-1.0, "follow_up": "..."}}]` and `"matches": [["H1", "H2", 1.0], ["H2", "H3", 1.0], ["H1", "H3", 1.0]]` (1.0 if first wins, 0.5 tie, 0.0 if second wins), followed by the refined biological conclusion, top-ranked mechanistic hypothesis, concrete follow-up experiment, and a single concise synthesis paragraph within 150 words."""

        raw_stage2 = self._call_vlm(stage2_prompt, sys_msg, image_paths=exemplar_imgs)
        candidates, matches, clean_response = self._extract_tournament_payload(initial_output, raw_stage2)
        ranked = self.tournament.run_tournament(candidates, pairwise_winners=matches or None)

        return {
            "final_response": clean_response,
            "initial_hypothesis": initial_output,
            "elo_ranking": [asdict(h) for h in ranked],
            "top_hypothesis": asdict(ranked[0]) if ranked else None,
            "exemplar_images_used": len(exemplar_imgs),
            "stage1_papers_count": len(stage1_papers),
            "stage2_papers_count": len(stage2_papers),
        }

    @staticmethod
    def _extract_tournament_payload(
        stage1_text: str,
        stage2_text: str,
    ) -> Tuple[List[CandidateHypothesis], List[Tuple[str, str, float]], str]:
        candidates: List[CandidateHypothesis] = []
        matches: List[Tuple[str, str, float]] = []
        clean_text = stage2_text or ""

        m_json = re.search(r"```json\s*(\{.*?\})\s*```", clean_text, re.DOTALL | re.IGNORECASE)
        if m_json:
            try:
                payload = json.loads(m_json.group(1))
                for item in payload.get("hypotheses") or []:
                    hid = str(item.get("id") or f"H{len(candidates) + 1}").strip()
                    candidates.append(
                        CandidateHypothesis(
                            hyp_id=hid,
                            mechanism=str(item.get("mechanism") or hid).strip(),
                            visual_fit=max(0.0, min(1.0, float(item.get("visual_fit", 0.75)))),
                            perturbation_score=max(0.0, min(1.0, float(item.get("perturbation_score", 0.75)))),
                            literature_balance=max(0.0, min(1.0, float(item.get("literature_balance", 0.75)))),
                            follow_up_experiment=str(item.get("follow_up") or "").strip(),
                        )
                    )
                for pair in payload.get("matches") or []:
                    if isinstance(pair, (list, tuple)) and len(pair) == 3:
                        matches.append((str(pair[0]), str(pair[1]), max(0.0, min(1.0, float(pair[2])))))
                stripped = (clean_text[: m_json.start()] + clean_text[m_json.end() :]).strip()
                if stripped:
                    clean_text = stripped
            except Exception:
                candidates.clear()
                matches.clear()

        if not candidates:
            for m in re.finditer(r"\b(H[1-5])\s*:\s*([^\n]+)", stage1_text or ""):
                hid, desc = m.group(1), m.group(2).strip()
                mentioned_win = hid.lower() in (stage2_text or "").lower()
                score = 0.85 if mentioned_win else 0.60
                candidates.append(
                    CandidateHypothesis(
                        hyp_id=hid,
                        mechanism=desc,
                        visual_fit=score,
                        perturbation_score=score,
                        literature_balance=score,
                    )
                )
        return candidates, matches, clean_text

    @staticmethod
    def _parse_focused_queries(text: str, fallback_keywords: Sequence[str]) -> List[str]:
        for line in (text or "").splitlines():
            if "FOCUSED_QUERIES:" in line:
                qs = [q.strip(" -*`\"") for q in line.split("FOCUSED_QUERIES:", 1)[1].split(";") if q.strip()]
                if qs:
                    return qs[:3]
        if fallback_keywords:
            return [" ".join(list(fallback_keywords[:4]) + ["knockout", "pathway"])]
        return ["lysosome organelle regulation pathway"]

    @staticmethod
    def _format_papers(papers: Sequence[PaperSummary], heading: str) -> str:
        if not papers:
            return f"## {heading}\n- No external abstracts retrieved (offline mode; rely on experimental measurements and established biology)."
        lines = [f"## {heading}"]
        for idx, p in enumerate(papers, 1):
            short_abs = (p.abstract[:400] + "...") if len(p.abstract) > 400 else p.abstract
            lines.append(f"{idx}. **{p.title}** ({p.journal}, {p.year}; PMID:{p.pmid})\n   Abstract: {short_abs}")
        return "\n".join(lines)
