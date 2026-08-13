#!/usr/bin/env python3
"""Shared evaluation corpus for the estimator audit.

Stratified abstracts, PubMed + arXiv, 2010-2025, resumable per (source, year)
cell. Each cell writes data/corpus/{source}_{year}.jsonl with one record per
abstract: {id, year, source, field, title, abstract}.

Rate limits: NCBI E-utilities 3 req/s without a key (set NCBI_API_KEY for 10/s),
arXiv API 1 req / 3 s. The fetch is network-bound and safe to interrupt; rerun
resumes at the first incomplete cell.

Usage:
  python3 fetch_corpus.py                 # full run, all cells
  python3 fetch_corpus.py --per-cell 500  # smaller corpus
  python3 fetch_corpus.py --smoke         # 4 cells x 50 docs, plumbing proof
"""
import argparse, json, os, re, time, urllib.parse, urllib.request
from pathlib import Path
from xml.etree import ElementTree as ET

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "corpus"
YEARS = list(range(2010, 2026))
PER_CELL_DEFAULT = 2000

# One broad biomedical query and one CS/quantitative query keep the field
# strata honest without trying to census either literature.
PUBMED_QUERY = "hasabstract[text] AND journal article[pt]"
ARXIV_CATS = ["cs.LG", "cs.CL"]

UA = {"User-Agent": "estimator-audit/0.1 (research; contact via repo)"}


def http(url, tries=4, wait=3.0) -> bytes:
    err = None
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                return r.read()
        except Exception as e:
            err = e
            time.sleep(wait * (k + 1))
    raise RuntimeError(f"fetch failed after {tries} tries: {url}") from err


def pubmed_cell(year, n, api_key=""):
    """Yield up to n PubMed abstracts for one year."""
    key = f"&api_key={api_key}" if api_key else ""
    delay = 0.11 if api_key else 0.35
    term = urllib.parse.quote(f"{PUBMED_QUERY} AND {year}[dp]")
    got, retstart = 0, 0
    while got < n:
        batch = min(200, n - got)
        u = (f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?db=pubmed"
             f"&term={term}&retmax={batch}&retstart={retstart}&sort=date{key}")
        ids = re.findall(r"<Id>(\d+)</Id>", http(u).decode())
        if not ids:
            return
        time.sleep(delay)
        uf = (f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pubmed"
              f"&id={','.join(ids)}&rettype=abstract&retmode=xml{key}")
        root = ET.fromstring(http(uf))
        for art in root.iter("PubmedArticle"):
            pmid = art.findtext(".//PMID") or ""
            tnode = art.find(".//ArticleTitle")
            title = "".join(tnode.itertext()) if tnode is not None else ""
            abst = " ".join(" ".join(t.itertext()) for t in art.findall(".//AbstractText"))
            if len(abst.split()) < 50:
                continue
            yield {"id": f"pmid:{pmid}", "year": year, "source": "pubmed",
                   "field": "biomed", "title": title, "abstract": abst}
            got += 1
            if got >= n:
                return
        retstart += batch
        time.sleep(delay)


def arxiv_cell(year, n):
    """Yield up to n arXiv abstracts for one year across ARXIV_CATS."""
    per_cat = max(1, n // len(ARXIV_CATS))
    for cat in ARXIV_CATS:
        got, start = 0, 0
        q = urllib.parse.quote(f"cat:{cat} AND submittedDate:[{year}01010000 TO {year}12312359]")
        while got < per_cat:
            batch = min(100, per_cat - got)
            u = (f"https://export.arxiv.org/api/query?search_query={q}"
                 f"&start={start}&max_results={batch}&sortBy=submittedDate&sortOrder=ascending")
            txt = http(u).decode()
            entries = re.findall(r"<entry>(.*?)</entry>", txt, re.S)
            if not entries:
                break
            for e in entries:
                aid = re.search(r"<id>http[^<]*/abs/([^<]+)</id>", e)
                ti = re.search(r"<title>(.*?)</title>", e, re.S)
                ab = re.search(r"<summary>(.*?)</summary>", e, re.S)
                if not (aid and ab) or len(ab.group(1).split()) < 50:
                    continue
                yield {"id": f"arxiv:{aid.group(1)}", "year": year, "source": "arxiv",
                       "field": cat, "title": (ti.group(1) if ti else "").strip(),
                       "abstract": ab.group(1).strip()}
                got += 1
                if got >= per_cat:
                    break
            start += batch
            time.sleep(3.1)


def run(per_cell, smoke=False):
    OUT.mkdir(parents=True, exist_ok=True)
    api_key = os.environ.get("NCBI_API_KEY", "")
    years = YEARS[:2] + YEARS[-2:] if smoke else YEARS
    n = 50 if smoke else per_cell
    cells = [("pubmed", y) for y in years] + [("arxiv", y) for y in years]
    for source, year in cells:
        f = OUT / f"{source}_{year}.jsonl"
        done = f.with_suffix(".done")
        if done.exists():
            print(f"[skip] {f.name}")
            continue
        print(f"[cell] {source} {year} target={n}", flush=True)
        gen = pubmed_cell(year, n, api_key) if source == "pubmed" else arxiv_cell(year, n)
        count = 0
        with open(f, "w") as fh:
            for rec in gen:
                fh.write(json.dumps(rec) + "\n")
                count += 1
        done.write_text(str(count))
        print(f"[done] {f.name} n={count}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-cell", type=int, default=PER_CELL_DEFAULT)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    run(a.per_cell, a.smoke)
