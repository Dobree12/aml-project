"""Build the extended knowledge base.

Two sources, both written to ``knowledge/ingested_corpus.jsonl`` (git-ignored, because it contains
third-party text):

1. local documents - guideline PDFs and articles you downloaded into a folder::

       python -m mosaic.rag.ingest folder path/to/sources --manifest path/to/manifest.json

   ``manifest.json`` maps file names to their bibliography keys, e.g.
   ``{"fleischner2017.pdf": {"source": "macmahon2017fleischner", "url": "https://doi.org/..."}}``.

2. PubMed abstracts through the NCBI E-utilities API::

       python -m mosaic.rag.ingest pubmed "lung nodule deep learning malignancy" --max 50

   NCBI asks API users to identify themselves; set the NCBI_EMAIL environment variable to your own
   address (and NCBI_API_KEY if you have one). Keep below 3 requests per second without a key.
"""
from __future__ import annotations

import argparse
import json
import os
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

from ..contracts import Evidence
from .corpus import EXTRA_CORPUS, ingest_folder, save_jsonl

EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"


def _get(endpoint: str, params: dict) -> bytes:
    params = {**params, "tool": "mosaic-of-evidence"}
    if os.environ.get("NCBI_EMAIL"):
        params["email"] = os.environ["NCBI_EMAIL"]
    if os.environ.get("NCBI_API_KEY"):
        params["api_key"] = os.environ["NCBI_API_KEY"]
    url = EUTILS + endpoint + "?" + urllib.parse.urlencode(params)
    with urllib.request.urlopen(url, timeout=30) as resp:
        return resp.read()


def pubmed_search(query: str, max_results: int = 50) -> list[str]:
    data = json.loads(_get("esearch.fcgi", {"db": "pubmed", "term": query, "retmax": max_results,
                                            "retmode": "json", "sort": "relevance"}))
    return data["esearchresult"]["idlist"]


def pubmed_abstracts(pmids: list[str]) -> list[Evidence]:
    passages = []
    for start in range(0, len(pmids), 100):
        root = ET.fromstring(_get("efetch.fcgi", {"db": "pubmed", "id": ",".join(pmids[start:start + 100]),
                                                  "rettype": "abstract", "retmode": "xml"}))
        for art in root.iter("PubmedArticle"):
            pmid = art.findtext(".//PMID", default="")
            title = "".join(art.find(".//ArticleTitle").itertext()) if art.find(".//ArticleTitle") is not None else ""
            parts = []
            for node in art.iter("AbstractText"):
                label = node.get("Label")
                text = "".join(node.itertext()).strip()
                parts.append(f"{label}: {text}" if label else text)
            if pmid and parts:
                year = art.findtext(".//PubDate/Year", default="")
                passages.append(Evidence(id=f"pmid{pmid}#abstract", source=f"pmid{pmid}",
                                         title=f"{title} ({year})" if year else title, text=" ".join(parts),
                                         url=f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"))
        time.sleep(0.4)
    return passages


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("folder", help="chunk local PDF/TXT/MD documents")
    f.add_argument("path")
    f.add_argument("--manifest", default=None)
    f.add_argument("--max-words", type=int, default=160)
    p = sub.add_parser("pubmed", help="download PubMed abstracts for a query (appends)")
    p.add_argument("query")
    p.add_argument("--max", type=int, default=50)
    args = parser.parse_args(argv)

    if args.cmd == "folder":
        manifest = json.load(open(args.manifest, encoding="utf-8")) if args.manifest else None
        n = ingest_folder(args.path, manifest=manifest, max_words=args.max_words)
        print(f"Wrote {n} passages to {EXTRA_CORPUS}")
    else:
        pmids = pubmed_search(args.query, args.max)
        passages = pubmed_abstracts(pmids)
        n = save_jsonl(passages, EXTRA_CORPUS, append=True)
        print(f"Appended {n} abstracts ({len(pmids)} PMIDs found) to {EXTRA_CORPUS}")


if __name__ == "__main__":
    main()
