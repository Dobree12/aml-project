# Mosaic of Evidence: the application

Multi-agent decision support for a lung nodule on CT. Five agents turn one nodule patch into a **draft** report
that a radiologist accepts, edits or rejects:

| Agent | Input | Output |
|---|---|---|
| Image analysis | 64³ CT patch, malignancy model, model cards | P(malignant), uncertainty, semantic attributes, Grad-CAM; whether the model may be used |
| Biomarker (virtual biopsy) | patch, multi-task model, model cards | subtype and EGFR / KRAS / ALK, **only for heads that pass the reliability policy** (the others abstain) |
| Literature retrieval | findings | guideline passages (Fleischner 2017, Lung-RADS v2022, molecular testing guidelines, ...) |
| Clinical reasoning | findings + passages | risk band, recommendations, each citing passages (rule-based, or Claude with a search tool) |
| Report | everything above | draft report: citation guard, provenance, caveats, disclaimer |

The orchestrator runs the agents in a fixed order, logs every step to a trace and saves the draft; nothing is final
until a reviewer records a decision. The system is a research prototype, not a medical device.

## Layout

```
app/
  mosaic/                 the package
    contracts.py          interfaces between imaging, retrieval and reasoning
    agents.py, orchestrator.py, report.py, cli.py
    model_cards.py/.json  validated performance of every head + the reliability policy
    imaging/              networks, training (cross-validation), adapters for the app, Grad-CAM
    rag/                  BM25 / dense / hybrid retrieval, corpus ingestion, retrieval evaluation
    reasoning/            rule-based reasoner, Claude reasoner
    knowledge/            seed corpus (team-written paraphrases of the guidelines) and labelled queries
  tests/                  unit tests (no API calls, imaging tests on a tiny synthetic dataset)
  data/                   case metadata and nodule size / box from the readers' contours (the CT patches are on Google Drive)
  AML_S2.ipynb            data preparation (Stage 2; also the corrected NSCLC extraction)
  Final_AML_S2_EDA_baseline.ipynb   Stage 2 experiments
  AML_S3_imaging.ipynb    Stage 3 imaging experiments (Colab, GPU)
```

## Quick start (no GPU, no data, no API key)

The agents, the retrieval and the rule-based reasoner use only the Python standard library (3.10+):

```
cd app
python -m mosaic cases                       # cases in data/master_metadata.csv
python -m mosaic run LIDC-IDRI-0001_nodule0 --context incidental --risk high
python -m mosaic review runs/LIDC-IDRI-0001_nodule0/<run_id> --decision accepted --reviewer "Dr. X"
python -m mosaic batch --n 40                # behaviour over 40 cases -> ../mosaic_s3_output/results_s3/
python -m mosaic.rag.evaluate --k 1 3 5      # retrieval metrics on the labelled queries
python -m unittest discover -s tests
```

For LIDC-IDRI cases the nodule diameter comes from the readers' contours (`data/lidc_nodule_geometry.csv`, made with
`python -m mosaic.imaging.geometry`) and the report says so; `--diameter-mm` overrides it, and a new scan needs it.

Without imaging results the app runs in **demo mode**: the malignancy "model" is a logistic score over the
radiologists' own attributes (not an image model) and the report says so on every page.

## With the trained models

1. Train on Colab with `AML_S3_imaging.ipynb`. It writes `predictions_s3.csv` (out-of-fold predictions for every
   case) and `model_cards.json` (cross-validated performance). Copy them to `app/data/predictions_s3.csv` and
   `app/mosaic/model_cards.json`. By default a LIDC nodule with a median rating of 3 counts as malignant
   (`LABEL_RULE = "pessimistic"`, outputs in `Mosaic_S3_outputs_pessimistic`); `"exclude3"` reproduces the Stage 2
   labels in `Mosaic_S3_outputs`. The notebook also compares single-task and multi-task versions of the same ResNet-10,
   MLP / multi-scale heads, a cross-stitch network and MedicalNet pre-training; one of them can also be run alone,
   e.g. `python -m mosaic.imaging.train --arch "ResNet-10 3D" --multitask --tasks attr --data-dir <patches>`.
   With the `results_s3` folders of both label rules,
   `python -m mosaic.imaging.label_check --pessimistic <dir> --stage2 <dir>` compares the two runs on the nodules
   whose label does not depend on the rule (the results of both runs are in `mosaic_s3_output/`).
2. `python -m mosaic run <case> --predictions data/predictions_s3.csv`. With the shipped Stage 3 cards (pessimistic
   labels) no head reaches the reliability policy, so the agents give the "indeterminate" risk band and the guideline
   recommendations; this is the intended behaviour for an unvalidated model.

Or run the networks locally (needs `torch`, `monai` and the patch files; set `MOSAIC_DATA_DIR` to the folder with
`LIDC_patches/` and `NSCLC_patches*/`):

```
python -m mosaic run <case> --weights <model>.pt --multitask-weights <multitask model>.pt
```

Both Stage 2 `state_dict` files and Stage 3 cross-validation checkpoints (fold ensemble) are accepted.

The agents use a prediction head only if its card passes the policy in `mosaic/model_cards.py`: AUC heads need at
least 10 positive test cases, a 95% CI above 0.5 and AUC ≥ 0.70; the subtype head needs balanced accuracy ≥ 0.60
on at least 30 cases. With the Stage 2 numbers every biomarker head abstains.

## Claude as the reasoner

`--reasoner claude` lets Claude (`claude-opus-5-5`) write the assessment. It can call one tool, `search_evidence`,
must answer in a fixed JSON schema, and every recommendation must cite retrieved passages; uncited or wrongly cited
recommendations are removed by the report's citation guard. If the call fails or is refused, the rule-based
reasoner takes over and the trace records why.

```
pip install anthropic
ant auth login            # or set ANTHROPIC_API_KEY
python -m mosaic run LIDC-IDRI-0001_nodule0 --diameter-mm 9 --reasoner claude
```

Each run is a billed API call. `MOSAIC_MODEL` and `MOSAIC_EFFORT` override the model and the effort level.

## Retrieval corpus

`knowledge/seed_corpus.jsonl` holds short passages written by the team that paraphrase the guidelines, each with its
BibTeX key. More documents can be added with `python -m mosaic.rag.ingest folder <pdf/txt/md folder>` or
`python -m mosaic.rag.ingest pubmed "<query>"` (set `NCBI_EMAIL`); ingested text stays local (`.gitignore`) because
of copyright. `--retriever dense|hybrid` and `python -m mosaic.rag.evaluate --dense` need `sentence-transformers`.

## Installing the optional parts

```
pip install -r requirements.txt
```

## Who did what

Imaging models and experiments: Lazar Bianca. Knowledge base and retrieval: Tripon Briana. Agents, orchestration and
the application: Paloti Dobre.
