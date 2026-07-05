# LakeQA

LakeQA is a batch-first pipeline for the iSE Challenge 2026 sample data lake. It
indexes files, retrieves a small candidate set, uses
deterministic tools where possible, and writes a strictly validated submission.
Each indexed file gets a deterministic retrieval summary assembled from
representative content at the beginning, middle, and end of the file. The summary
is searchable through FTS and leads the file-level embedding input, avoiding the
previous bias toward only the first rows or characters.

## Quick start

```powershell
py scripts/run_all.py
```

Or run each stage manually:

```powershell
py -m lakeqa ingest --lake Data-Lake --workdir .lakeqa --config lakeqa/config.yaml
py -m lakeqa answer --questions "0.Sample_Data - Sample Data.csv" --lake Data-Lake --workdir .lakeqa --config lakeqa/config.yaml
# The answer command prints the generated results/<datetime>/submission.csv path.
py -m lakeqa validate --questions "0.Sample_Data - Sample Data.csv" --lake Data-Lake --submission "results/<datetime>/submission.csv"
py -m lakeqa evaluate --questions "0.Sample_Data - Sample Data.csv" --submission "results/<datetime>/submission.csv"
```

The configured local services are Qwen3.6 text on port 8010, Qwen3 embeddings
on port 8001, and Chandra OCR on port 4953. Port 8002 is Grafana monitoring.
No speech model was detected. No API key is required by default.
LibreOffice and Tesseract are optional; `ingest` reports missing capabilities.
Install the package dependencies with `py -m pip install -e .`. PyMuPDF is used
only when a shortlisted PDF page needs visual rendering; LibreOffice is used
to convert legacy PowerPoint files to PDF during ingestion so their text can be
indexed. If PDF conversion or extraction fails, LakeQA falls back to PPTX.

Workbook indexing keeps the configured leading-row preview and additionally
samples up to 24 rows across the remainder of every sheet. CSV, text, PDF, and
other multi-unit formats build their retrieval summaries from evenly distributed
units and representative spans within those units. Retrieval summaries remain
extractive; only the optional vision-OCR fallback makes model calls during ingestion.

Image ingestion records dimensions, format, and a perceptual hash, then indexes
OCR text as a normal searchable unit. With `indexing.local_ocr: true`, LakeQA
uses Tesseract when it is installed. With `indexing.vision_ocr: true`, it falls
back to the configured vision model when local OCR is unavailable or returns no
text. Vision OCR is therefore opt-in, may make one request per changed image,
and is cached in the incremental catalog; unchanged images are not sent again.
Both lexical retrieval and file-level embeddings include the stored OCR text.
Very tall images are split into readable vertical tiles before vision OCR so
small text is not destroyed by whole-image thumbnailing. Lookup questions use
stored OCR directly; visual classification still inspects the original image.

Before final synthesis, LakeQA performs a second retrieval stage inside the
planner-selected files. Large units are split into paragraphs and overlapping
snippets, scored against the question with rarity-aware lexical weights, and
weak snippets are discarded. Up to 12 snippets per file may survive so list and
maximum/comparison questions retain all relevant records. The surviving snippets
are then globally ranked and packed into `retrieval.max_context_chars`; a file is
not forced to contribute when none of its snippets clears the relevance threshold.
If no snippet has lexical overlap, LakeQA falls back to the original file context.

The inference path reads only question IDs and question text. Ground-truth and
source-label columns are read exclusively by the `evaluate` command.

Every `answer` invocation writes a full, validated submission. If a question is
unresolved, its row uses `Not enough data to answer.` with empty evidence while
successful answers remain unchanged. The JSON run report lists these rows in
`fallback_ids`, preserves their errors, and sets `submission_complete` to false.
Fallback rows are not checkpointed, so a later run can retry them.

## Modules

- `lakeqa/indexing`: incremental manifest and format-specific extraction.
- `lakeqa/retrieval`: lexical retrieval, candidate ranking, and file groups.
- `lakeqa/solver`: deterministic tools, model planning, and multimodal calls.
- `lakeqa/answer`: orchestration, output formatting, and strict validation.

`lakeqa/config.yaml` is the only place model IDs are selected. Leaving the embedding
model blank disables vector retrieval; leaving vision/audio blank disables only
those routes. Every successful model response is content-addressed under the
work directory and reused across questions and resumed runs.
