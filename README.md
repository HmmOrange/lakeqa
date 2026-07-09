# LakeQA

Generic multimodal question answering over a local data lake.

## Pipeline

1. **Index**: scan files, detect modality (`document`, `table`, `image`, `audio`), extract document/table text, and write `.lakeqa/index/catalog.jsonl`.
2. **Retrieve**: normalize the question, rank likely source files from filenames, folders, summaries, and metadata, combine that source signal with quoted-group matches, TF-IDF, embeddings, and modality hints, then return evidence candidates.
3. **Judge support**: review the top evidence before committing to an answer. Unsupported candidates trigger a refined retrieval query; unsupported final answers become `Not enough data to answer.`.
4. **Computed support**: accept computed drafts only when a narrow solver can recompute the same answer from explicitly scoped evidence, such as a quoted image folder or named table file.
5. **Solve**: draft an answer only from bounded evidence, verify it with support, then apply required formatting such as counts, numeric values, option letters, filenames, or uppercase names.
6. **Output**: write validated `submission.csv` with `id, answer, evidences`.

Progress bars are printed for indexing and answering stages.
Questions are answered concurrently; `concurrency` in `lakeqa/config.yaml` defaults to `5`.

## Answering Modes

`lakeqa/config.yaml` defaults to evidence-grounded iterative answering:

```yaml
answering:
  mode: iterative
  require_support: true
  max_retrieval_attempts: 3
  initial_top_k: 24
  judge_top_k: 8
  final_top_k: 8
```

The iterative mode follows `retrieve -> draft -> judge support -> computed-support check -> retry or answer`.
It prefers abstention over unsupported answers, records support decisions in the run details, and only trusts computed answers when the evidence scope is explicit.

For comparison, set `answering.mode` to `dag` to use the decomposed-question path, or `direct` to use one retrieval-and-solve pass.

## What To Improve Next

The evidence-grounded loop intentionally makes unsupported answers harder to emit.
If scores drop while abstentions increase, inspect the trace first: the next bottleneck is usually retrieval/source discovery, not answer generation.

Recommended next work:

1. Strengthen reranking so answer-bearing evidence beats broadly related text.
2. Improve source discovery further by learning from failed `retry_query` traces and recurring missing-information patterns.
3. Keep support judging strict; loosen retrieval before loosening the proof gate.
4. Use computed support for narrow, explicitly scoped calculations only; do not turn broad table/image shortcuts into global answer overrides.
5. Use `answering.mode: dag` only for comparison or genuinely multi-hop questions.
6. Track unsupported answers by reviewing each attempt's `support.missing_information` and `retry_query` fields in the answer details.

## Run

```powershell
py -m lakeqa ingest --lake Data-Lake --workdir .lakeqa --config lakeqa\config.yaml
py -m lakeqa answer --questions "0.Sample_Data - Sample Data.csv" --lake Data-Lake --workdir .lakeqa --config lakeqa\config.yaml --output results\20260706-rewrite\submission.csv
py -m lakeqa validate --questions "0.Sample_Data - Sample Data.csv" --lake Data-Lake --submission results\20260706-rewrite\submission.csv
py -m lakeqa evaluate --questions "0.Sample_Data - Sample Data.csv" --submission results\20260706-rewrite\submission.csv
```

Compare two runs before keeping a change:

```powershell
.\.venv\Scripts\python.exe scripts\compare_runs.py results\baseline-run results\candidate-run
```

Keep changes that improve wins without introducing losses, and inspect evidence changes when answer churn is high.
