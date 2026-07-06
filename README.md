# LakeQA

Generic multimodal question answering over a local data lake.

## Pipeline

1. **Index**: scan files, detect modality (`document`, `table`, `image`, `audio`), extract document/table text, and write `.lakeqa/index/catalog.jsonl`.
2. **Retrieve**: normalize the question, combine filename/folder/quoted-group matches with TF-IDF and modality hints, then return evidence candidates.
3. **Solve**: try deterministic SQL/table logic first, then image/VLM or document-context LLM fallback.
4. **Output**: write validated `submission.csv` with `id, answer, evidences`.

Progress bars are printed for indexing and answering stages.
Questions are answered concurrently; `concurrency` in `lakeqa/config.yaml` defaults to `5`.

## Run

```powershell
py -m lakeqa ingest --lake Data-Lake --workdir .lakeqa --config lakeqa\config.yaml
py -m lakeqa answer --questions "0.Sample_Data - Sample Data.csv" --lake Data-Lake --workdir .lakeqa --config lakeqa\config.yaml --output results\20260706-rewrite\submission.csv
py -m lakeqa validate --questions "0.Sample_Data - Sample Data.csv" --lake Data-Lake --submission results\20260706-rewrite\submission.csv
```

Current sample split: EM `4/8`, LLM-as-judge `4/7`, combined `8/15`.
