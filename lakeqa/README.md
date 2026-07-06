# LakeQA package

Implementation lives in focused modules:

- `indexing/`: modality detection, document extraction, table previews, catalog persistence
- `retrieval/`: candidate search/ranking
- `solvers/`: deterministic table/SQL, image, and document-context solving
- `pipeline.py`: end-to-end batch orchestration
