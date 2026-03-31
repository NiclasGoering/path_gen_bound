# Separate Repo Plan

Use `scripts/export_paper_repo.py` to create a clean export directory that contains:

- Source code and config files for the experiments
- Derived paper artefacts such as `pdf`, `json`, `npz`, `tex`, and small helper outputs
- A manifest of anything skipped because it was raw data, a checkpoint, an archive, or simply too large

Recommended flow:

1. Create a fresh destination directory outside this repo.
2. Run `python scripts/export_paper_repo.py ../path_gen_bound_release`.
3. Inspect `../path_gen_bound_release/EXPORT_MANIFEST.json`.
4. Put any genuinely necessary large files into Git LFS or attach them to a GitHub release instead of normal git history.
5. Initialize the new repo from the exported directory and write a proper top-level `README.md`.

Default exclusions are aimed at the current tree:

- `data/`
- `bound/data/`
- `checkpoints/`
- `imagenet_cert_out/embeddings/`
- archives such as `.tar`, `.gz`, `.zip`
- model weights such as `.pt`
- any file larger than `100 MB`

That gives you the fastest safe split: the new repo stays publishable, and the skipped pieces are explicit instead of being silently lost.
