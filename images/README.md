# Real-image validation inputs

**This directory intentionally contains no images yet.**

`python/validate_images.py` needs exactly 10 images placed here plus a
`SOURCES.csv` with header `filename,source_url,author,license` and one row per
image. Every row must have all four fields filled in; the script refuses to run
otherwise. Only use images you have the right to use (own photos, public domain,
or a licence that permits redistribution, e.g. CC0 / CC BY with attribution
recorded). Do not copy personal or unlicensed files here if the repo will be shared.

Suggested reproducible acquisition: pick 10 CC0 / public-domain files from
Wikimedia Commons (one per distinct ImageNet-like subject), download them by
explicit URL, and record each URL, author and licence in `SOURCES.csv`.
If you do not want to commit the images, add them to `.gitignore` and keep
`SOURCES.csv` (the manifest stores a SHA-256 of every file for verification).
