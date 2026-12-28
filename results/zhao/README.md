The left eye against the eye map of Zhao et al. 2025 (https://doi.org/10.1038/s41586-025-09276-5). They followed the Mi1 of one optic lobe of this same brain (FAFB; "right" for them, `left` in FlyWire) and gave each medulla column the direction of an ommatidium, measured by microtomography in another fly. The other lobe is not in their map.

1. In an empty folder outside the repository, download `data/` from https://github.com/reiserlab/eyemap_T4 (GPL 3, not copied here) and, inside a subfolder `repo` that holds it, run `Rscript --vanilla export.R`: it writes the tables one folder up.
2. From `connectome`: `PYTHONPATH=. .venv/bin/python results/zhao/match.py <folder>` pairs their Mi1 with those of FlyWire; then `results/zhao/compare.py <folder>` compares the places.
