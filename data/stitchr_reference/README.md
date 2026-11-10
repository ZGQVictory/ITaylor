# HUMAN stitchr reference

Downloaded from IMGT/GENE-DB with the installed IMGTgeneDL 0.6.1:

```bash
conda activate pmhc-III
cd data/stitchr_reference
IMGTgeneDL -m stitchr -n -s HUMAN
```

`HUMAN/data-production-date.tsv` records release 202645-7, last modified
2026-11-10. ITaylor_predict_usingPDB.py uses HUMAN TRA/TRB data from this
folder when available; codon usage remains the installed stitchr HUMAN table.
No conda installation files were modified. To use another HUMAN reference,
pass `--stitchr_data_dir /path/to/Data` (the directory containing `HUMAN/`).
