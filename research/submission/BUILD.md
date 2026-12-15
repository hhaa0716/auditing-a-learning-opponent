# Manuscript sources

Both versions use the same mathematical source and data. The English file uses the unmodified style from the [NeurIPS 2026 template](https://media.neurips.cc/Conferences/NeurIPS2026/Formatting_Instructions_For_NeurIPS_2026.zip) in preprint mode. The Chinese companion uses XeLaTeX and ctex. This is a working format reference. Check the requirements of the actual venue and year before any submission.

Download the template linked above and put the unmodified neurips_2026.sty file next to en.tex. Then run these commands from this directory with TeX Live 2026 and a fresh output folder.

```sh
mkdir build
pdflatex -halt-on-error -output-directory=build en.tex
pdflatex -halt-on-error -output-directory=build en.tex
pdflatex -halt-on-error -output-directory=build en.tex
xelatex -halt-on-error -output-directory=build zh.tex
xelatex -halt-on-error -output-directory=build zh.tex
xelatex -halt-on-error -output-directory=build zh.tex
```

The preprint includes the complete results, proofs and disclosures. The conference review checklist is omitted. The English and Chinese versions share the same source and include vector figures. Figure regeneration reads ../identification/branches.csv.
