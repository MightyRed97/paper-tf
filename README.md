# paper-tf

This repository holds two papers as plain files. Both are teaching examples: their authors, institutions, datasets and results are fictional.

- `paper-tfidf/`: *A Study of a Keyword Extraction Method Using TF-IDF in a Data Collection System and a Dynamic Data Link Graph Generation Method Based on It*, with its example implementation and a GenAI curriculum folder.
- `paper-nmt/`: *A Study on a Method for Improving the Learning Efficiency of a Translation Model Using Improved Semi-Supervised Learning and Fuzzy Adjustment of Parallel Corpora*.

Each folder holds the paper as a PDF and its Markdown source (`paper.md`), the figures, and the cited references. Some references are text notes with a link to the original work, either because they could not be downloaded or because their licences do not allow them to be redistributed.

## paper-tfidf

- `example/paper-tfidf-example/` is the example implementation. Its ready-made offline kit (Python 3.15.2 with every package installed, about 300 MB) is not included in this repository. On a computer with internet, install the packages with `pip install -r requirements.txt` and follow the example's README. To make the kit for a 64-bit Windows computer without internet, run `python offline\tools\make_kit.py` on a Windows computer with internet and Python 3.15.2, as `offline/README.md` explains. Then copy the whole `paper-tfidf-example` folder to the other computer and double-click `offline\demo.bat`.
- `GenAI/` is a curriculum for GenAI and AI departments: the plan, week plans and guides as Word documents, and in `Curriculum/Books/` a library of textbooks and course materials by their respective authors. `Curriculum/Books/README.md` lists the licence of each book included there. Books whose licences do not allow redistribution are text notes with a link to the free copy that their authors or publishers offer.
