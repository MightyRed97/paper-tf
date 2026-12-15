# Running the example on a computer without internet

This folder makes the example self-contained on Windows (64-bit). [`python/`](python/) is Python 3.15.2, the embeddable distribution of python.org, with the packages of [`requirements.txt`](../requirements.txt) already installed: numpy 2.5.4, jieba 0.42.1, scipy 1.18.1 and scikit-learn 1.9.1, with their dependencies. Nothing has to be installed on the computer and nothing is downloaded. The kit does not use or change a Python that may already be installed there.

Copy the whole `paper-tfidf-example` folder (about 315 MB) to the other computer, then double-click a file of this folder:

| file | what it does |
|---|---|
| `demo.bat` | builds the replayed collection of the quick start on the first run (about two minutes), then opens the console in the web browser |
| `test.bat` | runs the test suite (about four minutes) |
| `sample-site.bat` | serves the sample website on port 8765 for the connectors (see "Collecting text" in the main README) |
| `python.bat` | the kit's Python, run in the example folder; use it in place of `python` in every command of the main README |

For example, from a command prompt in the example folder:

```
offline\python.bat -m collector stats
offline\python.bat -m collector --data data-live init --sources config\sources.example.json
offline\python.bat -m experiments.run_seed 104
```

The computer needs Windows 10 or 11 (64-bit), a web browser for the console, and free disk space for the collections: about 200 MB for the demo and 1 GB for a full replay.

Without the internet, everything works except collecting from real websites (`collect` and `serve --collect` with sources on the internet). The sample website runs on the computer itself.

**Other systems.** On Linux or macOS, install Python 3.10 or later. On a computer with internet and the same system, architecture and Python version, download the packages with `pip download -r requirements.txt -d wheels`. Copy the `wheels` folder over with the example, then install with `pip install --no-index --find-links wheels -r requirements.txt`.

**Rebuilding the kit.** If you got the example without the `python` folder (it is too large for a source repository), or want other versions, run `python offline\tools\make_kit.py` on a Windows computer with internet and Python 3.15.2 (64-bit). It downloads the embeddable Python, installs the packages into `python\Lib\site-packages` with that Python's pip, and adds the example folder to the kit's module search path (`python\python315._pth`).

**Licences.** Python (PSF licence) and the packages (BSD and MIT licences) may be redistributed. Their licence files are in `python\` and in the package folders of `python\Lib\site-packages`.
