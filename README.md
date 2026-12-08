# paper-tf

This repository holds the folder `paper-tfidf`, stored as one password-protected zip archive in twelve parts. The folder contains the paper *A Study of a Keyword Extraction Method Using TF-IDF in a Data Collection System and a Dynamic Data Link Graph Generation Method Based on It*, its example implementation, and a GenAI curriculum folder. The paper is a teaching example: its authors, institutions, dataset and results are fictional.

The archive holds:

- the paper as a PDF and its Markdown source (`paper.md`);
- the figures and the cited references;
- `example/paper-tfidf-example.zip`, the example implementation, with a kit to run it on a Windows computer without internet;
- `GenAI/`, a curriculum for GenAI and AI departments. It contains the plan, week plans and guides as Word documents, and a library of textbooks and course materials by their respective authors.

## Extracting

The archive is encrypted with AES-256. Windows' built-in Extract All cannot open it, so use [7-Zip](https://www.7-zip.org/) or another program that reads AES-encrypted zip files.

1. Download the twelve parts, `paper-tfidf.zip.001` to `paper-tfidf.zip.012`, into one folder. You can also download the whole repository (Code > Download ZIP).
2. In 7-Zip, open `paper-tfidf.zip.001` and extract it. 7-Zip reads the other parts by itself and asks for the password.

Programs that need a single file can use the parts after joining them into `paper-tfidf.zip`. On Windows, double-click `join.bat`; on Linux or macOS, run `cat paper-tfidf.zip.0* > paper-tfidf.zip`. `sha256.txt` holds the checksum of the joined archive.

To run the example, also extract `paper-tfidf/example/paper-tfidf-example.zip` and follow its README. On Windows, `offline\demo.bat` starts it.
