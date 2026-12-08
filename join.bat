@echo off
rem Joins the parts into paper-tfidf.zip, for tools that need a single file.
rem 7-Zip does not need this: it opens paper-tfidf.zip.001 directly.
cd /d "%~dp0"
copy /b paper-tfidf.zip.001 + paper-tfidf.zip.002 + paper-tfidf.zip.003 + paper-tfidf.zip.004 + paper-tfidf.zip.005 + paper-tfidf.zip.006 + paper-tfidf.zip.007 + paper-tfidf.zip.008 + paper-tfidf.zip.009 + paper-tfidf.zip.010 + paper-tfidf.zip.011 + paper-tfidf.zip.012 paper-tfidf.zip
pause
