"""Build the offline kit: Python for Windows (64-bit, the embeddable distribution of python.org) with the
packages of requirements.txt installed in it, in offline/python.

Run it on a Windows computer with internet access and the same Python version (3.15, 64-bit):

    python offline/tools/make_kit.py

The packages are installed by that Python's pip, so they are built for the same version and platform.
"""
import io
import os
import shutil
import subprocess
import sys
import urllib.request
import zipfile

PYTHON = "3.15.2"
PACKAGES = ["numpy==2.5.4", "jieba==0.42.1", "scipy==1.18.1", "scikit-learn==1.9.1"]

KIT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TARGET = os.path.join(KIT, "python")


def main():
    if sys.platform != "win32" or sys.maxsize < 2 ** 32 or sys.version.split()[0] != PYTHON:
        sys.exit(f"run this with Python {PYTHON} (64-bit) on Windows; this is {sys.version.split()[0]} on {sys.platform}")
    url = f"https://www.python.org/ftp/python/{PYTHON}/python-{PYTHON}-embed-amd64.zip"
    print("downloading", url)
    req = urllib.request.Request(url, headers={"User-Agent": "kpgraph-kit-builder"})
    with urllib.request.urlopen(req, timeout=120) as r:
        data = r.read()
    if os.path.exists(TARGET):
        shutil.rmtree(TARGET)
    zipfile.ZipFile(io.BytesIO(data)).extractall(TARGET)

    # the ._pth file fixes the module search path of the embeddable Python: add its site-packages and
    # the example folder (two levels up), and let the site module run
    pth = next(f for f in os.listdir(TARGET) if f.endswith("._pth"))
    zipname = next(f for f in os.listdir(TARGET) if f.startswith("python") and f.endswith(".zip"))
    with open(os.path.join(TARGET, pth), "w", encoding="utf-8", newline="\r\n") as f:
        f.write(f"{zipname}\n.\nLib\\site-packages\n..\\..\nimport site\n")

    site = os.path.join(TARGET, "Lib", "site-packages")
    os.makedirs(site)
    subprocess.check_call([sys.executable, "-m", "pip", "install", "--disable-pip-version-check", "--no-warn-script-location",
                           "--target", site, *PACKAGES])
    shutil.rmtree(os.path.join(site, "bin"), ignore_errors=True)     # script launchers that point to this computer
    exe = os.path.join(TARGET, "python.exe")
    # compiled once, valid whatever the file times become when the folder is copied
    subprocess.check_call([exe, "-s", "-W", "ignore", "-m", "compileall", "-q", "-f", "--invalidation-mode", "unchecked-hash",
                           site])
    subprocess.check_call([exe, "-s", "-c", "import numpy, scipy, sklearn, jieba, sqlite3; print('kit ready:', "
                           "'numpy', numpy.__version__, 'scipy', scipy.__version__, 'scikit-learn', sklearn.__version__, "
                           "'jieba', jieba.__version__)"])


if __name__ == "__main__":
    main()
