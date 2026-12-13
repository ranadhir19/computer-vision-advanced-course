#!/usr/bin/env python3
"""Validate the Introduction companion material."""
import pathlib, py_compile, sys
ROOT = pathlib.Path(__file__).resolve().parent
REPO_URL = "https://github.com/ranadhir19/computer-vision-advanced-course"
REQUIRED = ["README.md"]
ok = True
for name in REQUIRED:
    p = ROOT / name
    if not p.exists() or p.stat().st_size == 0:
        print("FAIL missing or empty", name); ok = False
    else:
        text = p.read_text(encoding="utf-8")
        if REPO_URL not in text:
            print("FAIL repo URL not found in", name); ok = False
        for marker in ("TODO", "TBD", "PLACEHOLDER", "Lorem ipsum"):
            if marker in text:
                print("FAIL placeholder marker", marker, "in", name); ok = False
for py in ROOT.rglob("*.py"):
    if py.name == "validate.py":
        continue
    try:
        py_compile.compile(str(py), doraise=True)
    except Exception as e:
        print("FAIL compile", py, e); ok = False
print("VALIDATE", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
