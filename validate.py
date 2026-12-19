#!/usr/bin/env python3
"""Validate the Module 1 companion material staging tree."""
import pathlib, py_compile, sys
ROOT = pathlib.Path(__file__).resolve().parent
URL = "https://github.com/ranadhir19/computer-vision-advanced-course"
FOLDERS = ["cva-1-01", "cva-1-02", "cva-1-03", "cva-1-04", "capstone-1"]
ok = True
for folder in FOLDERS:
    d = ROOT / folder
    for name in ("README.md",):
        p = d / name
        if not p.exists() or p.stat().st_size == 0:
            print("FAIL missing or empty", folder, name); ok = False
        elif URL not in p.read_text(encoding="utf-8"):
            print("FAIL repo URL not found in", folder, name); ok = False
for p in ROOT.rglob("*"):
    if p.is_file() and p.name != "validate.py" and "__pycache__" not in p.parts:
        text = p.read_text(encoding="utf-8", errors="strict")
        for marker in ("TODO", "TBD", "PLACEHOLDER", "Lorem ipsum"):
            if marker in text:
                print("FAIL placeholder marker", marker, "in", p); ok = False
for py in ROOT.rglob("*.py"):
    if py.name == "validate.py": continue
    try: py_compile.compile(str(py), doraise=True)
    except Exception as e: print("FAIL compile", py, e); ok = False
print("VALIDATE", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
