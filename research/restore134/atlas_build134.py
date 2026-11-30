#!/usr/bin/env python3
"""Rebuild/reverify RESTORE134's atlas with exact original stage inputs present."""
from pathlib import Path
import subprocess,sys
S=Path(__file__).resolve().parent
for name in ['atlas134.py','atlas_render134.py','atlas_seal134.py']:
    subprocess.run([sys.executable,str(S/name)],cwd=S,check=True)
