#!/usr/bin/env python3
"""Run WikiTron's validator connection setup and Hello test."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from wikitron.validator import main

raise SystemExit(main())
