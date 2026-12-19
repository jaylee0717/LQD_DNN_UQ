#!/usr/bin/env python3
"""Compatibility entry point for existing Section 3.2 commands."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from Simulations.run_section_3_2_simulations import main

if __name__ == "__main__":
    main()
