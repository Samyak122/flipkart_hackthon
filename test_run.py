#!/usr/bin/env python
import sys
print("Script started!", file=sys.stdout, flush=True)
print(f"Python version: {sys.version}", file=sys.stdout, flush=True)

import pandas as pd
print("Pandas imported", file=sys.stdout, flush=True)

train = pd.read_csv("train.csv")
print(f"Train shape: {train.shape}", file=sys.stdout, flush=True)

print("Script finished!", file=sys.stdout, flush=True)
