#!/usr/bin/env python
import sys
import traceback

try:
    with open('train_model.py', 'r') as f:
        code = f.read()
    exec(code)
except Exception as e:
    print(f"ERROR: {e}", file=sys.stderr, flush=True)
    traceback.print_exc(file=sys.stderr)
    sys.exit(1)
