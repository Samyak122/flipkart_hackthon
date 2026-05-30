#!/usr/bin/env python
import subprocess
import sys

result = subprocess.run(
    [sys.executable, 'train_model.py'],
    cwd='e:\\MIT AOE\\hackthon\\flipkart',
    capture_output=True,
    text=True
)

print("STDOUT:")
print(result.stdout)
print("\nSTDERR:")
print(result.stderr)
print(f"\nReturn code: {result.returncode}")
