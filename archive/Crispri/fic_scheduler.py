# fix_scheduler.py
import re

# Read the file
with open('gnn_script.py', 'r') as f:
    content = f.read()

# Fix all instances of ReduceLROnPlateau with verbose=True
content = re.sub(
    r"ReduceLROnPlateau\((.*?), verbose=True\)",
    r"ReduceLROnPlateau(\1)",
    content
)

# Also fix any standalone verbose=True in scheduler creation
content = re.sub(
    r"patience=\d+, verbose=True\)",
    lambda m: m.group(0).replace(", verbose=True", ""),
    content
)

# Write back
with open('gnn_script.py', 'w') as f:
    f.write(content)

print("✓ Fixed all ReduceLROnPlateau instances")