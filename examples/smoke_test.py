"""
Smoke test — verifies that all core dependencies import correctly.
Run with: python examples/smoke_test.py
Expected output: one "OK" line per library, then "All imports OK".
"""

import importlib

LIBRARIES = [
    ("langchain_core", "LangChain core"),
    ("langchain_community", "LangChain community loaders"),
    ("langchain_ollama", "LangChain-Ollama connector"),
    ("langchain_text_splitters", "LangChain text splitters"),
    ("chromadb", "ChromaDB"),
    ("pypdf", "pypdf"),
]

all_ok = True
for module_name, label in LIBRARIES:
    try:
        importlib.import_module(module_name)
        print(f"  OK  {label} ({module_name})")
    except ImportError as e:
        print(f"  FAIL  {label} ({module_name}): {e}")
        all_ok = False

print()
if all_ok:
    print("All imports OK — environment is ready.")
else:
    print("Some imports failed. Check the errors above.")
