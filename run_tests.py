"""Minimal test runner for environments without pytest:  python run_tests.py <project_dir>"""
import importlib.util, inspect, os, sys, traceback, glob

proj = os.path.abspath(sys.argv[1]); sys.path.insert(0, proj); os.chdir(proj)
fails = total = 0
for path in sorted(glob.glob("tests/test_*.py")):
    spec = importlib.util.spec_from_file_location(os.path.basename(path)[:-3], path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    for name, fn in inspect.getmembers(mod, inspect.isfunction):
        if name.startswith("test_"):
            total += 1
            try: fn(); print(f"  PASS {name}")
            except Exception: fails += 1; print(f"  FAIL {name}"); traceback.print_exc()
print(f"{proj.split('/')[-1]}: {total - fails}/{total} passed"); sys.exit(1 if fails else 0)
