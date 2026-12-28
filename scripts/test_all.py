"""Run the project's plain assertion tests without a pytest dependency."""
from pathlib import Path
import runpy
import sys
root = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
count=0
for file in sorted((root/"tests").glob("test_*.py")):
    for name,test in runpy.run_path(str(file)).items():
        if name.startswith("test_") and callable(test):
            test()
            count+=1
            print("PASS",name)
print(count,"passed")
