import importlib.util
from pathlib import Path

def run_mbrset_counterfactuals():
    mod_path = Path(__file__).resolve().parent / "i03-mbrset-camera-shift" / "eval_mbrset_zeroshot.py"
    spec = importlib.util.spec_from_file_location("eval_mbrset_zeroshot", mod_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.run_counterfactuals_m1_m5()
