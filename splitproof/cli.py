import argparse, json
from .core import load_har, evaluate, save_results

def main():
    p=argparse.ArgumentParser(description="Audit row versus subject splits on UCI HAR")
    p.add_argument("--data",default="data/UCI HAR Dataset",help="Extracted UCI HAR Dataset directory")
    p.add_argument("--output",default="artifacts/results.json")
    a=p.parse_args(); x,y,g,_=load_har(a.data); result=evaluate(x,y,g); save_results(result,a.output)
    for split in ("row","subject"):
        s=result[split]; print(f"{split:7s} accuracy={s['accuracy']['mean']:.4f} ±{s['accuracy']['std']:.4f}; balanced={s['balanced_accuracy']['mean']:.4f} ±{s['balanced_accuracy']['std']:.4f}; shared subjects={s['mean_shared_subjects']:.1f}; test share={s['mean_test_fraction']:.3f}")
    print(f"Wrote {a.output}")
if __name__ == "__main__": main()
