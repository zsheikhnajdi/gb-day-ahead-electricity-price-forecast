import subprocess
import sys

STEPS = [
    "src/step1_fetch.py",
    "src/step2_prepare_prices.py",
    "src/step3_fetch_demand.py",
    "src/step4_fetch_wind.py",
    "src/step5_merge.py",
    "src/step6_features.py",
    "src/step7_train_and_forecast.py",
]

def run(cmd: list[str]) -> None:
    print(f"\n👉 Running: {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=False, text=True)
    if result.returncode != 0:
        raise SystemExit(result.returncode)

def main():
    python_exe = sys.executable
    for step in STEPS:
        run([python_exe, step])

    print("\n✅ Pipeline finished successfully.")
    print("📄 Output: outputs/day_ahead_forecast.csv")

if __name__ == "__main__":
    main()