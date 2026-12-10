import subprocess
import sys
from pathlib import Path

from asset_config import INSTRUMENTS


project_folder = Path(__file__).resolve().parent
training_script = project_folder / "train_instrument.py"

failed_instruments = []

for instrument_name, settings in INSTRUMENTS.items():
    ticker = settings["ticker"]

    print("\n" + "=" * 60)
    print(f"Retraining: {instrument_name} ({ticker})")
    print("=" * 60)

    result = subprocess.run(
        [
            sys.executable,
            str(training_script),
            ticker,
            instrument_name
        ],
        cwd=project_folder
    )

    if result.returncode != 0:
        failed_instruments.append(instrument_name)

print("\n" + "=" * 60)

if failed_instruments:
    print("Retraining finished with errors for:")
    for instrument in failed_instruments:
        print(f"- {instrument}")
else:
    print("All instrument models were retrained successfully.")