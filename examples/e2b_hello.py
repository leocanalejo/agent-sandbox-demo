import textwrap

from dotenv import load_dotenv
load_dotenv()
from e2b_code_interpreter import Sandbox
from pathlib import Path

sbx = None

try:
    sbx = Sandbox.create(
        timeout=20,
        allow_internet_access=True
    )

    csv_local = Path(__file__).resolve().parent.parent / "data" / "ko_us_d.csv"
    with open(csv_local, "rb") as f:
        dataset_path_in_sandbox = sbx.files.write("/home/user/dataset.csv", f)
    print("Uploaded to:", dataset_path_in_sandbox.path)

    code = f"""
        import pandas as pd
        df = pd.read_csv("{dataset_path_in_sandbox.path}", parse_dates=["Date"])
        print(df.shape)
        df.tail()
    """
    code = "while True:\n    pass"  # Uncomment to test timeout

    execution = sbx.run_code(textwrap.dedent(code), timeout=30) # Execute Python inside the sandbox

    print("stdout :", execution.logs.stdout)
    print("stderr :", execution.logs.stderr)
    print("text   :", execution.text)
    print("results:", execution.results)
    print("error  :", execution.error)
except Exception as e:
    print("Error:", e)
finally:
    if sbx:
        sbx.kill() # Close the sandbox
