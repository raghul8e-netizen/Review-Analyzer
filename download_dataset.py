"""Download the cardiffnlp/tweet_eval (sentiment) dataset and save splits as CSV files."""

from pathlib import Path
import sys

try:
    from datasets import load_dataset
    import pandas as pd
except ImportError as exc:
    print(
        f"Missing required library: {exc}. "
        "Please install dependencies first with: pip install -r requirements.txt"
    )
    sys.exit(1)


DATASET_NAME = "cardiffnlp/tweet_eval"
DATASET_CONFIG = "sentiment"
SPLITS = ("train", "validation", "test")
EXPECTED_COLUMNS = ["text", "label"]


def configure_console_encoding() -> None:
    """Ensure UTF-8 output on consoles such as Windows PowerShell so emojis print safely."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def download_and_save_dataset() -> None:
    """Download all splits of the sentiment dataset, save them to CSV, and print a summary."""
    configure_console_encoding()

    project_dir = Path(__file__).resolve().parent
    raw_data_dir = project_dir / "data" / "raw"
    raw_data_dir.mkdir(parents=True, exist_ok=True)

    print(f"Downloading dataset '{DATASET_NAME}' (config: '{DATASET_CONFIG}')...")
    try:
        dataset = load_dataset(DATASET_NAME, DATASET_CONFIG)
    except (ConnectionError, OSError, ValueError) as exc:
        print(f"Error: Failed to download the dataset. Details: {exc}")
        print("Check your internet connection and verify the dataset name/configuration.")
        sys.exit(1)
    except Exception as exc:
        print(f"Unexpected error while downloading the dataset: {exc}")
        sys.exit(1)

    split_dataframes: dict[str, pd.DataFrame] = {}

    for split_name in SPLITS:
        if split_name not in dataset:
            print(f"Error: Expected split '{split_name}' was not found in the dataset.")
            sys.exit(1)

        try:
            df = dataset[split_name].to_pandas()
        except Exception as exc:
            print(f"Error converting '{split_name}' split to a DataFrame: {exc}")
            sys.exit(1)

        missing_cols = [col for col in EXPECTED_COLUMNS if col not in df.columns]
        if missing_cols:
            print(
                f"Error: Split '{split_name}' is missing expected columns: {missing_cols}"
            )
            sys.exit(1)

        # Preserve only the original text and label columns in a consistent order.
        df = df[EXPECTED_COLUMNS]

        output_path = raw_data_dir / f"{split_name}.csv"
        try:
            df.to_csv(output_path, index=False, encoding="utf-8")
        except OSError as exc:
            print(f"Error saving '{output_path}': {exc}")
            sys.exit(1)

        split_dataframes[split_name] = df
        print(f"Saved {split_name} split to: {output_path}")

    print("\n=== Dataset Summary ===")
    print(f"Number of training samples:   {len(split_dataframes['train'])}")
    print(f"Number of validation samples: {len(split_dataframes['validation'])}")
    print(f"Number of testing samples:    {len(split_dataframes['test'])}")

    label_feature = dataset["train"].features.get("label")
    label_names = getattr(label_feature, "names", None)
    if label_names:
        print("\n=== Label Mapping ===")
        for label_id, label_name in enumerate(label_names):
            print(f"  {label_id} -> {label_name}")

    print("\n=== First Five Dataset Records (train split) ===")
    for idx, row in split_dataframes["train"].head(5).iterrows():
        print(f"[{idx}] label={row['label']} | text={row['text']}")

    print("\n=== Label Distribution by Split ===")
    for split_name in SPLITS:
        print(f"\n{split_name.capitalize()} split:")
        counts = split_dataframes[split_name]["label"].value_counts().sort_index()
        for label_id, count in counts.items():
            name_suffix = (
                f" ({label_names[label_id]})"
                if label_names and 0 <= label_id < len(label_names)
                else ""
            )
            print(f"  Label {label_id}{name_suffix}: {count}")


if __name__ == "__main__":
    download_and_save_dataset()
