"""Generate the datasets, train the ML and DL models and print their evaluation.

Run with:  python -m learning.train
"""
from learning import dl_model, ml_model
from learning.data_generation import save_datasets
from learning.evaluation import format_confusion, format_metrics


def main() -> None:
    print("Generating synthetic datasets in data/ ...")
    save_datasets()

    print("\n=== Machine Learning (current measurements) ===")
    best, results = ml_model.train_and_save()
    for name, metrics in results.items():
        print(format_metrics(name, metrics))
    print(f"\nBest model kept: {best}")
    print(format_confusion(results[best]))

    print("\n=== Deep Learning (evolution over 5 measurements) ===")
    dl_results = dl_model.train_and_save()
    for name, metrics in dl_results.items():
        print(format_metrics(name, metrics))
    print("\nLSTM confusion matrix:")
    print(format_confusion(dl_results["LSTM (5 time steps)"]))
    print("\nThe baseline only sees the last measurement, so it cannot separate stable, "
          "slowly worsening and quickly worsening patients; the LSTM uses the trend.")


if __name__ == "__main__":
    main()
