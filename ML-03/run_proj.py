from load_data import get_ecg_data
from plot_data import make_plots
from preprocess import build_splits
from decision_tree import run_baseline
from fine_tune import run_tuning
from dt_test import run_test


def main():
    df = get_ecg_data()
    print("Loaded shape:", df.shape)
    make_plots()
    build_splits()
    run_baseline()
    run_tuning()
    run_test()
    print("Finished all steps.")


if __name__ == "__main__":
    main()