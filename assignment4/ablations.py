"""Run the four required comparisons using the selected model configurations."""

from workflow import run


def main():
    run("Ablation_Study/ablations.py")


if __name__ == "__main__":
    main()
