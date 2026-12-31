import os
from pathlib import Path
import argparse

for variable in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "1"

import torch
from bloom.neural.sampling import views
from bloom.neural.training import train
from bloom.experiments.scheduled import scheduled, calendar, daily
from bloom.experiments.perturbations import perturbations
from bloom.experiments.spatial import holdout


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "stage", nargs="?", default="all", choices=["all", "train", "predict", "score"]
    )
    stage = parser.parse_args().stage
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    output = Path("results")
    output.mkdir(exist_ok=True)
    if stage in ("all", "train", "predict"):
        rows, bags = views()
        checkpoint = output / "students.pt"
        if stage != "predict":
            weights = train(rows, bags)
            torch.save(weights, checkpoint)
        else:
            weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if stage != "train":
            scheduled(rows, bags, weights, output)
            calendar(rows, bags, weights, output)
            del rows, bags
            daily(weights, output)
            holdout(weights, output)
            perturbations(weights, output)
    if stage in ("all", "score"):
        from bloom.evaluation.summary import evaluate

        evaluate(output)


if __name__ == "__main__":
    main()
