# https://towardsdatascience.com/demystifying-pytorchs-weightedrandomsampler-by-example-a68aceccb452
"""Draw items for training so that every label is used about equally often."""
import torch
import numpy as np


def get_weighted_random_sampler(
    dataset, label_key: str = "labels", replacement: bool = True
):
    """
    Returns a WeightedRandomSampler for a given dataset.
    The weights are calculated by taking the inverse of the class frequency.

    :param dataset: a FeatureDatasetHDF5, or another dataset whose `get_label_distribution(label_key=...)` returns
        ((values, counts), labels). The method of DatasetHDF5 does not have this form, so it cannot be used here.
    :param label_key: name of the label in the `data_cols` of the dataset
    :param replacement: if True, an item can be drawn several times. If False, every item is drawn once and the
        weights only change the order.
    :return: a sampler for a DataLoader, which draws as many items as the dataset has
    :raises ValueError: if an item has more than one label
    """
    class_sample_count, labels = dataset.get_label_distribution(label_key=label_key)
    labels = np.asarray(labels)
    if labels.size != len(labels):
        raise ValueError(f"Sampling needs one label per item, got labels of shape {labels.shape}")
    values, counts = class_sample_count
    weight = dict(zip(np.asarray(values).tolist(), 1.0 / np.asarray(counts, dtype=float)))
    samples_weight = torch.tensor([weight[label] for label in labels.ravel().tolist()])
    return torch.utils.data.WeightedRandomSampler(
        weights=samples_weight, num_samples=len(samples_weight), replacement=replacement
    )
