# eval.py
import os
import csv
import matplotlib.pyplot as plt
import torch
import numpy as np
import seaborn as sns
import powerlaw
import yaml
from itertools import product
from torch.utils.tensorboard import SummaryWriter
from scipy.linalg import svd
from models.CrossCBR import CrossCBR
from models.CrossCBR_BALF import CrossCBR_BALF
from utility import Datasets
from scipy.special import zeta
import scipy.sparse as sp
import gc
import torch.nn as nn
import torch.nn.functional as F
import psutil
import argparse
from metrics import group_bundles_by_popularity


def eval(model, device, dataloader, epoch=None, Test=False):
    model.eval()

    popular_bundles, unpopular_bundles = group_bundles_by_popularity(model.ub_graph)

    rs = model.propagate(test=True)
    top_20_recs = {}
    epsilon = 1e-8
    for users, ground_truth_u_b, train_mask_u_b in dataloader:
        pred_b = model.evaluate(rs, users.to(device))
        pred_b -= 1e8 * train_mask_u_b.to(device)

        if Test:
            top_20_scores, top_20_indices = torch.topk(pred_b, 20, dim=1)
            for user, top_bundles, scores in zip(users, top_20_indices, top_20_scores):
                top_20_recs[user.item()] = [
                    (bundle.item(), score.item()) for bundle, score in zip(top_bundles, scores)
                ]

    print("="*100)
    print("Proportion of Popular Bundle")
    proportion_of_popular_bundle(top_20_recs, popular_bundles)

    print("="*100)
    print("Average Recommendation Popularity")
    average_recommendation_popularity(top_20_recs, model.ub_graph)

    print("="*100)
    print("Gini Index")
    gini_index(top_20_recs, model.ub_graph)



def calculate_gini(popularity):
    """Gini coefficient of a popularity array."""
    nonzero_pop = popularity[popularity > 0]
    sorted_pop = np.sort(nonzero_pop)
    n = len(sorted_pop)

    if n == 0:
        return 0.0

    cum_pop = np.cumsum(sorted_pop, dtype=float)
    total_pop = cum_pop[-1]

    indices = np.arange(1, n + 1)
    numerator = np.sum((2 * indices - n - 1) * sorted_pop)
    denominator = n * total_pop

    return numerator / denominator if denominator > 0 else 0.0


def gini_index(top_20_recs, ub_graph):
    """Gini of training interactions vs. recommendation counts."""
    bundle_popularity = torch.as_tensor(ub_graph.sum(axis=0)).flatten()
    gini_train = calculate_gini(bundle_popularity)

    n_bundles = ub_graph.shape[1]
    rec_counts = np.zeros(n_bundles)

    for user_recs in top_20_recs.values():
        for bundle_id, _ in user_recs:
            rec_counts[bundle_id] += 1

    gini_rec = calculate_gini(rec_counts)

    print(f"\033[91mGini Index of Training Data: {gini_train:.4f}\033[0m")
    print(f"\033[91mGini Index of Recommendation: {gini_rec:.4f}\033[0m")

    return gini_rec

    
def average_recommendation_popularity(top_20_recs, ub_graph):
    bundle_popularity = torch.as_tensor(ub_graph.sum(axis=0)).flatten()
    total_popularity = 0
    total_recommendation = 0
    for user, top_20_bundles in top_20_recs.items():
        for bundle, score in top_20_bundles:
            total_popularity += bundle_popularity[bundle]
            total_recommendation += 1
    average_popularity = total_popularity / total_recommendation
    print(f"\033[91mAverage Recommendation Popularity (ARP): {average_popularity:.4f}\033[0m")

    return average_popularity


def proportion_of_popular_bundle(top_20_recs, popular_bundles):
    """Fraction of recommended bundles that are popular."""
    total_pop_count = 0
    total_recs = 0

    for user_id, recommendations in top_20_recs.items():
        pop_count = sum(1 for bundle_id, _ in recommendations if bundle_id in popular_bundles)
        total_pop_count += pop_count
        total_recs += len(recommendations)

    popular_ratio = total_pop_count / total_recs
    print(f"\033[91mProportion of Popular Bundle: {popular_ratio:.4f}\033[0m")

    return popular_ratio

