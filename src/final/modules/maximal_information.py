"""Maximal information coefficient (MIC, Reshef et al. 2011) between two numeric variables, and between two latent blocks.

MIC tries grids with up to B = n^0.6 cells on the scatter plot of the two variables, takes the largest mutual
information for each grid size divided by log(min(columns, rows)), and returns the maximum. 0 = independent,
1 = noiseless relationship of any shape. As in the paper, one axis is cut into equal-count bins and the other is
optimised by dynamic programming over clumps of points, then the axes are swapped (ApproxMaxMI).

On a finite sample MIC is above 0 even for independent variables, so block_dependence also returns the value after
shuffling the cells of one block. Compare with that value, not with 0.
"""
import numpy as np
from numba import njit, prange

EXPONENT = 0.6
CLUMP_FACTOR = 5


@njit(cache=True)
def _best_information(rows_in_x_order, number_of_rows, largest_columns, clump_factor):
    """Largest mutual information (nats) for 2..largest_columns columns, rows fixed. Index = number of columns."""
    n = len(rows_in_x_order)
    # clumps: runs of points in the same row can always stay together; then merge to limit their number
    ends = [i + 1 for i in range(n) if i == n - 1 or rows_in_x_order[i] != rows_in_x_order[i + 1]]
    limit = max(clump_factor * largest_columns, 2)
    if len(ends) > limit:
        merged, next_target = [], n / limit
        for end in ends:
            if end >= next_target or end == n:
                merged.append(end)
                next_target = end + (n - end) / max(limit - len(merged), 1)
        ends = merged
    k = len(ends)
    counts = np.zeros((k + 1, number_of_rows))
    start = 0
    for c in range(k):
        counts[c + 1] = counts[c]
        for i in range(start, ends[c]):
            counts[c + 1, rows_in_x_order[i]] += 1
        start = ends[c]
    part = np.zeros((k + 1, k + 1))          # sum of n_row log(n_row / n_column) for one column from clump s to t
    for s in range(k):
        for t in range(s + 1, k + 1):
            total, value = 0.0, 0.0
            for r in range(number_of_rows):
                m = counts[t, r] - counts[s, r]
                total += m
                if m > 0:
                    value += m * np.log(m)
            part[s, t] = value - total * np.log(total)
    row_entropy = 0.0
    for r in range(number_of_rows):
        if counts[k, r] > 0:
            row_entropy -= counts[k, r] / n * np.log(counts[k, r] / n)
    information = np.zeros(largest_columns + 1)
    best = part[0].copy()
    for columns in range(2, largest_columns + 1):
        new = best.copy()                    # using fewer columns is always allowed
        for t in range(columns, k + 1):
            for s in range(columns - 1, t):
                value = best[s] + part[s, t]
                if value > new[t]:
                    new[t] = value
        best = new
        information[columns] = row_entropy + best[k] / n
    return information


@njit(cache=True)
def _mic_from_orders(order_x, rank_x, order_y, rank_y):
    n = len(order_x)
    grid_limit = max(int(n ** EXPONENT), 4)
    largest = 0.0
    for order, rank in ((order_x, rank_y), (order_y, rank_x)):
        for number_of_rows in range(2, grid_limit // 2 + 1):
            rows = rank[order] * number_of_rows // n       # equal-count bins of the other variable
            information = _best_information(rows, number_of_rows, grid_limit // number_of_rows, CLUMP_FACTOR)
            for columns in range(2, len(information)):
                largest = max(largest, information[columns] / np.log(min(columns, number_of_rows)))
    return min(largest, 1.0)


def _orders(table):
    orders = np.argsort(table, axis=0, kind="stable").T.copy()
    ranks = np.empty_like(orders)
    for row, order in enumerate(orders):
        ranks[row, order] = np.arange(len(order))
    return orders, ranks


@njit(parallel=True, cache=True)
def _mic_table(orders_a, ranks_a, orders_b, ranks_b):
    result = np.zeros((len(orders_a), len(orders_b)))
    for pair in prange(len(orders_a) * len(orders_b)):
        a, b = pair // len(orders_b), pair % len(orders_b)
        result[a, b] = _mic_from_orders(orders_a[a], ranks_a[a], orders_b[b], ranks_b[b])
    return result


def mic(x, y):
    return float(mic_table(np.asarray(x)[:, None], np.asarray(y)[:, None])[0, 0])


def mic_table(first, second):
    """MIC of every dimension of first with every dimension of second (cells x dimensions each)."""
    return _mic_table(*_orders(first), *_orders(second))


def block_dependence(z, w, seed=0):
    """Tables of MIC between z and w dimensions, as they are and after shuffling the cells of w."""
    shuffled = w[np.random.default_rng(seed).permutation(len(w))]
    return mic_table(z, w), mic_table(z, shuffled)
