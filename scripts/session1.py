import time

import numpy as np
import faiss


def recall_k_tie_aware(I, i, gt, gt_dists, k):
    """
    Compute the recall@k, taking into account ties in the ground truth.
    """
    n_gt_dists = len(gt_dists[i])
    if n_gt_dists < k:
        return len(set(I[i, :n_gt_dists]) & set(gt[i])) / n_gt_dists
    gt_tie = set(gt[i][gt_dists[i] <= gt_dists[i][k-1]])
    retrieved = set(I[i][:k])
    return len(retrieved & gt_tie) / k


def read_fvecs(path):
    d = np.fromfile(path, dtype=np.int32)
    dim = d[0]
    return d.reshape(-1, dim + 1)[:, 1:].copy().view(np.float32)


def read_ivecs(path):
    d = np.fromfile(path, dtype=np.int32)
    dim = d[0]
    return d.reshape(-1, dim + 1)[:, 1:].copy()


xb = read_fvecs("data/sift/sift_base.fvecs")        # 1M x 128
xq = read_fvecs("data/sift/sift_query.fvecs")[:1000]
gt = read_ivecs("data/sift/sift_groundtruth.ivecs")[:1000, :]

index = faiss.IndexIVFFlat(faiss.IndexFlatL2(128), 128, 1024)
index.train(xb)
index.add(xb)
index.nprobe = 16
D, I = index.search(xq, 10)

flat = faiss.IndexFlatL2(128)
flat.add(xb)
D_flat, I_flat = flat.search(xq, 10)

print(gt.shape, xq.shape, xb.shape, I_flat.shape, D_flat.shape)

mismatches = []     # list of indices where the flat search results do not match the ground truth
for i in range(1000):
    if set(I_flat[i]) - set(gt[i]):
        mismatches.append(i)

for i in mismatches:
    js = [j for j in range(10) if I_flat[i,j] not in set(gt[i])]
    for j in js:
        search_dist = np.linalg.norm(xq[i] - xb[I_flat[i,j]])
        gt_dist = np.linalg.norm(xq[i] - xb[gt[i,j]])
        print(f"query {i}  result {j}  index {I_flat[i,j]}  distance {search_dist}  ground truth {gt_dist}")

recall = np.mean([len(set(I[i]) & set(gt[i])) / 10 for i in range(1000)])
print(f"unfiltered recall@10 = {recall:.3f}")

for nprobe in [1, 4, 16, 64, 1024]:
    index.nprobe = nprobe
    t0 = time.time()
    D, I = index.search(xq, 10)
    dt = time.time() - t0    
    gt_dists = np.linalg.norm(xq[:, None, :] - xb[gt], axis=2)
    assert np.all(np.diff(gt_dists, axis=1) >= 0), "GT must be sorted by distance"
    recall = np.mean([recall_k_tie_aware(I, i, gt, gt_dists, 10) for i in range(len(xq))])
    print(f"nprobe={nprobe:4d}  recall={recall:.4f}  time={dt:.3f}s")