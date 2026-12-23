# 2026-12-19
Set up repo and ran initial query. Got the following results by varying `k`:
```
nprobe=   1  recall=0.3537  time=0.011s
nprobe=   4  recall=0.6804  time=0.019s
nprobe=  16  recall=0.9185  time=0.070s
nprobe=  64  recall=0.9950  time=0.256s
nprobe=1024  recall=0.9994  time=3.911s
```
Noticed that at `nprobe=1024`, recall should be `1.0`, but is slightly less.

# 2026-12-20
Debugged `nprobe=1024` inconsistency. Found that in the handful of cases where the exact NN search results do not match GT, it was always the 10th (out of 10) result, and the distance to the query was bit-identical to that from the GT. I concluded that this is due to duplicate descriptors in the data.

# 2026-12-22
Implemented `recall_k_tie_aware`. Debugged indexing and added checks for when `gt[i] < k` and for when `gt` is not in order by distance.