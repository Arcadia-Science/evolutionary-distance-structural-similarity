"""Parallelise independent family summaries without splitting any family/draw group."""

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from twilight_zone_explorer.separate_group_recovery import family_draw_summary


def summarize_chunk(frames):
    return family_draw_summary(pd.concat(frames, ignore_index=True))


def summarize_frames(frames, jobs=4):
    seen = set()
    for frame in frames:
        identities = frame[["cell", "replicate"]].drop_duplicates()
        if len(identities) != 1:
            raise ValueError("Each checkpoint must contain exactly one independent family")
        identity = tuple(identities.iloc[0])
        if identity in seen:
            raise ValueError("Duplicate family checkpoint")
        seen.add(identity)
    if not frames or jobs < 1:
        raise ValueError("Need family checkpoints and a positive worker count")
    chunks = [
        [frames[i] for i in indices]
        for indices in np.array_split(np.arange(len(frames)), min(jobs, len(frames)))
    ]
    # Ordered results retain exactly the serial group order, including within-family order.
    return pd.concat(
        Parallel(n_jobs=min(jobs, len(frames)))(
            delayed(summarize_chunk)(chunk) for chunk in chunks
        ),
        ignore_index=True,
    )
