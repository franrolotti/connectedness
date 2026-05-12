"""Internal type aliases."""

from __future__ import annotations

from typing import TYPE_CHECKING, TypeAlias

if TYPE_CHECKING:
    import numpy as np
    import pandas as pd

    FloatArray: TypeAlias = np.ndarray
    FrameLike: TypeAlias = pd.DataFrame
    SeriesLike: TypeAlias = pd.Series
    MatrixDict: TypeAlias = dict[pd.Timestamp, pd.DataFrame]
