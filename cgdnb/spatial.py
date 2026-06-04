import numpy as np

def calculate_moran_i(grid, weights='queen'):
    """
    Calculate global Moran's I for a 2D grid.
    
    Parameters:
    -----------
    grid : np.array
        2D array of values.
    weights : str
        'queen' (8-neighbors) or 'rook' (4-neighbors).
        
    Returns:
    --------
    float
        Moran's I value (-1 to 1).
    """
    grid = np.array(grid, dtype=float)
    rows, cols = grid.shape
    mean = np.mean(grid)
    grid_centered = grid - mean
    
    numerator = 0.0
    denominator = np.sum(grid_centered**2)
    
    w_sum = 0.0
    
    # Iterate over all cells (i, j)
    for i in range(rows):
        for j in range(cols):
            val_i = grid_centered[i, j]
            
            # Check neighbors
            # Define neighbor offsets
            if weights == 'rook':
                offsets = [(-1, 0), (1, 0), (0, -1), (0, 1)]
            else: # queen
                offsets = [(-1, -1), (-1, 0), (-1, 1),
                           (0, -1),           (0, 1),
                           (1, -1),  (1, 0),  (1, 1)]
                           
            for di, dj in offsets:
                ni, nj = i + di, j + dj
                if 0 <= ni < rows and 0 <= nj < cols:
                    val_j = grid_centered[ni, nj]
                    numerator += val_i * val_j
                    w_sum += 1.0
                    
    n = rows * cols
    if w_sum == 0: return 0.0
    
    return (n / w_sum) * (numerator / denominator)

def spatial_variance(grid):
    """
    Calculate spatial variance of a grid.
    """
    return np.var(grid)

def spatial_skewness(grid):
    """
    Calculate spatial skewness of a grid.
    """
    from scipy.stats import skew
    return skew(grid.flatten())

def spatial_autocorrelation_length(grid):
    """
    Estimate a characteristic spatial autocorrelation length from the 2D autocorrelation function.

    Returns
    -------
    float
        Average e-folding length along the x/y axes in grid cells.
    """
    g = np.asarray(grid, dtype=float)
    if g.ndim != 2:
        raise ValueError("grid must be a 2D array")

    g = g - np.nanmean(g)
    g = np.nan_to_num(g, nan=0.0, posinf=0.0, neginf=0.0)
    rows, cols = g.shape

    f = np.fft.fft2(g)
    ac = np.fft.ifft2(np.abs(f) ** 2).real
    ac = np.fft.fftshift(ac)
    c0 = ac[rows // 2, cols // 2]
    if not np.isfinite(c0) or c0 <= 0:
        return np.nan
    ac = ac / c0

    target = 1.0 / np.e

    row = ac[rows // 2, :]
    col = ac[:, cols // 2]

    def _efold_length(arr):
        mid = arr.size // 2
        tail = arr[mid:]
        idx = np.where(tail <= target)[0]
        if idx.size == 0:
            return np.nan
        return float(idx[0])

    lx = _efold_length(row)
    ly = _efold_length(col)
    if np.isfinite(lx) and np.isfinite(ly):
        return 0.5 * (lx + ly)
    if np.isfinite(lx):
        return lx
    if np.isfinite(ly):
        return ly
    return np.nan
