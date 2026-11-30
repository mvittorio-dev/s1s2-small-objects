"""Optional real-data access (``pip install -e .[geo]``)."""


def search(collection, bbox, date_range, limit=10, query=None):
    """Search Microsoft Planetary Computer. Useful collections:
    ``sentinel-1-grd`` (VV/VH GRD), ``sentinel-1-rtc`` (terrain-corrected γ0),
    ``sentinel-2-l2a`` (surface reflectance)."""
    import planetary_computer
    import pystac_client
    cat = pystac_client.Client.open("https://planetarycomputer.microsoft.com/api/stac/v1",
                                    modifier=planetary_computer.sign_inplace)
    return list(cat.search(collections=[collection], bbox=bbox, datetime=date_range,
                           limit=limit, query=query or {}).items())


def read_window(href, bounds=None):
    """Read a (windowed) band from a signed COG URL as float32 + transform."""
    import rasterio
    from rasterio.windows import from_bounds
    with rasterio.open(href) as src:
        win = from_bounds(*bounds, transform=src.transform) if bounds else None
        arr = src.read(1, window=win).astype("float32")
        return arr, (src.window_transform(win) if win else src.transform)


def db_to_linear(db):
    import numpy as np
    return 10 ** (np.asarray(db) / 10)
