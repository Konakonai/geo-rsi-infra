# Standard OCI image for geo-rsi-infra (works identically with Podman and Docker).
# Build:
#   podman build -t geo-rsi-sandbox:v1 -f Containerfile .
#   docker build -t geo-rsi-sandbox:v1 -f Containerfile .
FROM docker.io/library/python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1

RUN apt-get update && apt-get install -y --no-install-recommends \
      bash \
      ca-certificates \
      coreutils \
      findutils \
      gawk \
      grep \
      procps \
      sed \
      libexpat1 \
      libgeos-dev \
      libproj-dev \
      libspatialindex-dev \
    && rm -rf /var/lib/apt/lists/*

# Full scientific & geospatial Python stack (including scipy, xarray, netCDF4)
RUN pip install --no-cache-dir \
      "numpy>=2.0" \
      "scipy>=1.14" \
      "pandas>=2.2" \
      "geopandas>=1.0" \
      "shapely>=2.0" \
      "pyproj>=3.6" \
      "pyogrio>=0.10" \
      "rasterio>=1.4" \
      "networkx>=3.3" \
      "xarray>=2024.10" \
      "netCDF4>=1.7" \
      "matplotlib>=3.9"

WORKDIR /work
CMD ["sleep", "infinity"]
