#!/bin/bash
# Install Python packages into the container overlay.
#
# This script is run by the system on the login node (which has internet)
# inside the container with a persistent overlay. Changes persist across
# job submissions without rebuilding the container.
#
# Put ALL pip installs here, NOT in container.def.
# Only use container.def for the base Docker image and apt-get packages.
#
# IMPORTANT: Install into the SYSTEM Python, not a virtual environment.
# The overlay may be recreated on container rebuilds — a venv inside
# it will be lost and all subsequent jobs will fail.
# Use: uv pip install --system <packages>
# Do NOT create a venv (python -m venv, virtualenv, etc.).

set -e

if ! command -v uv >/dev/null 2>&1; then
  python -m pip install uv
fi

uv pip install --system \
  torch==2.12.1 \
  transformers==5.12.1 \
  accelerate==1.14.0 \
  scikit-learn==1.7.2 \
  numpy==2.2.6 \
  scipy==1.15.3 \
  huggingface_hub==1.20.1
