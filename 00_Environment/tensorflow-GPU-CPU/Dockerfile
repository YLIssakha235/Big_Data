# Configurable base image (CPU by default)
ARG TF_IMAGE=tensorflow/tensorflow:latest-jupyter

FROM ${TF_IMAGE}

# Working directory
WORKDIR /app/tf

# Python dependencies
COPY requirements.txt constraints.txt /app/tf/

# Optional version constraints
ARG PIP_CONSTRAINTS=""

# Install Python dependencies
RUN pip install ${PIP_CONSTRAINTS} -r requirements.txt