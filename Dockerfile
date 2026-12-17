FROM node:24.22.0-bookworm-slim AS frontend-build
WORKDIR /build/frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --include=dev
COPY frontend/ ./
COPY soil_presets.json /build/soil_presets.json
RUN npm run build

FROM python:3.9-slim-bookworm

#later alpine to save even more filesize of container, but is it worth it? (Alpine uses musl instead of glibc)

# Set environment variables to ensure non-interactive apt-get and prevent cache busting
ENV DEBIAN_FRONTEND=noninteractive

# Cap glibc malloc arenas
ENV MALLOC_ARENA_MAX=2

#============================================================================#
# FROZEN LAYERS: system packages and Python dependencies.
# Docker reuses these from cache until one of the lines below changes; edits
# to the application source never rebuild them. Keep them above any COPY of
# app files.
#============================================================================#

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
    gcc \
    curl \
    zip \
    expect \
    build-essential \
    pkg-config \
    libhdf5-dev \
    libexpat1 \
    && rm -rf /var/lib/apt/lists/*

# Heavy ML stack: the largest and slowest layer. Change it only on purpose.
RUN \
    pip install --upgrade pip setuptools wheel && \
    \
    pip install --retries 10 --timeout 120 tensorflow && \
    \
    pip install --retries 10 --timeout 120 pycaret && \
    \
    pip install --retries 10 --timeout 120 \
        scikit-learn \
        xgboost \
        catboost \
        scikeras \
        matplotlib \
        keras-tuner

# Light dependencies: add new small packages here, so the ML layer above
# stays cached.
RUN pip install --retries 10 --timeout 120 \
        requests==2.28.2 \
        "urllib3<2.0" \
        requests-unixsocket==0.2.0 \
        pytz \
        timezonefinder \
        python-dotenv \
        python-dateutil \
        pyyaml \
        joblib==1.3 \
        xmlrunner \
        psutil \
        gevent \
        shapely==2.0.7 \
        geographiclib==2.1

# keras tuner check usage, also xmlrunner for unittests, does not need to be included in the image

# Fixed directories and the WaziApp package (index.zip). These files change
# rarely; when they do, only the layers from here on are rebuilt.
RUN mkdir -p /root/src/data /var/lib/waziapp
WORKDIR /root/src/
COPY docker-compose.yml package.json ./
RUN zip /index.zip docker-compose.yml package.json

#============================================================================#
# APP LAYERS: rebuilt on every source change. Small and fast.
# The built UI comes first, so a backend-only change reuses it.
#============================================================================#

COPY --from=frontend-build /build/frontend/dist/ /root/src/frontend/dist/
COPY . /root/src/

#----------------------------#

# Uncomment For development
#ENTRYPOINT ["tail", "-f", "/dev/null"]


# Uncomment For production
ENTRYPOINT ["sh", "-c", "unbuffer python main.py 2>&1 | tee -a python_logs.log"]


# Here is how you can access inside your container:
# sudo docker exec -it waziup.irrigation-prediction bash
