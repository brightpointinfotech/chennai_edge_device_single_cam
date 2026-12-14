import json
import os
import sys

# =========================================================
# LOAD CONFIG
# =========================================================

#CONFIG_PATH = "edge_config.json"
BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

CONFIG_PATH = os.path.join(
    BASE_DIR,
    "configs",
    "edge_config.json"
)

with open(CONFIG_PATH, "r") as f:
    CONFIG = json.load(f)

# =========================================================
# EDGE
# =========================================================

EDGE_DEVICE_ID = CONFIG["edge_device_id"]
SITE_ID = CONFIG["site_id"]
LINE_ID = CONFIG["line_id"]

# =========================================================
# CAMERA
# =========================================================

RTSP_URL = CONFIG["camera"]["rtsp_url"]

# =========================================================
# REDIS
# =========================================================

REDIS_HOST = CONFIG["redis"]["host"]
REDIS_PORT = CONFIG["redis"]["port"]

QUEUE_NAME = CONFIG["redis"]["queue"]
RESULT_CHANNEL = CONFIG["redis"]["result_channel"]

# =========================================================
# CENTRAL SERVER
# =========================================================

HEALTH_API = CONFIG["central_server"]["health_api"]
ALERT_API = CONFIG["central_server"]["alert_api"]

API_KEY = CONFIG["central_server"]["api_key"]

# =========================================================
# MODEL
# =========================================================

IMG_SIZE = CONFIG["model"]["imgsz"]
CONFIDENCE = CONFIG["model"]["conf"]

# ---------------------------------------------------------
# SECURITY -- encrypted model + runtime decryption key
# MODEL_KEY must be set as an environment variable before the
# worker starts -- never hardcode it, never commit it to git.
# ---------------------------------------------------------

MODEL_KEY = os.environ.get("MODEL_KEY")

if not MODEL_KEY:
    sys.exit(
        "FATAL: MODEL_KEY environment variable is not set. "
        "Export it before starting the worker, e.g.:\n"
        "  export MODEL_KEY='<your_generated_key>'"
    )

MODEL_KEY = MODEL_KEY.encode()

# =========================================================
# MINIO
# =========================================================

MINIO_ENDPOINT = CONFIG["minio"]["endpoint"]
MINIO_BUCKET = CONFIG["minio"]["bucket"]

MINIO_ACCESS_KEY = CONFIG["minio"]["access_key"]
MINIO_SECRET_KEY = CONFIG["minio"]["secret_key"]

# =========================================================
# BUFFER
# =========================================================

BASE_DIR = CONFIG["buffer"]["base_dir"]

RAW_DIR = os.path.join(
    BASE_DIR,
    "raw"
)

PRED_DIR = os.path.join(
    BASE_DIR,
    "predicted"
)

os.makedirs(
    RAW_DIR,
    exist_ok=True
)

os.makedirs(
    PRED_DIR,
    exist_ok=True
)

# =========================================================
# ALERTS
# =========================================================

ALERT_TIMEOUT = CONFIG["alerts"]["timeout"]
ALERT_RETRY = CONFIG["alerts"]["retry"]

# =========================================================
# HEALTH
# =========================================================

HEALTH_INTERVAL = 30

# =========================================================
# CAMERA
# =========================================================

CAMERA_OFFLINE_TIMEOUT = 15

# =========================================================
# DEEPSTREAM
# =========================================================
# NOTE: this path did not match the rest of the project
# (/workspace/yolo/gdd/configs/...) -- updated to the correct,
# actual location used everywhere else in the codebase.

PRIMARY_GIE_CONFIG = (
    "/workspace/yolo/gdd/configs/"
    "config_infer_primary_yolo.txt"
)

# =========================================================
# JPEG
# =========================================================

JPEG_QUALITY = 70

# =========================================================
# PRINT CONFIG
# =========================================================

def print_config():

    print("===================================")
    print("EDGE DEVICE :", EDGE_DEVICE_ID)
    print("SITE        :", SITE_ID)
    print("LINE        :", LINE_ID)
    print("RTSP        :", RTSP_URL)
    print("REDIS       :", REDIS_HOST)
    print("MINIO       :", MINIO_ENDPOINT)
    print("===================================")