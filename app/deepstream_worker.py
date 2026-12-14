import os
import re
import cv2
import json
import time
import math
import traceback
import uuid
import queue
import psutil
import boto3
import redis
import requests
import threading
import numpy as np
from ultralytics import YOLO

try:
    import GPUtil
except ImportError:
    GPUtil = None


os.environ.pop("DISPLAY", None)
os.environ.pop("XAUTHORITY", None)
from datetime import datetime

import gi
gi.require_version('Gst', '1.0')

from gi.repository import Gst
from gi.repository import GLib

import pyds

# =========================================================
# SECURITY MODULES
# encryption.py, runtime_loader.py, and ram_upload.py live flat
# inside app/, alongside this file -- no subpackage needed.
# MODEL_KEY itself now lives in the existing config.py (merged in,
# not overwritten) since app/config.py already existed with other
# required settings.
# =========================================================

from config import CONFIG, MODEL_KEY
from model_registry import (
    DEFAULT_MODEL,
    DEFAULT_GRID,
    MODEL_REGISTRY,
    resolve_model_selection
)
from runtime_loader import (
    load_encrypted_engine,
    cleanup_after_pipeline_loaded
)
from ram_upload import (
    encode_frame_to_buffer,
    upload_buffer
)

YOLO_MODEL = None
ACTIVE_MODEL_ID = None
ACTIVE_ENGINE_PATH = None
MODEL_LOCK = threading.RLock()
WARNED_CLASS_IDS = set()

# =========================================================
# CONFIG
# =========================================================

EDGE_DEVICE_ID = CONFIG["edge_device_id"]
SITE_ID = CONFIG["site_id"]
LINE_ID = CONFIG["line_id"]

# ---------------------------------------------------------
# CAMERA CONFIG
# Camera only outputs MJPEG (confirmed via v4l2-ctl --list-formats-ext),
# no raw/YUYV mode available. rtsp_url is optional in the active config.
# ---------------------------------------------------------

RTSP_URL = CONFIG["camera"]["rtsp_url"]
CAMERA_DEVICE = CONFIG["camera"]["v4l2_device"]
CAMERA_WIDTH = CONFIG["camera"]["width"]
CAMERA_HEIGHT = CONFIG["camera"]["height"]
CAMERA_FPS = CONFIG["camera"]["fps"]

QUEUE_NAME = os.environ.get("CAPTURE_QUEUE", CONFIG["redis"]["queue"])
RESULT_CHANNEL = os.environ.get("RESULT_CHANNEL", CONFIG["redis"]["result_channel"])

REDIS_HOST = CONFIG["redis"]["host"]
REDIS_PORT = CONFIG["redis"]["port"]

HEALTH_API = CONFIG["central_server"]["health_api"]
ALERT_API = CONFIG["central_server"]["alert_api"]
API_KEY = CONFIG["central_server"]["api_key"]

MINIO_ENDPOINT = CONFIG["minio"]["endpoint"]
MINIO_BUCKET = CONFIG["minio"]["bucket"]
MINIO_ACCESS_KEY = CONFIG["minio"]["access_key"]
MINIO_SECRET_KEY = CONFIG["minio"]["secret_key"]

BASE_DIR = CONFIG["buffer"]["base_dir"]
IMAGE_STORAGE_DIR = os.path.join(
    BASE_DIR,
    "image_inspections"
)

# ---------------------------------------------------------
# CAPTURE DELAY (Defect Analysis requirement)
# Configurable minimum time between automatic captures, so the same
# defect isn't captured repeatedly while the operator holds the shoe
# in one position. Not hardcoded -- read from edge_config.json as a
# configured default; the live value is checked from Redis on every
# frame (see get_current_capture_delay()) so it can be changed
# centrally, without restarting this worker.
# ---------------------------------------------------------
CAPTURE_DELAY_SECONDS_DEFAULT = CONFIG["capture"]["delay_seconds"]

# NOTE: raw/predicted images are no longer saved to disk -- they are
# encoded directly to an in-memory buffer and uploaded straight to
# MinIO (see encode_frame_to_buffer / upload_buffer), per the security
# documentation's RAM-based upload requirement.

# ---------------------------------------------------------
# SECURE MODEL CONFIG
# Model is stored encrypted at rest (.engine.enc). It is decrypted
# into tmpfs (/dev/shm) only at runtime, and the plaintext copy is
# removed shortly after nvinfer deserializes it.
# ---------------------------------------------------------

MODEL_GRID = CONFIG["model"].get("grid", DEFAULT_GRID)
ACTIVE_GRID_KEY = "active_inference_grid"
APPLIED_GRID_KEY = "applied_inference_grid"
ACTIVE_MODEL_KEY = "active_inference_model"
LAST_APPLIED_GRID = None


def parse_grid_dimensions(grid, setting_name="grid"):
    if grid is None:
        return None, None

    if not isinstance(grid, dict):
        raise ValueError(f"{setting_name} must be an object or null")

    rows = grid["rows"]
    columns = grid["columns"]
    if any(
        not isinstance(size, int) or isinstance(size, bool) or size < 0
        for size in (rows, columns)
    ):
        raise ValueError(
            f"{setting_name} rows and columns must be non-negative integers"
        )
    if (rows == 0) != (columns == 0):
        raise ValueError(
            f"{setting_name} rows and columns must both be zero or both be positive"
        )
    if rows == 0:
        return None, None

    return rows, columns


GRID_ROWS, GRID_COLUMNS = parse_grid_dimensions(MODEL_GRID, "model.grid")


def get_active_grid():
    value = redis_client.get(ACTIVE_GRID_KEY)
    if value is None:
        return MODEL_GRID

    if isinstance(value, bytes):
        value = value.decode("utf-8")

    grid = json.loads(value)
    parse_grid_dimensions(grid, ACTIVE_GRID_KEY)
    return grid


def record_applied_grid(grid):
    global LAST_APPLIED_GRID

    if grid == LAST_APPLIED_GRID:
        return

    try:
        redis_client.set(
            APPLIED_GRID_KEY,
            json.dumps({
                "grid": grid,
                "applied_at": int(time.time())
            })
        )
    except redis.exceptions.RedisError as error:
        print("Could not record applied grid:", str(error))
        return

    LAST_APPLIED_GRID = grid


def get_active_model_selection():
    value = redis_client.get(ACTIVE_MODEL_KEY)
    if value is None:
        return {
            "model": DEFAULT_MODEL,
            "task": MODEL_REGISTRY[DEFAULT_MODEL]["task"]
        }

    if isinstance(value, bytes):
        value = value.decode("utf-8")

    return resolve_model_selection(json.loads(value))


PRIMARY_GIE_CONFIG_TEMPLATE = "/workspace/yolo/gdd/configs/config_infer_primary_yolo.txt"
PRIMARY_GIE_CONFIG_RUNTIME = "/dev/shm/gdd_secure/config_infer_primary_yolo_runtime.txt"


def prepare_secure_yolo_model(selection=None):
    global ACTIVE_MODEL_ID
    global ACTIVE_ENGINE_PATH

    selection = (
        resolve_model_selection(selection)
        if selection is not None
        else get_active_model_selection()
    )
    model_config = MODEL_REGISTRY[selection["model"]]
    decrypted_engine_path = load_encrypted_engine(
        model_config["encrypted_engine_path"],
        MODEL_KEY,
        filename=model_config["decrypted_filename"]
    )

    try:
        model = YOLO(decrypted_engine_path, task=selection["task"])
    except Exception:
        cleanup_after_pipeline_loaded(decrypted_engine_path)
        raise

    ACTIVE_MODEL_ID = selection["model"]
    ACTIVE_ENGINE_PATH = decrypted_engine_path

    print(
        "Ultralytics TensorRT engine loaded successfully "
        f"(model={selection['model']}, task={model.task})"
    )

    return model, decrypted_engine_path


def ensure_active_model(selection=None):
    global YOLO_MODEL

    with MODEL_LOCK:
        selected_model = (
            resolve_model_selection(selection)
            if selection is not None
            else get_active_model_selection()
        )
        if YOLO_MODEL is not None and ACTIVE_MODEL_ID == selected_model["model"]:
            return

        old_engine_path = ACTIVE_ENGINE_PATH
        YOLO_MODEL, _ = prepare_secure_yolo_model(selected_model)
        if old_engine_path and old_engine_path != ACTIVE_ENGINE_PATH:
            cleanup_after_pipeline_loaded(old_engine_path)


# =========================================================
# REDIS
# =========================================================

redis_client = redis.Redis(
    host=REDIS_HOST,
    port=REDIS_PORT,
    decode_responses=False,
    socket_connect_timeout=10,
    socket_timeout=30,
    health_check_interval=30
)

# =========================================================
# MINIO
# =========================================================

minio = boto3.client(
    "s3",
    endpoint_url=MINIO_ENDPOINT,
    aws_access_key_id=MINIO_ACCESS_KEY,
    aws_secret_access_key=MINIO_SECRET_KEY
)

# =========================================================
# GLOBALS
# =========================================================

latest_frame = None
latest_detections = []

frame_lock = threading.Lock()

camera_status = "DISCONNECTED"

last_frame_time = time.time()
last_latency = 0

# Tracks whether ANY real camera frame has ever been captured.
# Prevents camera_watchdog() from falsely reporting "CONNECTED"
# based only on last_frame_time's initialization value at import time.
first_frame_received = False

# ---------------------------------------------------------
# AUTO-CAPTURE STATE (Defect Analysis requirement)
# active_inspection_id is set via Redis ("active_inspection_id" key)
# by the Central API when the operator clicks "New Item". While set,
# any frame with a detection auto-captures, throttled by the live
# capture delay so the same defect isn't saved repeatedly.
# ---------------------------------------------------------
last_auto_capture_time = 0
auto_capture_lock = threading.Lock()

inspection_queue = queue.Queue()

# =========================================================
# ALERT FLAGS
# =========================================================

camera_alert_sent = False
redis_alert_sent = False
minio_alert_sent = False

# =========================================================
# ALERT FUNCTION
# =========================================================

def send_alert(
        alert_type,
        severity,
        message):

    payload = {

        "alert_id":
            str(uuid.uuid4()),

        "alert_type":
            alert_type,

        "site_id":
            SITE_ID,

        "line_id":
            LINE_ID,

        "edge_device_id":
            EDGE_DEVICE_ID,

        "severity":
            severity,

        "message":
            message,

        "triggered_at":
            datetime.utcnow()
            .isoformat() + "Z"
    }

    try:

        requests.post(
            ALERT_API,
            json=payload,
            headers={
                "X-API-Key":
                    API_KEY
            },
            timeout=5
        )

    except Exception as e:

        print(
            "Alert error:",
            str(e)
        )

# =========================================================
# REDIS LISTENER
# =========================================================

def redis_listener():

    global redis_alert_sent

    print(
        "Redis listener started"
    )

    while True:

        try:

            result = redis_client.blpop(
                QUEUE_NAME,
                0
            )

            if result is None:
                continue

            _, msg = result

            if isinstance(
                    msg,
                    bytes):

                msg = msg.decode()

            event = json.loads(
                msg
            )

            inspection_queue.put(
                event
            )

            if redis_alert_sent:

                send_alert(
                    "REDIS_RESTORED",
                    "INFO",
                    "Redis connection restored"
                )

                redis_alert_sent = False

            print(
                "Inspection queued:",
                event
            )

        except Exception as e:

            print(
                "Redis error:",
                str(e)
            )

            if not redis_alert_sent:

                send_alert(
                    "REDIS_OFFLINE",
                    "CRITICAL",
                    str(e)
                )

                redis_alert_sent = True

            time.sleep(5)

# =========================================================
# MINIO UPLOAD
# NOTE: disk-based upload_to_minio() has been removed. Images are now
# encoded directly to RAM and uploaded via upload_buffer() (see
# app/security/ram_upload.py), per the security documentation's
# RAM-based upload requirement -- no local .jpg files are ever written.
# =========================================================

# =========================================================
# TEMPERATURE
# =========================================================

def read_temp(zone):

    try:

        with open(
            f"/sys/class/thermal/"
            f"thermal_zone{zone}/temp"
        ) as f:

            return (
                int(f.read())
                / 1000
            )

    except:

        return 0

# =========================================================
# SAFE NUMBER
# =========================================================

def safe_number(v):

    if v is None:
        return 0

    if isinstance(v, float):

        if math.isnan(v):
            return 0

    return v

# =========================================================
# HEALTH MONITOR
# =========================================================

def health_monitor():

    global last_latency

    print(
        "Health monitor started"
    )

    while True:

        try:

            # ---------------- CPU

            cpu_usage = round(
                psutil.cpu_percent(
                    interval=1
                ),
                2
            )

            cpu_temp = read_temp(0)

            # ---------------- RAM

            memory_usage = round(
                psutil.virtual_memory()
                .percent,
                2
            )

            # ---------------- GPU

            gpu_usage = 0
            gpu_mem = 0

            try:

                gpus = (
                    GPUtil.getGPUs()
                    if GPUtil is not None
                    else []
                )

                if gpus:

                    gpu = gpus[0]

                    gpu_usage = round(
                        gpu.load * 100,
                        2
                    )

                    gpu_mem = round(
                        gpu.memoryUtil
                        * 100,
                        2
                    )

            except:
                pass

            gpu_temp = read_temp(1)

            # ---------------- DISK

            disk = psutil.disk_usage(
                "/"
            )

            disk_free = round(
                100 - disk.percent,
                2
            )

            payload = {

                "edge_device_id":
                    EDGE_DEVICE_ID,

                "site_id":
                    SITE_ID,

                "line_id":
                    LINE_ID,

                "camera_status":
                    camera_status,

                "cpu_usage_percent":
                    safe_number(
                        cpu_usage
                    ),

                "cpu_temperature_c":
                    safe_number(
                        cpu_temp
                    ),

                "ram_usage_percent":
                    safe_number(
                        memory_usage
                    ),

                "gpu_usage_percent":
                    safe_number(
                        gpu_usage
                    ),

                "gpu_temperature_c":
                    safe_number(
                        gpu_temp
                    ),

                "gpu_memory_usage_percent":
                    safe_number(
                        gpu_mem
                    ),

                "disk_free_percent":
                    safe_number(
                        disk_free
                    ),

                "inference_latency_ms":
                    safe_number(
                        last_latency
                    )
            }

            requests.post(
                HEALTH_API,
                json=payload,
                timeout=5
            )

            redis_client.set(
                "edge_metrics",
                json.dumps(payload)
            )

        except Exception as e:

            print(
                "Health error:",
                str(e)
            )

        time.sleep(30)

# =========================================================
# CAMERA WATCHDOG
# =========================================================

def camera_watchdog():

    global camera_status
    global camera_alert_sent

    print(
        "Camera watchdog started"
    )

    while True:

        try:

            # Don't report CONNECTED/DISCONNECTED status based on
            # last_frame_time's initial import-time value -- wait until
            # at least one real frame has actually been captured.
            if not first_frame_received:

                time.sleep(2)

                continue

            elapsed = (
                time.time()
                - last_frame_time
            )

            if elapsed > 90:

                if camera_status != \
                        "DISCONNECTED":

                    camera_status = (
                        "DISCONNECTED"
                    )

                    redis_client.set(
                        "camera_status",
                        camera_status
                    )

                    print(
                        f"Camera offline. No frame received for {int(elapsed)} seconds"
                    )

                    if not camera_alert_sent:

                        send_alert(
                            "CAMERA_OFFLINE",
                            "CRITICAL",
                            "Camera stream lost"
                        )

                        camera_alert_sent = True

            else:

                if camera_status != \
                        "CONNECTED":

                    camera_status = (
                        "CONNECTED"
                    )

                    redis_client.set(
                        "camera_status",
                        camera_status
                    )

                    print(
                        "Camera connected"
                    )

                    if camera_alert_sent:

                        send_alert(
                            "CAMERA_RESTORED",
                            "INFO",
                            "Camera restored"
                        )

                        camera_alert_sent = False

        except Exception as e:

            print(
                "Watchdog error:",
                str(e)
            )

        time.sleep(2)

# =========================================================
# START BACKGROUND SERVICES
# =========================================================

def start_background_threads():

    threading.Thread(
        target=redis_listener,
        daemon=True
    ).start()

    threading.Thread(
        target=health_monitor,
        daemon=True
    ).start()

    threading.Thread(
        target=camera_watchdog,
        daemon=True
    ).start()

# =========================================================
# DEEPSTREAM PIPELINE
# =========================================================

Gst.init(None)

# =========================================================
# BUS CALLBACK
# =========================================================

def bus_call(
        bus,
        message,
        loop):

    msg_type = message.type

    if msg_type == Gst.MessageType.EOS:

        src = message.src

        print(
            "EOS Received From:",
            src.get_name()
        )

        return True

    elif msg_type == Gst.MessageType.ERROR:

        err, debug = (
            message.parse_error()
        )

        print(
            "DeepStream Error:"
        )

        print(err)

        print(debug)

        send_alert(
            "PIPELINE_ERROR",
            "CRITICAL",
            str(err)
        )

        loop.quit()

    elif msg_type == Gst.MessageType.WARNING:

        warn, debug = (
            message.parse_warning()
        )

        print(
            "Pipeline warning:",
            warn
        )

    return True

# =========================================================
# SECURE ENGINE PREPARATION
# =========================================================

def prepare_secure_engine(selection=None):
    """
    Decrypts the .engine.enc file into tmpfs (RAM-backed, /dev/shm),
    then writes a runtime copy of config_infer_primary_yolo.txt that
    points nvinfer at the decrypted path. Returns the decrypted engine
    path so it can be cleaned up later, once nvinfer has deserialized it.
    """

    selection = (
        resolve_model_selection(selection)
        if selection is not None
        else get_active_model_selection()
    )
    model_config = MODEL_REGISTRY[selection["model"]]
    decrypted_engine_path = load_encrypted_engine(
        model_config["encrypted_engine_path"],
        MODEL_KEY,
        filename=model_config["decrypted_filename"]
    )

    with open(PRIMARY_GIE_CONFIG_TEMPLATE, "r") as f:
        config_text = f.read()

    config_text = re.sub(
        r"model-engine-file=.*",
        f"model-engine-file={decrypted_engine_path}",
        config_text
    )

    os.makedirs(
        os.path.dirname(PRIMARY_GIE_CONFIG_RUNTIME),
        exist_ok=True
    )

    with open(PRIMARY_GIE_CONFIG_RUNTIME, "w") as f:
        f.write(config_text)

    print("Secure engine prepared, runtime config written")

    return decrypted_engine_path

# =========================================================
# PIPELINE CLASS
# =========================================================

class DeepStreamPipeline:

    def __init__(self):

        self.pipeline = None
        self.loop = None
        self._decrypted_engine_path = None

        self.build_pipeline()

    # =====================================================
    # CREATE ELEMENTS
    # =====================================================

    def build_pipeline(self):

        print(
            "Creating DeepStream pipeline"
        )

        self.pipeline = Gst.Pipeline()

        self.loop = GLib.MainLoop()

        # ----------------------------------
        # V4L2 CAMERA SOURCE (MJPEG -> raw)
        # Camera only outputs MJPEG (confirmed via v4l2-ctl), so we must
        # explicitly decode it before handing frames to DeepStream --
        # the declarative deepstream-app config source (type=1) can't do
        # this, which is why the pipeline is built manually here.
        # ----------------------------------

        self.source = Gst.ElementFactory.make(
            "v4l2src",
            "camera-source"
        )

        self.source.set_property(
            "device",
            CAMERA_DEVICE
        )

        self.jpeg_caps = Gst.ElementFactory.make(
            "capsfilter",
            "jpeg-caps"
        )

        jpeg_caps_str = Gst.Caps.from_string(
            f"image/jpeg,width={CAMERA_WIDTH},height={CAMERA_HEIGHT},framerate={CAMERA_FPS}/1"
        )

        self.jpeg_caps.set_property(
            "caps",
            jpeg_caps_str
        )

        self.jpegdec = Gst.ElementFactory.make(
            "jpegdec",
            "jpeg-decoder"
        )

        self.decoder = Gst.ElementFactory.make(
            "nvvideoconvert",
            "pre-converter"
        )

        self.decoder.set_property(
            "compute-hw",
            1
        )

        self.decoder.set_property(
            "nvbuf-memory-type",
            0
        )

        self.decoder.set_property(
            "copy-hw",
            2
        )

        self.decoder.set_property(
            "gpu-id",
            0
        )

        # ----------------------------------
        # DEEPSTREAM
        # ----------------------------------

        self.streammux = Gst.ElementFactory.make(
            "nvstreammux",
            "streammux"
        )

        self.nvvidconv = Gst.ElementFactory.make(
            "nvvideoconvert",
            "converter"
        )

        self.nvvidconv.set_property(
            "compute-hw",
            1
        )

        self.nvvidconv.set_property(
            "nvbuf-memory-type",
            0
        )

        self.nvvidconv.set_property(
            "copy-hw",
            2
        )

        self.capsfilter = Gst.ElementFactory.make(
            "capsfilter",
            "rgba-filter"
        )

        caps = Gst.Caps.from_string(
            "video/x-raw(memory:NVMM), format=RGBA"
        )

        self.capsfilter.set_property(
            "caps",
            caps
        )

        self.osd = Gst.ElementFactory.make(
            "nvdsosd",
            "onscreendisplay"
        )

        # process-mode=0 forces CPU-based drawing instead of GPU/EGL-based
        # drawing. This container has no valid EGL display context, which
        # was causing nvdsosd to crash (cuGraphicsEGLRegisterImage failed)
        # once real detections started being drawn.
        self.osd.set_property(
            "process-mode",
            0
        )

        self.sink = Gst.ElementFactory.make(
            "fakesink",
            "sink"
        )

        if not all([

            self.source,
            self.jpeg_caps,
            self.jpegdec,
            self.decoder,
            self.streammux,
            self.nvvidconv,
            self.capsfilter,
            self.osd,
            self.sink

        ]):

            raise RuntimeError(
                "Failed creating elements"
            )

        # ----------------------------------
        # STREAMMUX
        # ----------------------------------

        self.streammux.set_property(
            "batch-size",
            1
        )

        self.streammux.set_property(
            "width",
            640
        )

        self.streammux.set_property(
            "height",
            360
        )

        self.streammux.set_property(
            "live-source",
            1
        )

        self.streammux.set_property(
            "batched-push-timeout",
            40000
        )

        self.streammux.set_property(
            "nvbuf-memory-type",
            0
        )

        self.streammux.set_property(
            "gpu-id",
            0
        )

        global YOLO_MODEL
        YOLO_MODEL, self._decrypted_engine_path = (
            prepare_secure_yolo_model()
        )

        # ----------------------------------
        # SINK
        # ----------------------------------

        self.sink.set_property(
            "sync",
            False
        )

        # ----------------------------------
        # ADD
        # ----------------------------------

        elements = [

            self.source,
            self.jpeg_caps,
            self.jpegdec,
            self.decoder,
            self.streammux,
            self.nvvidconv,
            self.capsfilter,
            self.osd,
            self.sink
        ]

        for elem in elements:

            self.pipeline.add(
                elem
            )

        self.link_pipeline()

    # =====================================================
    # LINK
    # v4l2src has static pads (unlike rtspsrc), so this is a
    # simple linear chain -- no dynamic pad-added handler needed.
    # =====================================================

    def link_pipeline(self):

        self.source.link(
            self.jpeg_caps
        )

        self.jpeg_caps.link(
            self.jpegdec
        )

        self.jpegdec.link(
            self.decoder
        )

        sink_pad = (
            self.streammux
            .request_pad_simple(
                "sink_0"
            )
        )

        src_pad = (
            self.decoder
            .get_static_pad(
                "src"
            )
        )

        src_pad.link(
            sink_pad
        )

        self.streammux.link(
            self.nvvidconv
        )

        self.nvvidconv.link(
            self.capsfilter
        )

        self.capsfilter.link(
            self.osd
        )

        self.osd.link(
            self.sink
        )

        print(
            "Pipeline linked"
        )

    # =====================================================
    # ATTACH PROBE
    # =====================================================

    def attach_probe(self):

        sink_pad = (
            self.osd
            .get_static_pad(
                "sink"
            )
        )

        if not sink_pad:

            raise RuntimeError(
                "Unable to get OSD sink pad"
            )

        sink_pad.add_probe(

            Gst.PadProbeType.BUFFER,

            osd_sink_pad_buffer_probe,

            0
        )

        print(
            "Pad probe attached"
        )

    # =====================================================
    # START
    # =====================================================

    def start(self):

        self.attach_probe()

        bus = (
            self.pipeline.get_bus()
        )

        bus.add_signal_watch()

        bus.connect(
            "message",
            bus_call,
            self.loop
        )

        self.pipeline.set_state(
            Gst.State.PLAYING
        )

        print(
            "Pipeline started"
        )

        # Give nvinfer a few seconds to deserialize the engine from the
        # tmpfs path before wiping the decrypted plaintext copy.
        threading.Timer(
            5.0,
            lambda: cleanup_after_pipeline_loaded(
                self._decrypted_engine_path
            )
        ).start()

        self.loop.run()

    # =====================================================
    # STOP
    # =====================================================

    def stop(self):

        print(
            "Stopping pipeline"
        )

        self.pipeline.set_state(
            Gst.State.NULL
        )

        # final safety net in case the timer-based cleanup never fired
        if self._decrypted_engine_path:
            cleanup_after_pipeline_loaded(
                self._decrypted_engine_path
            )


# =========================================================
# DETECTION EXTRACTION
# =========================================================

def extract_detections(frame_meta):

    detections = []

    obj_list = frame_meta.obj_meta_list

    while obj_list:

        try:

            obj_meta = pyds.NvDsObjectMeta.cast(
                obj_list.data
            )

        except StopIteration:

            break

        try:

            x = int(
                obj_meta.rect_params.left
            )

            y = int(
                obj_meta.rect_params.top
            )

            w = int(
                obj_meta.rect_params.width
            )

            h = int(
                obj_meta.rect_params.height
            )

            cls = str(
                obj_meta.obj_label
            )

            conf = round(
                float(
                    obj_meta.confidence
                ),
                4
            )

            detections.append({

                "defect_type":
                    cls,

                "confidence":
                    conf,

                "bbox": {

                    "x": x,
                    "y": y,
                    "w": w,
                    "h": h
                }
            })

        except Exception as e:

            print(
                "Detection parse error:",
                str(e)
            )

        try:

            obj_list = obj_list.next

        except StopIteration:

            break

    return detections


def infer_detections(frame, grid=MODEL_GRID, model_selection=None):

    with MODEL_LOCK:
        ensure_active_model(model_selection)
        model = YOLO_MODEL
        active_model_id = ACTIVE_MODEL_ID
        class_labels = MODEL_REGISTRY[active_model_id]["class_labels"]
        detections = []

        frame_height, frame_width = frame.shape[:2]
        grid_rows, grid_columns = parse_grid_dimensions(grid)
        rows = grid_rows if grid_rows is not None else 1
        columns = grid_columns if grid_columns is not None else 1
        if rows > frame_height or columns > frame_width:
            raise ValueError(
                "grid dimensions cannot exceed the input frame dimensions"
            )

        for row in range(rows):
            y_start = row * frame_height // rows
            y_end = (row + 1) * frame_height // rows

            for column in range(columns):
                x_start = column * frame_width // columns
                x_end = (column + 1) * frame_width // columns
                tile = frame[y_start:y_end, x_start:x_end]

                results = model.predict(
                    source=tile,
                    imgsz=CONFIG["model"]["imgsz"],
                    conf=CONFIG["model"]["conf"],
                    max_det=10,
                    device=0,
                    verbose=False
                )

                result = results[0]
                if result.boxes is None:
                    continue

                for box in result.boxes:
                    class_id = int(box.cls[0])
                    confidence = float(box.conf[0])
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    names = model.names
                    if class_id in class_labels:
                        class_name = class_labels[class_id]
                    elif isinstance(names, dict):
                        class_name = names.get(class_id, names.get(str(class_id)))
                    elif isinstance(names, (list, tuple)) and 0 <= class_id < len(names):
                        class_name = names[class_id]
                    else:
                        class_name = None

                    if class_name is None:
                        class_name = f"class_{class_id}"
                        if class_id not in WARNED_CLASS_IDS:
                            print(
                                f"Warning: model returned class ID {class_id}, but its "
                                "class names do not define that ID; using "
                                f"'{class_name}'. Configure the model's class names "
                                "to show the correct defect label."
                            )
                            WARNED_CLASS_IDS.add(class_id)

                    detections.append({
                        "defect_type": str(class_name),
                        "confidence": round(confidence, 4),
                        "bbox": {
                            "x": x1 + x_start,
                            "y": y1 + y_start,
                            "w": max(0, x2 - x1),
                            "h": max(0, y2 - y1)
                        }
                    })

        record_applied_grid({
            "rows": grid_rows if grid_rows is not None else 0,
            "columns": grid_columns if grid_columns is not None else 0
        })
        return detections

# =========================================================
# FRAME EXTRACTION
# =========================================================

def get_frame_from_buffer(
        gst_buffer,
        batch_id):

    try:

        surface = pyds.get_nvds_buf_surface(
            hash(gst_buffer),
            batch_id
        )

        frame = np.array(
            surface,
            copy=True,
            order="C"
        )

        frame = cv2.cvtColor(
            frame,
            cv2.COLOR_RGBA2BGR
        )

        return frame

    except Exception as e:

        print(
            "Frame extraction failed:",
            str(e)
        )

        return None

    finally:

        # CRITICAL: pyds.get_nvds_buf_surface() maps GPU buffer memory
        # into CPU-accessible memory. This mapping MUST be explicitly
        # released, or every frame leaves one more mapping open --
        # over time this exhausts/corrupts the GPU buffer pool, causing
        # progressively worsening cudaErrorIllegalAddress failures in
        # unrelated TensorRT kernels (Cask, CuTensor, cudaMemset2DAsync)
        # at inconsistent times, exactly as observed.
        try:

            pyds.unmap_nvds_buf_surface(
                hash(gst_buffer),
                batch_id
            )

        except Exception as e:

            print(
                "Surface unmap failed:",
                str(e)
            )

# =========================================================
# REDIS FRAME UPDATE
# =========================================================

def update_redis_frame(
        frame,
        detections):

    try:

        # RAW frame (no boxes) -- this is what /video_feed streams.
        ok_raw, jpg_raw = cv2.imencode(

            ".jpg",

            frame,

            [
                int(
                    cv2.IMWRITE_JPEG_QUALITY
                ),
                70
            ]
        )

        if ok_raw:

            redis_client.set(

                "latest_frame",

                jpg_raw.tobytes()
            )

        # ANNOTATED frame (with bounding boxes drawn on) -- stored
        # under a SEPARATE key, used only by /live_detections, so
        # /video_feed can stay box-free while the detection stream
        # still shows boxes in real time.
        annotated_frame = draw_detections(
            frame,
            detections
        )

        ok_annotated, jpg_annotated = cv2.imencode(

            ".jpg",

            annotated_frame,

            [
                int(
                    cv2.IMWRITE_JPEG_QUALITY
                ),
                70
            ]
        )

        if ok_annotated:

            redis_client.set(

                "latest_frame_annotated",

                jpg_annotated.tobytes()
            )

        # Live detection state for the frontend beep / red border /
        # blinking "Defect Detected" text requirement. Short TTL so a
        # stalled worker doesn't leave a stale "detected" flag forever.
        redis_client.set(
            "live_detection_active",
            "1" if detections else "0",
            ex=2
        )

        redis_client.set(
            "live_detections_json",
            json.dumps(detections),
            ex=2
        )

    except Exception as e:

        print(
            "Redis frame update failed:",
            str(e)
        )

# =========================================================
# AUTO-CAPTURE TRIGGER (Defect Analysis requirement)
# Called from the frame probe on every frame that has detections.
# Reads the currently active inspection (set by the Central API when
# the operator clicks "New Item") and, if enough time has passed
# since the last auto-capture, enqueues an automatic capture -- no
# external trigger_event call needed.
# =========================================================

def get_current_capture_delay():
    """
    Reads the capture delay LIVE from Redis on every check, so an
    operator/admin changing it centrally (via the Central API's
    PUT /api/v1/system/settings) takes effect immediately -- no
    restart of this worker required. Falls back to the local config
    file's default if Redis has no value set yet or is unreachable.
    """

    try:

        value = redis_client.get("capture_delay_seconds")

        if value is not None:

            if isinstance(value, bytes):
                value = value.decode()

            return float(value)

    except Exception as e:

        print(
            "Could not read live capture_delay_seconds, using default:",
            str(e)
        )

    return CAPTURE_DELAY_SECONDS_DEFAULT


def maybe_trigger_auto_capture(detections):

    global last_auto_capture_time

    if not detections:
        return

    now = time.time()

    with auto_capture_lock:

        current_delay = get_current_capture_delay()

        if now - last_auto_capture_time < current_delay:
            return

        try:

            active_inspection_id = redis_client.get(
                "active_inspection_id"
            )

        except Exception as e:

            print(
                "Auto-capture: could not read active_inspection_id:",
                str(e)
            )

            return

        if not active_inspection_id:
            # No "New Item" currently active on the central dashboard --
            # nothing to capture against yet.
            return

        if isinstance(active_inspection_id, bytes):
            active_inspection_id = active_inspection_id.decode()

        last_auto_capture_time = now

        event = {
            "event_id": str(uuid.uuid4()),
            "inspection_id": active_inspection_id,
            "side": "AUTO",
            "capture_type": "auto",
            "defect_categories": [],
            "timestamp": int(now)
        }

        inspection_queue.put(event)

        print(
            f"Auto-capture triggered for inspection {active_inspection_id}"
        )

# =========================================================
# PAD PROBE
# =========================================================

def osd_sink_pad_buffer_probe(

        pad,
        info,
        u_data):

    global latest_frame
    global latest_detections

    global camera_status
    global last_frame_time
    global last_latency
    global first_frame_received
    global last_auto_capture_time

    start_time = time.time()

    gst_buffer = info.get_buffer()

    if not gst_buffer:

        return Gst.PadProbeReturn.OK

    try:

        batch_meta = (
            pyds
            .gst_buffer_get_nvds_batch_meta(
                hash(gst_buffer)
            )
        )

    except Exception as e:

        print(
            "Batch meta error:",
            str(e)
        )

        return Gst.PadProbeReturn.OK

    frame_list = (
        batch_meta.frame_meta_list
    )

    while frame_list:

        try:

            frame_meta = (
                pyds.NvDsFrameMeta.cast(
                    frame_list.data
                )
            )
            # print("Frame Received")
        except StopIteration:

            break

        try:

            frame = get_frame_from_buffer(

                gst_buffer,

                frame_meta.batch_id
            )

            if frame is not None:

                detections = infer_detections(
                    frame,
                    grid=get_active_grid()
                )

                with frame_lock:

                    latest_frame = (
                        frame.copy()
                    )

                    latest_detections = (
                        detections.copy()
                    )

                update_redis_frame(
                    frame,
                    detections
                )

                camera_status = (
                    "CONNECTED"
                )

                first_frame_received = True

                last_frame_time = (
                    time.time()
                )

                redis_client.set(

                    "camera_status",

                    camera_status
                )

                maybe_trigger_auto_capture(
                    detections
                )

        except Exception as e:

            print(
                "Frame processing error "
                f"({type(e).__name__}):",
                str(e)
            )
            traceback.print_exc()

        try:

            frame_list = frame_list.next

        except StopIteration:

            break

    last_latency = round(

        (
            time.time()
            - start_time
        ) * 1000,

        2
    )

    try:

        redis_client.set(

            "inference_latency_ms",

            last_latency
        )

    except:
        pass

    return Gst.PadProbeReturn.OK

# =========================================================
# DRAW DETECTIONS
# =========================================================

def draw_detections(
        frame,
        detections):

    output = frame.copy()

    for det in detections:

        try:

            x = det["bbox"]["x"]
            y = det["bbox"]["y"]

            w = det["bbox"]["w"]
            h = det["bbox"]["h"]

            cls = det["defect_type"]

            conf = det["confidence"]

            label = (
                f"{cls} "
                f"{conf:.2f}"
            )

            cv2.rectangle(
                output,
                (x, y),
                (x+w, y+h),
                (0, 255, 0),
                2
            )

            cv2.putText(
                output,
                label,
                (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                2
            )

        except Exception as e:

            print(
                "Draw error:",
                str(e)
            )

    # if GRID_ROWS is not None and GRID_COLUMNS is not None:
    #     frame_height, frame_width = output.shape[:2]
    #     grid_color = (0, 255, 255)
    #     for column in range(1, GRID_COLUMNS):
    #         x = column * frame_width // GRID_COLUMNS
    #         cv2.line(output, (x, 0), (x, frame_height - 1), grid_color, 2)
    #     for row in range(1, GRID_ROWS):
    #         y = row * frame_height // GRID_ROWS
    #         cv2.line(output, (0, y), (frame_width - 1, y), grid_color, 2)

    return output

# =========================================================
# BUILD RESULT
# =========================================================

def build_result_payload(

        inspection_id,

        event_id,

        side,

        timestamp,

        raw_key,

        pred_key,

        detections,

        barcode=None,

        capture_type="auto",

        defect_categories=None):

    payload = {

        "status":
            "completed",

        "event_id":
            event_id,

        "inspection_id":
            inspection_id,

        "barcode":
            barcode,

        "timestamp":
            timestamp,

        "capture_type":
            capture_type,

        "defect_categories":
            defect_categories or [],

        "raw_image_url":

            f"{MINIO_ENDPOINT}/"
            f"{MINIO_BUCKET}/"
            f"{raw_key}",

        "predicted_image_url":

            f"{MINIO_ENDPOINT}/"
            f"{MINIO_BUCKET}/"
            f"{pred_key}",

        "detections":
            detections
    }

    # "side" is genuinely OPTIONAL per spec -- only included in the
    # published result when it was actually provided on the incoming
    # event. This matters downstream: the Central API's listener must
    # not assume "side" is always present (that assumption is what
    # caused the KeyError / stuck-on-"processing" bug).
    if side is not None:

        payload["side"] = side

    return payload

# =========================================================
# PROCESS EVENT
# =========================================================

def process_event(
        event):

    global latest_frame
    global latest_detections

    try:

        inspection_id = (
            event["inspection_id"]
        )

        event_id = (
            event["event_id"]
        )

        # "side" is OPTIONAL per spec -- do not force a default label
        # like "AUTO" here; None means "not applicable / not provided",
        # and is carried through as-is to the published result.
        side = (
            event.get("side")
        )

        barcode = (
            event.get("barcode")
        )

        capture_type = (
            event.get("capture_type", "auto")
        )

        defect_categories = (
            event.get("defect_categories", [])
        )

        has_grid_override = "grid" in event
        grid_override = event.get("grid")
        if has_grid_override:
            parse_grid_dimensions(grid_override, "event.grid")

    except Exception as e:

        print(
            "Invalid event:",
            str(e)
        )

        return

    with frame_lock:

        if latest_frame is None:

            print(
                "No frame available"
            )

            try:

                redis_client.publish(

                    RESULT_CHANNEL,

                    json.dumps({
                        "status": "failed",
                        "event_id": event_id,
                        "inspection_id": inspection_id,
                        "barcode": barcode,
                        "side": side,
                        "error": "no_frame_available"
                    })
                )

            except Exception as e:

                print(
                    "Publish failed (no_frame_available):",
                    str(e)
                )

            return

        frame = (
            latest_frame.copy()
        )

        detections = latest_detections.copy()

    if has_grid_override:
        detections = infer_detections(frame, grid=grid_override)

    ts = int(time.time())

    # --------------------------------------
    # DRAW BOXES
    # --------------------------------------

    pred_frame = draw_detections(
        frame,
        detections
    )

    # --------------------------------------
    # ENCODE DIRECTLY TO RAM (no disk writes)
    # --------------------------------------

    raw_buffer = encode_frame_to_buffer(frame, quality=70)
    pred_buffer = encode_frame_to_buffer(pred_frame, quality=70)

    if raw_buffer is None or pred_buffer is None:

        print("Frame encoding failed, skipping upload")

        return

    # --------------------------------------
    # MINIO KEYS
    # capture_type prefix ("auto"/"manual") keeps AI-missed defects
    # captured manually by the operator separately identifiable for
    # future model training, per the Defect Analysis requirement.
    # event_id is included so multiple captures under the same
    # inspection_id/side don't overwrite each other. side is OPTIONAL
    # per spec -- fall back to "capture" as the path segment when it's
    # not provided, rather than literally embedding the string "None".
    # --------------------------------------

    side_path_segment = side if side else "capture"

    raw_key = (

        f"{inspection_id}/"
        f"{capture_type}/"
        f"{side_path_segment}_{event_id}/raw.jpg"
    )

    pred_key = (

        f"{inspection_id}/"
        f"{capture_type}/"
        f"{side_path_segment}_{event_id}/pred.jpg"
    )

    # --------------------------------------
    # UPLOAD DIRECTLY FROM RAM
    # --------------------------------------

    global minio_alert_sent

    try:

        upload_buffer(minio, MINIO_BUCKET, raw_buffer, raw_key)
        upload_buffer(minio, MINIO_BUCKET, pred_buffer, pred_key)

        if minio_alert_sent:

            send_alert(
                "MINIO_RESTORED",
                "INFO",
                "MinIO connection restored"
            )

            minio_alert_sent = False

    except Exception as e:

        print(
            "MinIO upload failed:",
            str(e)
        )

        if not minio_alert_sent:

            send_alert(
                "MINIO_OFFLINE",
                "CRITICAL",
                str(e)
            )

            minio_alert_sent = True

        return

    # --------------------------------------
    # RESULT PAYLOAD
    # --------------------------------------

    result = build_result_payload(

        inspection_id,

        event_id,

        side,

        ts,

        raw_key,

        pred_key,

        detections,

        barcode=barcode,

        capture_type=capture_type,

        defect_categories=defect_categories
    )

    try:

        redis_client.publish(

            RESULT_CHANNEL,

            json.dumps(
                result
            )
        )

        print(
            f"Inspection "
            f"{inspection_id} "
            f"completed"
        )

    except Exception as e:

        print(
            "Publish failed:",
            str(e)
        )


def process_image_event(event):

    inspection_id = event["inspection_id"]
    item_index = int(event["item_index"])
    request_id = event["request_id"]
    input_key = event["input_key"]
    filename = event["filename"]
    item_key = f"gdd:image_inspection:{inspection_id}:item:{item_index}"
    job_key = f"gdd:image_inspection:{inspection_id}"

    def update_item(values):

        current = redis_client.get(item_key)

        if isinstance(current, bytes):
            current = current.decode("utf-8")

        item = json.loads(current) if current else {}
        item.update(values)
        redis_client.set(item_key, json.dumps(item))
        return item

    def update_job():

        current = redis_client.get(job_key)

        if isinstance(current, bytes):
            current = current.decode("utf-8")

        job = json.loads(current) if current else {}
        counts = {
            "completed": 0,
            "processing": 0,
            "failed": 0
        }

        for index in range(int(job.get("total", 0))):
            item_value = redis_client.get(
                f"gdd:image_inspection:{inspection_id}:item:{index}"
            )

            if isinstance(item_value, bytes):
                item_value = item_value.decode("utf-8")

            status = (
                json.loads(item_value).get("status")
                if item_value else None
            )

            if status in counts:
                counts[status] += 1

        job.update(counts)
        job["status"] = (
            "completed"
            if job.get("total", 0) and
            counts["completed"] + counts["failed"] == job["total"]
            else "active"
        )
        redis_client.set(job_key, json.dumps(job))

    try:

        frame = cv2.imread(input_key)

        if frame is None:
            raise ValueError("uploaded image could not be decoded")

        update_item({
            "status": "processing",
            "request_id": request_id
        })
        update_job()

        grid = event["grid"] if "grid" in event else get_active_grid()
        detections = infer_detections(
            frame,
            grid=grid,
            model_selection=event.get("model_selection")
        )
        annotated_frame = draw_detections(frame, detections)
        raw_buffer = encode_frame_to_buffer(frame, quality=90)
        pred_buffer = encode_frame_to_buffer(annotated_frame, quality=90)

        if raw_buffer is None or pred_buffer is None:
            raise ValueError("image encoding failed")

        item_dir = os.path.join(
            IMAGE_STORAGE_DIR,
            inspection_id,
            "items"
        )
        os.makedirs(item_dir, exist_ok=True)
        raw_filename = f"{item_index}_raw.jpg"
        annotated_filename = f"{item_index}_pred.jpg"

        with open(os.path.join(item_dir, raw_filename), "wb") as output:
            output.write(raw_buffer.getvalue())

        with open(
                os.path.join(item_dir, annotated_filename),
                "wb") as output:
            output.write(pred_buffer.getvalue())

        result = update_item({
            "status": "completed",
            "request_id": request_id,
            "raw_filename": raw_filename,
            "annotated_filename": annotated_filename,
            "raw_url": f"/image-inspections/{inspection_id}/items/{item_index}/raw",
            "annotated_url": f"/image-inspections/{inspection_id}/items/{item_index}/annotated",
            "detections": detections
        })
        update_job()

        redis_client.publish(
            RESULT_CHANNEL,
            json.dumps({
                "type": "image_inference_result",
                "inspection_id": inspection_id,
                "item_index": item_index,
                "request_id": request_id,
                "status": result["status"],
                "detections": detections,
                "raw_url": result["raw_url"],
                "annotated_url": result["annotated_url"]
            })
        )

    except Exception as error:

        update_item({
            "status": "failed",
            "request_id": request_id,
            "error": str(error)
        })
        update_job()
        redis_client.publish(
            RESULT_CHANNEL,
            json.dumps({
                "type": "image_inference_result",
                "inspection_id": inspection_id,
                "item_index": item_index,
                "request_id": request_id,
                "status": "failed",
                "error": str(error)
            })
        )

        print(
            "Image inference failed:",
            str(error)
        )

# =========================================================
# INSPECTION LOOP
# =========================================================

def inspection_manager():

    print(
        "Inspection manager started"
    )

    while True:

        try:

            event = (
                inspection_queue.get()
            )

            if event.get("type") == "image_inference":
                process_image_event(event)
            else:
                process_event(event)

        except Exception as e:

            print(
                "Inspection error:",
                str(e)
            )

            send_alert(

                "INSPECTION_FAILURE",

                "HIGH",

                str(e)
            )

            time.sleep(1)

# =========================================================
# START THREADS
# =========================================================

def start_services():

    start_background_threads()

    threading.Thread(

        target=
            inspection_manager,

        daemon=True

    ).start()

# =========================================================
# BASLER CAMERA SOURCE
# Used instead of the V4L2 DeepStream pipeline when camera.source is "basler".
# Same model, grid, boxes, Redis keys and auto-capture as the probe above.
# =========================================================

def run_basler_capture():

    global YOLO_MODEL
    global latest_frame
    global latest_detections
    global camera_status
    global last_frame_time
    global last_latency
    global first_frame_received

    from basler_camera import BaslerCamera

    YOLO_MODEL, engine_path = prepare_secure_yolo_model()

    threading.Timer(
        5.0,
        lambda: cleanup_after_pipeline_loaded(engine_path)
    ).start()

    settings = CONFIG["camera"].get("basler", {})

    print("Basler camera source, settings:", settings)

    cam = BaslerCamera(settings)

    try:

        for frame in cam.frames():

            start_time = time.time()

            try:

                detections = infer_detections(
                    frame,
                    grid=get_active_grid()
                )

                with frame_lock:

                    latest_frame = frame.copy()

                    latest_detections = detections.copy()

                update_redis_frame(frame, detections)

                camera_status = "CONNECTED"

                first_frame_received = True

                last_frame_time = time.time()

                redis_client.set("camera_status", camera_status)

                maybe_trigger_auto_capture(detections)

                last_latency = round(
                    (time.time() - start_time) * 1000,
                    2
                )

                redis_client.set("inference_latency_ms", last_latency)

            except Exception as e:

                print(
                    "Frame processing error "
                    f"({type(e).__name__}):",
                    str(e)
                )
                traceback.print_exc()

    except KeyboardInterrupt:

        print("Shutdown requested")

    finally:

        cam.close()
        cleanup_after_pipeline_loaded(engine_path)


# =========================================================
# MAIN
# =========================================================

def main():

    print("\n")

    print(
        "================================="
    )

    print(
        " DeepStream Edge Worker"
    )

    print(
        "================================="
    )

    try:
        redis_client.delete(APPLIED_GRID_KEY)
    except redis.exceptions.RedisError as error:
        print("Could not reset applied grid status:", str(error))

    start_services()

    if CONFIG["camera"].get("source") == "basler":

        run_basler_capture()

        return

    pipeline = DeepStreamPipeline()

    try:

        pipeline.start()

    except KeyboardInterrupt:

        print(
            "Shutdown requested"
        )

    except Exception as e:

        print(
            "Fatal error:",
            str(e)
        )

        send_alert(

            "WORKER_FAILURE",

            "CRITICAL",

            str(e)
        )

    finally:

        try:

            pipeline.stop()

        except:
            pass

# =========================================================
# ENTRY
# =========================================================

if __name__ == "__main__":

    main()
