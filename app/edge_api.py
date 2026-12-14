import time
import base64
import json
import os
import uuid

from flask import (
    Flask,
    Response,
    jsonify,
    request,
    send_file
)
from werkzeug.utils import secure_filename

from redis_manager import (
    redis_manager
)
from config import BASE_DIR, QUEUE_NAME
from model_registry import (
    DEFAULT_MODEL,
    DEFAULT_GRID,
    MODEL_REGISTRY,
    resolve_model_selection
)

# =========================================================
# FLASK APP
# =========================================================

app = Flask(__name__)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
IMAGE_JOB_PREFIX = "gdd:image_inspection:"
IMAGE_STORAGE_DIR = os.path.join(BASE_DIR, "image_inspections")
ACTIVE_GRID_KEY = "active_inference_grid"
APPLIED_GRID_KEY = "applied_inference_grid"
ACTIVE_MODEL_KEY = "active_inference_model"
os.makedirs(IMAGE_STORAGE_DIR, exist_ok=True)

# Snowflake IDs are unsigned 64-bit integers (e.g. site_id/line_id/edge_device_id
# in edge_config.json, and inspection IDs assigned by the Central API).
SNOWFLAKE_MAX = (1 << 64) - 1


def is_valid_snowflake_id(value):

    return (
        bool(value)
        and value.isdigit()
        and 0 < int(value) <= SNOWFLAKE_MAX
    )


def validate_grid(grid):

    if not isinstance(grid, dict):
        return None

    rows = grid.get("rows")
    columns = grid.get("columns")

    if any(
            not isinstance(size, int) or isinstance(size, bool) or size < 0
            for size in (rows, columns)):
        return None

    if (rows == 0) != (columns == 0):
        return None

    return {
        "rows": rows,
        "columns": columns
    }


def image_job_key(inspection_id):

    return f"{IMAGE_JOB_PREFIX}{inspection_id}"


def image_item_key(inspection_id, index):

    return f"{image_job_key(inspection_id)}:item:{index}"


def redis_json(key):

    value = redis_manager.redis_client.get(key)

    if value is None:
        return None

    if isinstance(value, bytes):
        value = value.decode("utf-8")

    return json.loads(value)


def save_image_job(inspection_id, job):

    redis_manager.redis_client.set(
        image_job_key(inspection_id),
        json.dumps(job)
    )


def save_image_item(inspection_id, index, item):

    redis_manager.redis_client.set(
        image_item_key(inspection_id, index),
        json.dumps(item)
    )


def image_item_response(inspection_id, item):

    response = {
        "inspection_id": inspection_id,
        "index": item["index"],
        "filename": item["filename"],
        "status": item["status"]
    }

    for field in (
            "request_id",
            "raw_url",
            "annotated_url",
            "detections",
            "error"):

        if field in item:
            response[field] = item[field]

    return response


def get_image_job_or_404(inspection_id):

    job = redis_json(image_job_key(inspection_id))

    if job is None:
        return None, jsonify({
            "error": "image inspection job not found",
            "inspection_id": inspection_id
        }), 404

    return job, None, None


@app.route("/image-inspections", methods=["POST"])
def create_image_inspection():

    inspection_id = request.form.get("inspection_id", "").strip()
    files = request.files.getlist("images")

    if not is_valid_snowflake_id(inspection_id):
        return jsonify({
            "error": "inspection_id is required and must be a valid snowflake ID"
        }), 400

    if redis_manager.redis_client.exists(
            image_job_key(inspection_id)):
        return jsonify({
            "error": "image inspection already exists",
            "inspection_id": inspection_id
        }), 409

    if not files or any(not file.filename for file in files):
        return jsonify({
            "error": "at least one image file is required in the images field"
        }), 400

    invalid_files = []

    for file in files:
        extension = os.path.splitext(file.filename)[1].lower()

        if extension not in IMAGE_EXTENSIONS:
            invalid_files.append(file.filename)

    if invalid_files:
        return jsonify({
            "error": "unsupported image file extension",
            "allowed_extensions": sorted(IMAGE_EXTENSIONS),
            "files": invalid_files
        }), 415

    files = sorted(files, key=lambda file: file.filename.lower())
    job_dir = os.path.join(IMAGE_STORAGE_DIR, inspection_id, "items")
    os.makedirs(job_dir, exist_ok=True)
    items = []

    for index, file in enumerate(files):
        filename = secure_filename(file.filename)

        if not filename:
            return jsonify({
                "error": "invalid image filename",
                "filename": file.filename
            }), 400

        input_path = os.path.join(job_dir, f"{index}_{filename}")
        file.save(input_path)
        item = {
            "index": index,
            "filename": filename,
            "status": "queued",
            "input_key": input_path
        }
        save_image_item(inspection_id, index, item)
        items.append({
            "index": index,
            "filename": filename,
            "status": "queued"
        })

    job = {
        "inspection_id": inspection_id,
        "status": "active",
        "total": len(items),
        "completed": 0,
        "processing": 0,
        "failed": 0,
        "current_index": None
    }
    save_image_job(inspection_id, job)

    return jsonify({
        "inspection_id": inspection_id,
        "total": len(items),
        "items": items
    }), 201


@app.route("/image-inspections/<inspection_id>/items/<int:index>/infer", methods=["POST"])
def infer_image_item(inspection_id, index):

    job, error_response, error_status = get_image_job_or_404(inspection_id)

    if error_response is not None:
        return error_response, error_status

    item = redis_json(image_item_key(inspection_id, index))

    if item is None:
        return jsonify({
            "error": "image item not found",
            "inspection_id": inspection_id,
            "index": index
        }), 404

    body = request.get_json(silent=True) or {}
    event = {
        "type": "image_inference",
        "inspection_id": inspection_id,
        "item_index": index,
        "request_id": body.get("request_id") or str(uuid.uuid4()),
        "input_key": item["input_key"],
        "filename": item["filename"]
    }
    if "grid" in body:
        grid = validate_grid(body["grid"])
        if grid is None:
            return jsonify({
                "error": "grid must have non-negative integer rows and columns, "
                         "with both set to zero or both positive"
            }), 400
        event["grid"] = grid
    if "model" in body or "task" in body:
        try:
            event["model_selection"] = resolve_model_selection(body)
        except ValueError as error:
            return jsonify({"error": str(error)}), 400

    request_id = event["request_id"]

    item.update({
        "status": "processing",
        "request_id": request_id
    })
    save_image_item(inspection_id, index, item)
    job.update({
        "current_index": index,
        "processing": sum(
            1 for item_index in range(job["total"])
            if (redis_json(image_item_key(inspection_id, item_index)) or {}).get("status") == "processing"
        )
    })
    save_image_job(inspection_id, job)

    redis_manager.redis_client.rpush(QUEUE_NAME, json.dumps(event))

    return jsonify({
        "inspection_id": inspection_id,
        "index": index,
        "request_id": request_id,
        "status": "processing"
    }), 202


@app.route("/grid", methods=["POST"])
def set_live_grid():

    grid = validate_grid(request.get_json(silent=True))
    if grid is None:
        return jsonify({
            "error": "grid must have non-negative integer rows and columns, "
                     "with both set to zero or both positive"
        }), 400

    redis_manager.redis_client.set(
        ACTIVE_GRID_KEY,
        json.dumps(grid)
    )
    return jsonify({
        "grid": grid
    })


@app.route("/grid", methods=["GET"])
def get_live_grid():

    grid = redis_json(ACTIVE_GRID_KEY)
    if grid is None:
        grid = DEFAULT_GRID

    normalized_grid = validate_grid(grid)
    if normalized_grid is None:
        return jsonify({
            "error": "stored grid must have non-negative integer rows and columns, "
                     "with both set to zero or both positive"
        }), 500

    applied_grid = redis_json(APPLIED_GRID_KEY)
    return jsonify({
        "grid": normalized_grid,
        "applied": applied_grid,
        "applied_to_current_selection": (
            (applied_grid or {}).get("grid") == normalized_grid
        )
    })


@app.route("/models", methods=["GET"])
def list_models():

    return jsonify({
        "models": [
            {
                "model": model_id,
                "task": definition["task"]
            }
            for model_id, definition in MODEL_REGISTRY.items()
        ],
        "active": resolve_model_selection(
            redis_json(ACTIVE_MODEL_KEY) or {"model": DEFAULT_MODEL}
        )
    })


@app.route("/model", methods=["POST"])
def set_active_model():

    try:
        selection = resolve_model_selection(request.get_json(silent=True))
    except ValueError as error:
        return jsonify({"error": str(error)}), 400

    redis_manager.redis_client.set(
        ACTIVE_MODEL_KEY,
        json.dumps(selection)
    )
    return jsonify(selection)


@app.route("/image-inspections/<inspection_id>/items/<int:index>", methods=["GET"])
def get_image_item(inspection_id, index):

    job, error_response, error_status = get_image_job_or_404(inspection_id)

    if error_response is not None:
        return error_response, error_status

    item = redis_json(image_item_key(inspection_id, index))

    if item is None:
        return jsonify({
            "error": "image item not found",
            "inspection_id": inspection_id,
            "index": index
        }), 404

    return jsonify(image_item_response(inspection_id, item))


@app.route("/image-inspections/<inspection_id>", methods=["GET"])
def get_image_job(inspection_id):

    job, error_response, error_status = get_image_job_or_404(inspection_id)

    if error_response is not None:
        return error_response, error_status

    return jsonify(job)


@app.route("/image-inspections/<inspection_id>/items", methods=["GET"])
def get_all_image_items(inspection_id):

    job, error_response, error_status = get_image_job_or_404(inspection_id)

    if error_response is not None:
        return error_response, error_status

    items = []

    for index in range(job["total"]):
        item = redis_json(image_item_key(inspection_id, index))

        if item is not None:
            items.append(image_item_response(inspection_id, item))

    return jsonify({
        "inspection_id": inspection_id,
        "total": job["total"],
        "items": items
    })


def image_file_response(inspection_id, index, filename):

    path = os.path.join(
        IMAGE_STORAGE_DIR,
        inspection_id,
        "items",
        filename
    )

    if not os.path.isfile(path):
        return Response(status=404)

    return send_file(path, mimetype="image/jpeg")


@app.route("/image-inspections/<inspection_id>/items/<int:index>/raw")
def image_item_raw(inspection_id, index):

    item = redis_json(image_item_key(inspection_id, index))

    if item is None:
        return Response(status=404)

    return image_file_response(
        inspection_id,
        index,
        item.get(
            "raw_filename",
            f"{index}_{item['filename']}"
        )
    )


@app.route("/image-inspections/<inspection_id>/items/<int:index>/annotated")
def image_item_annotated(inspection_id, index):

    item = redis_json(image_item_key(inspection_id, index))

    if item is None or "annotated_filename" not in item:
        return Response(status=404)

    return image_file_response(
        inspection_id,
        index,
        item["annotated_filename"]
    )

# =========================================================
# MJPEG STREAM
# =========================================================

def mjpeg_generator():

    while True:

        try:

            frame_bytes = (
                redis_manager
                .get_latest_frame()
            )

            print(

                "DEBUG mjpeg_generator: frame_bytes is",

                "None" if frame_bytes is None
                else f"{len(frame_bytes)} bytes"
            )

            if frame_bytes is None:

                time.sleep(0.05)

                continue

            yield (

                b"--frame\r\n"

                b"Content-Type: image/jpeg\r\n\r\n"

                + frame_bytes +

                b"\r\n"
            )

        except Exception as e:

            print(
                "Stream error:",
                str(e)
            )

            time.sleep(0.1)

# =========================================================
# VIDEO FEED
# =========================================================

@app.route("/video_feed")
def video_feed():

    return Response(

        mjpeg_generator(),

        mimetype=
        "multipart/x-mixed-replace; boundary=frame"
    )

# =========================================================
# LIVE DETECTIONS STREAM (Defect Analysis requirement)
# A true continuous MJPEG stream, same as /video_feed, but each
# frame's multipart headers also carry the current detection state
# (X-Defect-Detected, X-Detections) -- so a single streaming
# connection gives the frontend the boxed live video AND the live
# detection signal together, in real time, with no separate polling
# loop required.
# =========================================================

def live_detections_generator():

    while True:

        try:

            frame_bytes = (
                redis_manager
                .get_latest_frame_annotated()
            )

            if frame_bytes is None:

                time.sleep(0.05)

                continue

            active = (
                redis_manager
                .get_live_detection_active()
            )

            detections = (
                redis_manager
                .get_live_detections()
            )

            detections_header = (
                json.dumps(detections)
                .encode("utf-8")
            )

            yield (

                b"--frame\r\n"

                b"Content-Type: image/jpeg\r\n"

                + b"X-Defect-Detected: "
                + (b"true" if active else b"false")
                + b"\r\n"

                + b"X-Detections: "
                + detections_header
                + b"\r\n\r\n"

                + frame_bytes +

                b"\r\n"
            )

        except Exception as e:

            print(
                "Live detections stream error:",
                str(e)
            )

            time.sleep(0.1)


@app.route("/live_detections")
def live_detections():

    return Response(

        live_detections_generator(),

        content_type=
        "multipart/x-mixed-replace; boundary=frame"
    )

# =========================================================
# LIVE FRAME (single image)
# Serves the current annotated (boxed) frame as a plain JPEG image --
# referenced by URL from /live_detections_status's frame_url field,
# instead of embedding the image as base64 in the JSON response.
# =========================================================

@app.route("/live_frame.jpg")
def live_frame():

    frame_bytes = (
        redis_manager
        .get_latest_frame_annotated()
    )

    if frame_bytes is None:

        return Response(
            status=404
        )

    return Response(

        frame_bytes,

        mimetype=
        "image/jpeg"
    )

# =========================================================
# LIVE DETECTIONS STATUS (JSON, one-shot)
# Kept as a separate lightweight endpoint for callers that just want
# a single current status check (e.g. a dashboard tile) without
# opening a continuous streaming connection like /live_detections.
# =========================================================

@app.route("/live_detections_status")
def live_detections_status():

    try:

        active = (
            redis_manager
            .get_live_detection_active()
        )

        detections = (
            redis_manager
            .get_live_detections()
        )

        response = {

            "defect_detected":
                active,

            "detections":
                detections,

            "frame_url":
                None
        }

        frame_bytes = (
            redis_manager
            .get_latest_frame_annotated()
        )

        if frame_bytes:

            # Cache-busting query param so the frontend gets a fresh
            # image every call instead of a browser-cached stale one --
            # each call to this endpoint corresponds to a specific
            # moment, and the frame behind /live_frame.jpg keeps
            # changing underneath the same URL.
            response["frame_url"] = (
                f"/live_frame.jpg?t={int(time.time() * 1000)}"
            )

        return jsonify(response)

    except Exception as e:

        return jsonify({

            "defect_detected":
                False,

            "detections":
                [],

            "frame_url":
                None,

            "error":
                str(e)
        })

# =========================================================
# STATUS
# =========================================================

@app.route("/status")
def status():

    try:

        camera_status = (
            redis_manager
            .get_camera_status()
        )

        return jsonify({

            "camera":
                camera_status
                == "CONNECTED",

            "camera_status":
                camera_status
        })

    except Exception as e:

        return jsonify({

            "camera":
                False,

            "error":
                str(e)
        })

# =========================================================
# HEALTH
# =========================================================

@app.route("/health")
def health():

    try:

        metrics = (
            redis_manager
            .get_metrics()
        )

        latency = (
            redis_manager
            .get_latency()
        )

        camera = (
            redis_manager
            .get_camera_status()
        )

        return jsonify({

            "service":
                "edge_api",

            "status":
                "healthy",

            "camera_status":
                camera,

            "latency_ms":
                latency,

            "metrics":
                metrics
        })

    except Exception as e:

        return jsonify({

            "service":
                "edge_api",

            "status":
                "unhealthy",

            "error":
                str(e)
        }), 500

# =========================================================
# METRICS
# =========================================================

@app.route("/metrics")
def metrics():

    try:

        return jsonify(

            redis_manager
            .get_metrics()
        )

    except Exception as e:

        return jsonify({

            "error":
                str(e)
        })

# =========================================================
# CAMERA
# =========================================================

@app.route("/camera")
def camera():

    try:

        return jsonify({

            "status":

                redis_manager
                .get_camera_status()
        })

    except Exception as e:

        return jsonify({

            "status":
                "UNKNOWN",

            "error":
                str(e)
        })

# =========================================================
# LATENCY
# =========================================================

@app.route("/latency")
def latency():

    try:

        return jsonify({

            "latency_ms":

                redis_manager
                .get_latency()
        })

    except Exception as e:

        return jsonify({

            "latency_ms":
                0,

            "error":
                str(e)
        })

# =========================================================
# REDIS STATUS
# =========================================================

@app.route("/redis")
def redis_status():

    try:

        return jsonify({

            "connected":

                redis_manager
                .ping()
        })

    except Exception as e:

        return jsonify({

            "connected":
                False,

            "error":
                str(e)
        })

# =========================================================
# PING
# =========================================================

@app.route("/ping")
def ping():

    return jsonify({

        "status":
            "ok",

        "timestamp":
            int(time.time())
    })

# =========================================================
# HOME
# =========================================================

@app.route("/")
def home():

    return jsonify({

        "service":
            "GDD Edge API",

        "version":
            "1.0.0",

        "routes": [

            "/video_feed",
            "/live_detections",
            "/live_detections_status",
            "/live_frame.jpg",
            "/grid (GET, POST)",
            "/models (GET)",
            "/model (POST)",
            "/image-inspections",
            "/image-inspections/{inspection_id}",
            "/image-inspections/{inspection_id}/items",
            "/image-inspections/{inspection_id}/items/{index}",
            "/image-inspections/{inspection_id}/items/{index}/infer",
            "/status",
            "/health",
            "/metrics",
            "/camera",
            "/latency",
            "/redis",
            "/ping"
        ]
    })

# =========================================================
# MAIN
# =========================================================

if __name__ == "__main__":

    print(
        "================================="
    )

    print(
        "GDD Edge API Started"
    )

    print(
        "Port: 5007"
    )

    print(
        "================================="
    )

    app.run(

        host="0.0.0.0",

        port=5007,

        threaded=True
    )
#12