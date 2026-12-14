# GDD Edge Application - Complete Deployment & Run Guide

## 1. System Architecture

```text
RTSP Camera
    ↓
DeepStream 7.1 (Jetson Orin NX)
    ↓
YOLOv8 Model Inference
    ↓
Defect Detection
    ↓
Redis
    ↓
Flask Edge API
    ↓
Central Server
    ↓
MinIO Storage
```

---

# 2. Hardware Requirements

## Edge Device

* Jetson Orin NX
* JetPack 6.x
* DeepStream 7.1
* CUDA 12.x
* TensorRT
* Docker

## Central Server

* Windows Laptop
* Redis
* MinIO
* Central Flask API

---

# 3. Central Server Setup

## Redis

Verify Redis Container

```cmd
docker ps
```

Expected:

```text
redis_server
0.0.0.0:6379->6379
```

---

## MinIO

Verify MinIO Container

```cmd
docker ps
```

Expected:

```text
minio_server
0.0.0.0:9000->9000
0.0.0.0:9001->9001
```

### MinIO Credentials

```text
MINIO_ROOT_USER=minioadmin
MINIO_ROOT_PASSWORD=minioadmin
```

### MinIO URLs

API:

```text
http://192.168.1.231:9000
```

Console:

```text
http://192.168.1.231:9001
```

---

# 4. DeepStream Docker

## Verify Container

```bash
docker ps
```

Expected:

```text
CONTAINER ID   IMAGE
d4185744cf29  nvcr.io/nvidia/deepstream:7.1-triton-multiarch
```

---

## Start DeepStream Container

```bash
docker start d4185744cf29
```

---

## Enter DeepStream Container

```bash
docker exec -it d4185744cf29 bash
```

---

## Make Container Auto Start

```bash
docker update \
--restart unless-stopped \
d4185744cf29
```

Verify:

```bash
docker inspect d4185744cf29 | grep RestartPolicy -A 5
```

Expected:

```text
unless-stopped
```

---

# 5. Copy Project From Docker

If application is inside Docker:

```bash
docker cp \
d4185744cf29:/workspace/gdd \
/home/nvidia/Desktop/GDD/edge-VM/
```

Verify:

```bash
ls -l \
/home/nvidia/Desktop/GDD/edge-VM/
```

---

# 6. Project Structure

```text
/workspace/gdd/

├── app/
│   ├── deepstream_worker.py
│   ├── edge_api.py
│   ├── config.py
│   ├── redis_manager.py
│   ├── minio_client.py
│   ├── alert_manager.py
│   ├── health_monitor.py
│
├── configs/
│   ├── edge_config.json
│   ├── deepstream_yolo.txt
│   └── config_infer_primary_yolo.txt
│
├── models/
│   ├── best_exp22_v2.onnx
│   ├── best_exp22_v2.engine
│   └── labels.txt
│
├── buffer/
│
├── logs/
│
├── scripts/
│
├── Dockerfile
├── requirements.txt
└── docker-compose.yml
```

---

# 7. Verify Dependencies

```bash
cd /workspace/gdd/app

python3 -c "import pyds; print('PYDS OK')"

python3 -c "from gi.repository import Gst; print('GST OK')"

python3 -c "import redis; print('REDIS OK')"

python3 -c "import boto3; print('BOTO3 OK')"

python3 -c "import flask; print('FLASK OK')"
```

Expected:

```text
PYDS OK
GST OK
REDIS OK
BOTO3 OK
FLASK OK
```

---

# 8. Verify RTSP Camera

```bash
gst-launch-1.0 \
rtspsrc location=rtsp://admin:admin@192.168.1.129:554/stream/main latency=500 \
! decodebin \
! fakesink
```

Expected:

```text
PLAYING
```

---

# 9. Verify DeepStream

```bash
deepstream-app --version-all
```

Expected:

```text
DeepStream 7.1
TensorRT
CUDA
```

---

# 10. Verify YOLO Model

```bash
ls -lh /workspace/gdd/models/
```

Expected:

```text
best_exp22_v2.onnx
best_exp22_v2.engine
labels.txt
```

---

# 11. Verify Redis Connectivity

```bash
python3 - << EOF
import redis

r = redis.Redis(
    host="192.168.1.231",
    port=6379
)

print(r.ping())
EOF
```

Expected:

```text
True
```

---

# 12. Verify MinIO Connectivity

```bash
python3 - << EOF
import boto3

client = boto3.client(
    "s3",
    endpoint_url="http://192.168.1.231:9000",
    aws_access_key_id="minioadmin",
    aws_secret_access_key="minioadmin",
    region_name="us-east-1"
)

print(client.list_buckets())
EOF
```

Expected:

```text
Buckets listed
```

---

# 13. Start Edge API

Open Terminal 1

```bash
cd /workspace/gdd/app

python3 edge_api.py
```

Expected:

```text
=================================
GDD Edge API Started
Port: 5005
=================================
```

---

# 14. Verify Edge API

Open Browser

```text
http://<JETSON_IP>:5005/ping
```

Expected:

```json
{
  "status":"ok"
}
```

---

# 15. Start DeepStream Worker

Open Terminal 2

```bash
cd /workspace/gdd/app

python3 deepstream_worker.py
```

Expected:

```text
=================================
DeepStream Edge Worker
=================================

Creating DeepStream pipeline

Streammux->PGIE: True
PGIE->NvVideoConvert: True
Caps->OSD: True
OSD->Sink: True

Pipeline linked

Pad probe attached

Pipeline State Return:
GST_STATE_CHANGE_ASYNC

Current State:
GST_STATE_PLAYING
```

---

# 16. Verify APIs

```text
http://<JETSON_IP>:5005/health
```

```text
http://<JETSON_IP>:5005/status
```

```text
http://<JETSON_IP>:5005/camera
```

```text
http://<JETSON_IP>:5005/metrics
```

```text
http://<JETSON_IP>:5005/latency
```

---

# 17. Verify Video Feed

```text
http://<JETSON_IP>:5005/video_feed
```

Expected:

```text
Live MJPEG Stream
```

---

# 18. Verify Central APIs

```text
GET /api/v1/edge/health/status
GET /api/v1/edge/health/camera
GET /api/v1/edge/health/cpu
GET /api/v1/edge/health/gpu
GET /api/v1/edge/health/disk
GET /api/v1/edge/health/inference
```

Expected:

```text
200 OK
```

---

# 19. Daily Startup Procedure

## Step 1

Start Redis & MinIO on Central Laptop

```cmd
docker start redis_server
docker start minio_server
```

---

## Step 2

Verify DeepStream Container

```bash
docker ps
```

If stopped:

```bash
docker start d4185744cf29
```

---

## Step 3

Start Edge API

```bash
cd /workspace/gdd/app

python3 edge_api.py
```

---

## Step 4

Start DeepStream Worker

```bash
cd /workspace/gdd/app

python3 deepstream_worker.py
```

---

## Step 5

Verify

```text
http://<JETSON_IP>:5005/health
```

```text
http://<JETSON_IP>:5005/video_feed
```

If both work successfully, the complete GDD Edge Inspection System is operational.
