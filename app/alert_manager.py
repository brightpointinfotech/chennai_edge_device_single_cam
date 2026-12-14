
import uuid
import time
import requests

from datetime import datetime

from config import (
    ALERT_API,
    API_KEY,
    SITE_ID,
    LINE_ID,
    EDGE_DEVICE_ID,
    ALERT_TIMEOUT,
    ALERT_RETRY
)

# =========================================================
# ALERT MANAGER
# =========================================================

class AlertManager:

    def __init__(self):

        self.active_alerts = {}

    # =====================================================
    # SEND ALERT
    # =====================================================

    def send_alert(
            self,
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

        headers = {

            "Content-Type":
                "application/json",

            "X-API-Key":
                API_KEY
        }

        for attempt in range(ALERT_RETRY):

            try:

                response = requests.post(

                    ALERT_API,

                    json=payload,

                    headers=headers,

                    timeout=ALERT_TIMEOUT
                )

                if response.status_code in [
                    200,
                    201
                ]:

                    print(
                        f"[ALERT SENT] "
                        f"{alert_type}"
                    )

                    return True

            except Exception as e:

                print(
                    f"Alert error: "
                    f"{str(e)}"
                )

            time.sleep(1)

        return False

    # =====================================================
    # SEND ONCE
    # =====================================================

    def send_once(
            self,
            key,
            alert_type,
            severity,
            message):

        if self.active_alerts.get(key):

            return

        success = self.send_alert(

            alert_type,
            severity,
            message
        )

        if success:

            self.active_alerts[key] = True

    # =====================================================
    # CLEAR ALERT
    # =====================================================

    def clear_alert(
            self,
            key):

        if key in self.active_alerts:

            del self.active_alerts[key]

    # =====================================================
    # CAMERA
    # =====================================================

    def camera_offline(self):

        self.send_once(

            "camera",

            "CAMERA_OFFLINE",

            "CRITICAL",

            "Camera stream disconnected"
        )

    def camera_restored(self):

        if "camera" in self.active_alerts:

            self.send_alert(

                "CAMERA_RESTORED",

                "INFO",

                "Camera stream restored"
            )

            self.clear_alert(
                "camera"
            )

    # =====================================================
    # REDIS
    # =====================================================

    def redis_offline(self):

        self.send_once(

            "redis",

            "REDIS_OFFLINE",

            "CRITICAL",

            "Redis connection lost"
        )

    def redis_restored(self):

        if "redis" in self.active_alerts:

            self.send_alert(

                "REDIS_RESTORED",

                "INFO",

                "Redis connection restored"
            )

            self.clear_alert(
                "redis"
            )

    # =====================================================
    # MINIO
    # =====================================================

    def minio_offline(self):

        self.send_once(

            "minio",

            "MINIO_OFFLINE",

            "CRITICAL",

            "MinIO connection lost"
        )

    def minio_restored(self):

        if "minio" in self.active_alerts:

            self.send_alert(

                "MINIO_RESTORED",

                "INFO",

                "MinIO connection restored"
            )

            self.clear_alert(
                "minio"
            )

    # =====================================================
    # INFERENCE FAILURE
    # =====================================================

    def inference_failure(
            self,
            error):

        self.send_alert(

            "INFERENCE_FAILURE",

            "HIGH",

            str(error)
        )

    # =====================================================
    # PIPELINE FAILURE
    # =====================================================

    def pipeline_failure(
            self,
            error):

        self.send_alert(

            "PIPELINE_FAILURE",

            "CRITICAL",

            str(error)
        )

    # =====================================================
    # WORKER FAILURE
    # =====================================================

    def worker_failure(
            self,
            error):

        self.send_alert(

            "WORKER_FAILURE",

            "CRITICAL",

            str(error)
        )

    # =====================================================
    # GPU OVERHEAT
    # =====================================================

    def gpu_overheat(
            self,
            temperature):

        self.send_once(

            "gpu",

            "GPU_OVERHEAT",

            "HIGH",

            f"GPU temperature "
            f"{temperature}C"
        )

    def gpu_normal(self):

        if "gpu" in self.active_alerts:

            self.send_alert(

                "GPU_NORMAL",

                "INFO",

                "GPU temperature normal"
            )

            self.clear_alert(
                "gpu"
            )

    # =====================================================
    # DISK LOW
    # =====================================================

    def disk_low(
            self,
            free_percent):

        self.send_once(

            "disk",

            "DISK_LOW",

            "HIGH",

            f"Disk free "
            f"{free_percent}%"
        )

    def disk_normal(self):

        if "disk" in self.active_alerts:

            self.send_alert(

                "DISK_NORMAL",

                "INFO",

                "Disk usage normal"
            )

            self.clear_alert(
                "disk"
            )

# =========================================================
# SINGLETON
# =========================================================

alert_manager = AlertManager()

# =========================================================
# TEST
# =========================================================

if __name__ == "__main__":

    alert_manager.send_alert(

        "TEST_ALERT",

        "INFO",

        "Alert manager test"
    )