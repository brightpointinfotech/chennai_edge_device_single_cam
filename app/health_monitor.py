import math
import time
import threading
import requests
import psutil

from config import (
    EDGE_DEVICE_ID,
    SITE_ID,
    LINE_ID,
    HEALTH_API,
    HEALTH_INTERVAL
)

from redis_manager import (
    redis_manager
)

from alert_manager import (
    alert_manager
)

# =========================================================
# TEMPERATURE
# =========================================================

def read_temp(zone):

    try:

        with open(
            f"/sys/class/thermal/"
            f"thermal_zone{zone}/temp",
            "r"
        ) as f:

            return round(
                int(f.read()) / 1000,
                2
            )

    except:

        return 0

# =========================================================
# SAFE NUMBER
# =========================================================

def safe_number(value):

    if value is None:
        return 0

    if isinstance(value, float):

        if math.isnan(value):
            return 0

    return value

# =========================================================
# HEALTH MONITOR
# =========================================================

class HealthMonitor:

    def __init__(self):

        self.running = False

    # =====================================================
    # COLLECT
    # =====================================================

    def collect_metrics(self):

        try:

            cpu_usage = round(
                psutil.cpu_percent(
                    interval=1
                ),
                2
            )

        except:

            cpu_usage = 0

        try:

            ram_usage = round(
                psutil.virtual_memory().percent,
                2
            )

        except:

            ram_usage = 0

        try:

            disk = psutil.disk_usage("/")

            disk_free = round(
                100 - disk.percent,
                2
            )

        except:

            disk_free = 0

        cpu_temp = read_temp(0)
        gpu_temp = read_temp(1)

        camera_status = (
            redis_manager
            .get_camera_status()
        )

        latency_ms = (
            redis_manager
            .get_latency()
        )

        metrics = {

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
                    ram_usage
                ),

            "gpu_temperature_c":
                safe_number(
                    gpu_temp
                ),

            "disk_free_percent":
                safe_number(
                    disk_free
                ),

            "inference_latency_ms":
                safe_number(
                    latency_ms
                )
        }

        return metrics

    # =====================================================
    # ALERTS
    # =====================================================

    def process_alerts(
            self,
            metrics):

        try:

            gpu_temp = metrics[
                "gpu_temperature_c"
            ]

            disk_free = metrics[
                "disk_free_percent"
            ]

            camera_status = metrics[
                "camera_status"
            ]

            # GPU

            if gpu_temp > 80:

                alert_manager.gpu_overheat(
                    gpu_temp
                )

            else:

                alert_manager.gpu_normal()

            # DISK

            if disk_free < 10:

                alert_manager.disk_low(
                    disk_free
                )

            else:

                alert_manager.disk_normal()

            # CAMERA

            if camera_status != "CONNECTED":

                alert_manager.camera_offline()

            else:

                alert_manager.camera_restored()

        except Exception as e:

            print(
                "Alert processing error:",
                str(e)
            )

    # =====================================================
    # SEND HEALTH
    # =====================================================

    def send_health(
            self,
            metrics):

        try:

            response = requests.post(

                HEALTH_API,

                json=metrics,

                timeout=5
            )

            if response.status_code in [
                200,
                201
            ]:

                print(
                    "[HEALTH] sent"
                )

                return True

        except Exception as e:

            print(
                "[HEALTH ERROR]",
                str(e)
            )

        return False

    # =====================================================
    # LOOP
    # =====================================================

    def run(self):

        self.running = True

        print(
            "Health monitor started"
        )

        while self.running:

            try:

                metrics = (
                    self.collect_metrics()
                )

                redis_manager.update_metrics(
                    metrics
                )

                self.process_alerts(
                    metrics
                )

                self.send_health(
                    metrics
                )

            except Exception as e:

                print(
                    "Health monitor error:",
                    str(e)
                )

            time.sleep(
                HEALTH_INTERVAL
            )

    # =====================================================
    # START
    # =====================================================

    def start(self):

        threading.Thread(

            target=self.run,

            daemon=True

        ).start()

# =========================================================
# SINGLETON
# =========================================================

health_monitor = HealthMonitor()

# =========================================================
# TEST
# =========================================================

if __name__ == "__main__":

    health_monitor.start()

    while True:

        time.sleep(1)