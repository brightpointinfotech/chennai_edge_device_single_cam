import json
import time
import threading
import redis

from config import (
    REDIS_HOST,
    REDIS_PORT,
    QUEUE_NAME,
    RESULT_CHANNEL
)

# =========================================================
# REDIS MANAGER
# =========================================================

class RedisManager:

    def __init__(self):

        self.redis_client = redis.Redis(
            host=REDIS_HOST,
            port=REDIS_PORT,
            decode_responses=False
        )

    # =====================================================
    # CONNECTION
    # =====================================================

    def ping(self):

        try:

            return self.redis_client.ping()

        except:

            return False

    # =====================================================
    # WAIT EVENT
    # =====================================================

    def wait_for_event(self):

        try:

            result = self.redis_client.blpop(
                QUEUE_NAME,
                0
            )

            if result is None:
                return None

            _, msg = result

            if isinstance(msg, bytes):
                msg = msg.decode()

            return json.loads(msg)

        except Exception as e:

            print(
                "Redis wait error:",
                str(e)
            )

            time.sleep(2)

            return None

    # =====================================================
    # PUBLISH RESULT
    # =====================================================

    def publish_result(
            self,
            payload):

        try:

            self.redis_client.publish(

                RESULT_CHANNEL,

                json.dumps(payload)
            )

            return True

        except Exception as e:

            print(
                "Publish error:",
                str(e)
            )

            return False

    # =====================================================
    # FRAME STORAGE
    # =====================================================

    def set_latest_frame(
            self,
            frame_bytes):

        try:

            self.redis_client.setex(

                "latest_frame",

                10,

                frame_bytes
            )

        except Exception as e:

            print(
                "Set frame error:",
                str(e)
            )

    def get_latest_frame(self):

        try:

            return self.redis_client.get(
                "latest_frame"
            )

        except Exception:

            return None

    def get_latest_frame_annotated(self):
        """
        Returns the frame WITH bounding boxes drawn on it -- used only
        by /live_detections, kept separate from get_latest_frame() so
        /video_feed can remain the plain, un-annotated raw stream.
        """

        try:

            return self.redis_client.get(
                "latest_frame_annotated"
            )

        except Exception:

            return None

    def get_latest_annotated_frame(self):
        """
        Alias with word order swapped -- some callers use this namef
        instead of get_latest_frame_annotated(). Keeps both names
        working so a naming mismatch here can never silently break
        the live_detections stream again.
        """

        return self.get_latest_frame_annotated()

    # =====================================================
    # CAMERA STATUS
    # =====================================================

    def set_camera_status(
            self,
            status):

        try:

            self.redis_client.set(

                "camera_status",

                status
            )

        except Exception as e:

            print(
                "Camera status error:",
                str(e)
            )

    def get_camera_status(self):

        try:

            value = self.redis_client.get(
                "camera_status"
            )

            if value is None:
                return "UNKNOWN"

            if isinstance(
                    value,
                    bytes):

                value = value.decode()

            return value

        except:

            return "UNKNOWN"

    # =====================================================
    # LATENCY
    # =====================================================

    def set_latency(
            self,
            latency_ms):

        try:

            self.redis_client.set(

                "inference_latency_ms",

                latency_ms
            )

        except Exception as e:

            print(
                "Latency error:",
                str(e)
            )

    def get_latency(self):

        try:

            value = self.redis_client.get(
                "inference_latency_ms"
            )

            if value is None:
                return 0

            if isinstance(
                    value,
                    bytes):

                value = value.decode()

            return float(value)

        except:

            return 0

    # =====================================================
    # METRICS
    # =====================================================

    def update_metrics(
            self,
            metrics):

        try:

            self.redis_client.set(

                "edge_metrics",

                json.dumps(metrics)
            )

        except Exception as e:

            print(
                "Metrics error:",
                str(e)
            )

    def get_metrics(self):

        try:

            value = self.redis_client.get(
                "edge_metrics"
            )

            if value is None:
                return {}

            if isinstance(
                    value,
                    bytes):

                value = value.decode()

            return json.loads(value)

        except:

            return {}

    # =====================================================
    # LIVE DETECTION STATE (Defect Analysis requirement)
    # Powers the live feed's beep sound, red border, and blinking
    # "Defect Detected" text -- reflects what the AI is seeing RIGHT
    # NOW, independent of whether a capture/upload has completed.
    # Written by deepstream_worker.py with a short TTL (2s) so a
    # stalled/crashed worker doesn't leave a stale "detected" flag.
    # =====================================================

    def get_live_detection_active(self):

        try:

            value = self.redis_client.get(
                "live_detection_active"
            )

            if value is None:
                return False

            if isinstance(
                    value,
                    bytes):

                value = value.decode()

            return value == "1"

        except:

            return False

    def get_live_detections(self):

        try:

            value = self.redis_client.get(
                "live_detections_json"
            )

            if value is None:
                return []

            if isinstance(
                    value,
                    bytes):

                value = value.decode()

            return json.loads(value)

        except:

            return []

    # =====================================================
    # HEARTBEAT
    # =====================================================

    def heartbeat(self):

        try:

            self.redis_client.set(

                "edge_last_seen",

                int(time.time())
            )

        except Exception as e:

            print(
                "Heartbeat error:",
                str(e)
            )

# =========================================================
# HEARTBEAT THREAD
# =========================================================

def heartbeat_loop():

    while True:

        try:

            redis_manager.heartbeat()

        except:
            pass

        time.sleep(10)

# =========================================================
# START HEARTBEAT
# =========================================================

def start_heartbeat():

    threading.Thread(

        target=heartbeat_loop,

        daemon=True

    ).start()

# =========================================================
# SINGLETON
# =========================================================

redis_manager = RedisManager()

# =========================================================
# TEST
# =========================================================

if __name__ == "__main__":

    print(
        redis_manager.ping()
    )
