import io
import cv2


def encode_frame_to_buffer(frame, quality=70):
    """
    Encodes an OpenCV frame directly to an in-memory JPEG buffer.
    Replaces the old disk-write step (cv2.imwrite to /raw or /predicted).
    """
    ok, jpg = cv2.imencode(
        ".jpg",
        frame,
        [int(cv2.IMWRITE_JPEG_QUALITY), quality]
    )

    if not ok:
        return None

    return io.BytesIO(jpg.tobytes())


def upload_buffer(minio_client, bucket, image_buffer, object_key):
    """
    Uploads an in-memory image buffer directly to MinIO.
    Replaces the old upload(local_path, key) which required a saved .jpg file.
    """
    image_buffer.seek(0)

    minio_client.upload_fileobj(
        image_buffer,
        bucket,
        object_key,
        ExtraArgs={"ContentType": "image/jpeg"}
    )