"""
Request macOS camera and microphone permissions via AVFoundation on the main thread.
Must be called before any camera/mic background threads start.
"""
from __future__ import annotations

import logging
import os
import time
import threading
from typing import Optional

logger = logging.getLogger(__name__)

_CAMERA_GRANTED: Optional[bool] = None
_MIC_GRANTED: Optional[bool] = None

_AUTH_NOT_DETERMINED = 0
_AUTH_RESTRICTED     = 1
_AUTH_DENIED         = 2
_AUTH_AUTHORIZED     = 3


def _avf_request(media_type) -> bool:
    """Request one AVFoundation media type on the main thread.

    Spins the CFRunLoop while waiting so the system dialog can appear and
    the completion handler can fire back on the main thread.
    """
    try:
        import AVFoundation as AVF
        import CoreFoundation as CF

        status = int(AVF.AVCaptureDevice.authorizationStatusForMediaType_(media_type))
        if status == _AUTH_AUTHORIZED:
            return True
        if status in (_AUTH_RESTRICTED, _AUTH_DENIED):
            return False

        done = threading.Event()
        result = [False]

        def _handler(granted: bool) -> None:
            result[0] = bool(granted)
            done.set()

        AVF.AVCaptureDevice.requestAccessForMediaType_completionHandler_(media_type, _handler)

        # Spin the CFRunLoop so the TCC dialog can appear and the callback fires.
        # threading.Event.wait() would block the main thread and prevent the dialog.
        deadline = time.time() + 60.0
        while not done.is_set() and time.time() < deadline:
            CF.CFRunLoopRunInMode(CF.kCFRunLoopDefaultMode, 0.1, False)

        return result[0]

    except Exception as exc:
        logger.debug("AVFoundation permission request failed: %s", exc)
        return False


def request_permissions() -> tuple[bool, bool]:
    """Request camera and mic permissions. Returns (camera_ok, mic_ok).

    Safe to call multiple times — results are cached after first call.
    Must be called on the main thread before any camera/mic threads start.
    """
    global _CAMERA_GRANTED, _MIC_GRANTED

    if _CAMERA_GRANTED is None:
        try:
            import AVFoundation as AVF
            os.environ.pop("OPENCV_AVFOUNDATION_SKIP_AUTH", None)
            _CAMERA_GRANTED = _avf_request(AVF.AVMediaTypeVideo)
            logger.info("Camera permission: %s", "granted" if _CAMERA_GRANTED else "denied")
            if _CAMERA_GRANTED:
                # Permission confirmed — restore flag so OpenCV skips its own
                # AVFoundation re-check on background threads (prevents deadlock).
                os.environ["OPENCV_AVFOUNDATION_SKIP_AUTH"] = "1"
        except Exception as exc:
            logger.warning("Camera permission request error: %s", exc)
            _CAMERA_GRANTED = False

    if _MIC_GRANTED is None:
        try:
            import AVFoundation as AVF
            _MIC_GRANTED = _avf_request(AVF.AVMediaTypeAudio)
            logger.info("Mic permission: %s", "granted" if _MIC_GRANTED else "denied")
        except Exception as exc:
            logger.warning("Mic permission request error: %s", exc)
            _MIC_GRANTED = False

    return bool(_CAMERA_GRANTED), bool(_MIC_GRANTED)


def camera_granted() -> bool:
    return bool(_CAMERA_GRANTED)


def mic_granted() -> bool:
    return bool(_MIC_GRANTED)
