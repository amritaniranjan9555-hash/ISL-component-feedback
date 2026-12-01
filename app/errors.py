"""Error codes shared by the CLI and the API. Hard errors stop the analysis;
soft problems (a hand not visible, a low sign match) are reported inside the
result instead (isl/feedback_policy.py)."""

HTTP_STATUS = {
    "UNSUPPORTED_SIGN": 400,
    "INVALID_FILE_TYPE": 415,
    "FILE_TOO_LARGE": 413,
    "VIDEO_UNREADABLE": 422,
    "VIDEO_TOO_SHORT": 422,
    "VIDEO_TOO_LONG": 422,
    "VIDEO_TOO_SMALL": 422,
    "NO_PERSON_DETECTED": 422,
    "NO_SIGNING_DETECTED": 422,
    "BUSY": 429,
    "MODEL_UNAVAILABLE": 503,
    "PROCESSING_FAILED": 500,
}

LEARNER_MESSAGES = {
    "UNSUPPORTED_SIGN": "Please choose one of the 9 supported signs.",
    "INVALID_FILE_TYPE": "Please upload a video file (mp4, mov, m4v, webm, avi or mkv).",
    "FILE_TOO_LARGE": "The video file is too large.",
    "VIDEO_UNREADABLE": "The video could not be read. Try exporting it as an MP4 file.",
    "VIDEO_TOO_SHORT": "The video is too short. Record about 2-6 seconds: rest, the sign once, rest.",
    "VIDEO_TOO_LONG": "The video is too long. Record about 2-6 seconds: rest, the sign once, rest.",
    "VIDEO_TOO_SMALL": "The video resolution is too low.",
    "NO_PERSON_DETECTED": "We could not see a person clearly enough. Make sure your upper body is in view.",
    "NO_SIGNING_DETECTED": "We could not find any signing. Start and end with your hands resting down.",
    "BUSY": "Another video is being analysed. Please try again in a moment.",
    "MODEL_UNAVAILABLE": "The analysis model is not available right now.",
    "PROCESSING_FAILED": "Something went wrong while analysing the video.",
}


class AppError(Exception):
    def __init__(self, code, detail=None):
        if code not in HTTP_STATUS:
            raise ValueError(code)
        super().__init__(f"{code}: {detail or LEARNER_MESSAGES[code]}")
        self.code, self.detail = code, detail
        self.http_status = HTTP_STATUS[code]
        self.message = LEARNER_MESSAGES[code]

    def to_dict(self):
        return {"error": {"code": self.code, "message": self.message, "detail": self.detail}}
