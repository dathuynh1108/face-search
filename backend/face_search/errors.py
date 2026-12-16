from fastapi import Request
from fastapi.responses import JSONResponse

from .domain import Code, Problem

ERRORS = {
    Code.BAD_MULTIPART: (400, "The upload is malformed."),
    Code.UNAUTHORIZED: (401, "Enter a valid access code."),
    Code.ORIGIN_DENIED: (403, "Use the configured local address."),
    Code.NOT_FOUND: (404, "The requested record is unavailable."),
    Code.DUPLICATE_IMAGE: (409, "This photo is already in the gallery or batch."),
    Code.PHOTO_LIMIT: (409, "Each profile can contain up to five photos."),
    Code.GALLERY_LIMIT: (409, "The gallery is full."),
    Code.LAST_PHOTO: (409, "Delete the profile to remove its last photo."),
    Code.KEY_REUSED: (409, "This request key belongs to a different submission."),
    Code.RESULT_REMOVED: (409, "This enrollment has been removed."),
    Code.GALLERY_CHANGED: (409, "The gallery changed. Capture again."),
    Code.PAYLOAD_TOO_LARGE: (413, "The image or request is too large."),
    Code.UNSUPPORTED_MEDIA: (415, "Choose a supported image format."),
    Code.INVALID_INPUT: (422, "Check the supplied fields."),
    Code.INVALID_IMAGE: (422, "Choose a valid still image."),
    Code.CONFIRMATION_REQUIRED: (422, "Confirm permission before sending photos."),
    Code.NO_FACE: (422, "No face detected."),
    Code.MULTIPLE_FACES: (422, "Choose a photo with only one person."),
    Code.WEAK_DETECTION: (422, "Use a clearer view of the face."),
    Code.FACE_TOO_SMALL: (422, "Move closer to the camera."),
    Code.INVALID_LANDMARKS: (422, "Keep eyes, nose and mouth visible."),
    Code.TILTED_FACE: (422, "Keep the head upright."),
    Code.EXCESSIVE_YAW: (422, "Turn your face toward the camera."),
    Code.EXCESSIVE_PITCH: (422, "Keep your chin level with the camera."),
    Code.TOO_DARK: (422, "Increase the light on the face."),
    Code.TOO_BRIGHT: (422, "Reduce glare."),
    Code.BLURRY: (422, "Choose a sharper photo."),
    Code.UNSTABLE: (422, "Hold still and capture again."),
    Code.BUSY: (429, "Wait for the current request to finish."),
    Code.MODEL_UNAVAILABLE: (503, "GPU inference is unavailable."),
    Code.STORE_UNAVAILABLE: (503, "The gallery is unavailable."),
    Code.NOT_CALIBRATED: (503, "No matching policy is available for this mode."),
    Code.TIMEOUT: (504, "The request timed out."),
    Code.INTERNAL_ERROR: (500, "The service could not complete this request."),
}


def problem_response(request: Request, exc: Problem) -> JSONResponse:
    status, message = ERRORS[exc.code]
    error = {"code": exc.code, "message": message}
    if exc.file_index is not None:
        error["file_index"] = exc.file_index
    headers = {}
    if exc.code == Code.BUSY:
        headers["Retry-After"] = "1"
    if exc.code == Code.UNAUTHORIZED:
        headers["WWW-Authenticate"] = "Bearer"
    return JSONResponse(
        {"error": error, "request_id": str(request.state.request_id)}, status, headers
    )
