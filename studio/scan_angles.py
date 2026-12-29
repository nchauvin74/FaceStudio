"""One acceptance rule for guided framing and the independent full-size still."""

TOLERANCE = 15
PITCH_TOLERANCE = 20
FACE_TARGETS = (0, 25, 60, -25, -60)
HAIR_TARGETS = ("top", "rear")
TARGETS = (*FACE_TARGETS, "top", "chin_up", "rear")
CROWN_PITCH = -60
CHIN_PITCH = 30
BACK_YAW = 180
BACK_TOLERANCE = 20
ANNOUNCEMENTS = {0: "front", 25: "left25", 60: "left60", -25: "right25", -60: "right60"}


def difference(angle, target):
    """Signed angular error, including the seam between +180 and -180."""
    return (angle - target + 180) % 360 - 180


def in_range(angle, target, tolerance=TOLERANCE):
    return abs(difference(angle, target)) <= tolerance


def edge_cue(yaw, *, left, right, top, bottom):
    """Translate clipped sensor edges into the wearer's directions.

    Inputs use unmirrored camera coordinates. Positive yaw turns toward
    the person's left, which is the right of the raw camera image.
    """
    if (left and right) or (top and bottom):
        return "away"
    if top or bottom:
        return "move_down" if top else "move_up"
    if not (left or right):
        return None
    if yaw is None:
        return "away"
    yaw = difference(yaw, 0)
    # A partial rear view can underestimate the turn. Within 45 degrees
    # of facing away, a sideways shift moves farther than leaning forward.
    if TOLERANCE < abs(yaw) < BACK_YAW - 45:
        # When turned, moving along the nose moves sideways in the frame.
        return "move_forward" if left == (yaw > 0) else "move_back"
    # When facing away the person's left and right switch sides in the image.
    move_left = left if abs(yaw) <= TOLERANCE else right
    return "move_left" if move_left else "move_right"


def face_cue(yaw, target, previous=None, *, pitch=0):
    if target == "chin_up":
        if not in_range(yaw, 0):
            return "straight"
        if not in_range(pitch, CHIN_PITCH, PITCH_TOLERANCE):
            return "raise" if pitch < CHIN_PITCH else "lower"
        return "hold"
    if in_range(yaw, target):
        # Where two windows overlap, require a small turn toward the new
        # target before arming the shutter. Don't capture the same pose twice.
        if previous is not None and in_range(previous, target):
            direction = 1 if target > previous else -1
            if direction * (yaw - previous) < min(3, abs(target - previous)):
                return "left" if direction > 0 else "right"
        return "hold"
    return "left" if target > yaw else "right"
