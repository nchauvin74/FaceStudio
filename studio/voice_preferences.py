"""Local casting preferences supplied by the avatar owner."""

import argparse
import hashlib
import json
from dataclasses import asdict, dataclass

from .assets import ROOT

AGE_GROUPS = ("Young", "Young Adult", "Adult", "Middle-age", "Older Adult")
GENDERS = ("male", "female")


def preference_path(avatar):
    # A refinement or filename change retains the same rig coefficients.
    # No similarity search, photo analysis or link to other scans.
    key = hashlib.sha256(avatar.identity.astype("<f4", copy=False).tobytes()).hexdigest()
    return ROOT / "VoicePreferences" / f"{key}.json"


@dataclass(frozen=True)
class VoicePreference:
    gender: str
    age_group: str | None = None

    def __post_init__(self):
        if self.gender not in GENDERS or (
            self.age_group is not None and self.age_group not in AGE_GROUPS
        ):
            raise ValueError("Unknown voice preference.")

    def save(self, avatar):
        path = preference_path(avatar)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2) + "\n", encoding="utf8")


def preference_for(avatar):
    path = preference_path(avatar)
    try:
        return VoicePreference(**json.loads(path.read_text("utf8")))
    except FileNotFoundError:
        return None
    except (ValueError, TypeError) as exc:
        raise ValueError(f"Invalid voice preference in {path.name}. Reset it and retry.") from exc


def main():
    from .avatar import Avatar

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("avatar", help="Saved Face Studio avatar (.npz)")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--gender", choices=GENDERS)
    action.add_argument("--clear", action="store_true")
    parser.add_argument("--age-group", choices=AGE_GROUPS)
    args = parser.parse_args()
    if args.clear and args.age_group:
        parser.error("--age-group requires --gender")
    avatar = Avatar.load(args.avatar)
    if args.clear:
        preference_path(avatar).unlink(missing_ok=True)
    else:
        VoicePreference(args.gender, args.age_group).save(avatar)
    print("Voice preference updated. Start a new conversation to apply it.")


if __name__ == "__main__":
    main()
