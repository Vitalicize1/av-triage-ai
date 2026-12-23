"""Print a compact overview of the nuScenes v1.0-mini split."""

from pathlib import Path

from nuscenes.nuscenes import NuScenes


VERSION = "v1.0-mini"
DATAROOT = Path("data/nuscenes")


def scene_flags(description: str) -> tuple[bool, bool]:
    text = description.lower()
    is_night = any(word in text for word in ("night", "nighttime", "evening"))
    is_rain = any(word in text for word in ("rain", "rainy", "wet"))
    return is_night, is_rain


def main() -> None:
    nusc = NuScenes(version=VERSION, dataroot=str(DATAROOT), verbose=False)
    print(f"Scenes: {len(nusc.scene)}")
    print(f"Samples: {len(nusc.sample)}")
    print("\nScenes:")
    for scene in nusc.scene:
        is_night, is_rain = scene_flags(scene["description"])
        print(
            f"- {scene['name']}: {scene['description']} "
            f"[night={is_night}, rain={is_rain}]"
        )


if __name__ == "__main__":
    main()

