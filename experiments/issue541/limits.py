from __future__ import annotations

MIB = 1024**2
GIB = 1024 * MIB
SUSTAINED_AVAILABLE_BYTES = 256 * MIB
SUSTAINED_COMMIT_BYTES = 512 * MIB
SUSTAINED_SECONDS = 8
E4B_AVAILABLE_BYTES = 1536 * MIB
E4B_PRIVATE_LIMIT_BYTES = 14 * GIB

REFERENCE_ENVELOPES = {
    "cpu": (5_841_555_456, 3_476_008_960, 0),
    "vulkan": (3_611_041_792, 3_825_758_208, 2_854_768_640),
    "26b": (10_519_420_928, 19_011_859_097, 8_697_308_774),
}


def admission_limits(track: str) -> tuple[int, int, int]:
    working_set, private_commit, dedicated = REFERENCE_ENVELOPES[track]
    if track == "26b":
        return (max(16_000_000_000, working_set + 512 * MIB),
                private_commit + 512 * MIB, dedicated + 512 * MIB)
    return (working_set + E4B_AVAILABLE_BYTES + 128 * MIB,
            private_commit + 640 * MIB,
            dedicated + 512 * MIB if dedicated else 0)


def pressure_since(started_at: float | None, now: float, available_bytes: int,
                   commit_headroom_bytes: int) -> float | None:
    if available_bytes < SUSTAINED_AVAILABLE_BYTES or commit_headroom_bytes < SUSTAINED_COMMIT_BYTES:
        return now if started_at is None else started_at
    return None
