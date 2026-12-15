import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True, repr=False)
class Settings:
    dsn: str
    token: str
    mac_key: bytes
    models: Path
    policy: Path | None
    device: str
    origins: tuple[str, ...]

    @classmethod
    def from_env(cls) -> "Settings":
        token = os.environ["FACE_TOKEN"]
        key = bytes.fromhex(os.environ["FACE_MAC_KEY"])
        if len(token) < 32 or not token.isascii() or not token.isprintable() or len(key) < 32:
            raise ValueError("Use an ASCII token and a separate MAC key of at least 32 bytes")
        if key.hex() == token.lower():
            raise ValueError("Use independent credentials")
        device = os.environ["FACE_DEVICE"]
        if device not in {"mps", "cuda:0"}:
            raise ValueError("Set FACE_DEVICE to mps or cuda:0")
        if device == "mps" and os.getenv("PYTORCH_ENABLE_MPS_FALLBACK", "0") != "0":
            raise ValueError("MPS fallback must be disabled before importing PyTorch")
        policy = os.getenv("FACE_POLICY")
        origins = os.getenv("FACE_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173")
        return cls(
            dsn=os.environ["FACE_DATABASE_URL"],
            token=token,
            mac_key=key,
            models=Path(os.environ["FACE_MODELS"]),
            policy=Path(policy) if policy else None,
            device=device,
            origins=tuple(item.strip() for item in origins.split(",") if item.strip()),
        )
