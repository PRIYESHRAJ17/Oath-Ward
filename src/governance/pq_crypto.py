"""Real Hybrid Post-Quantum Cryptography (NIST FIPS 203 ML-KEM-768 + X25519, FIPS 204 ML-DSA-65 + Ed25519).

Uses OpenSSL 3.5+ native ML-KEM-768 and ML-DSA-65 bindings in `cryptography>=50` combined
with classical X25519 / Ed25519 via HKDF-SHA256 & AES-256-GCM so both classical AND
post-quantum security hold simultaneously (hybrid security: breaks only if BOTH break).
"""
from __future__ import annotations

import base64
import datetime as dt
import hashlib
import json
import os
import stat
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ed25519, mldsa, mlkem, x25519
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

_HYBRID_SIG_SUITE = "HYBRID-ML-DSA-65+Ed25519"
_HYBRID_KEM_SUITE = "HYBRID-ML-KEM-768+X25519+AES-256-GCM"
_NODE_SIGNING_KEY_FILE = "node_signing_key.enc.json"
_NODE_PUBLIC_KEY_FILE = "node_public_key.json"
_NODE_MASTER_KEY_FILE = "node_master.key"
_LIFECYCLE_REGISTRY_FILE = "key_lifecycle_registry.json"
_ARCHIVED_KEYS_DIR = "keys"
_VALID_KEY_STATUSES = frozenset({"active", "rotated", "revoked"})
_DEFAULT_STATE_DIR = Path("data") / "state"
_KEY_LOCK = threading.Lock()


def _b64e(b: bytes) -> str:
    return base64.b64encode(b).decode("ascii")


def _b64d(s: str) -> bytes:
    return base64.b64decode(s.encode("ascii"))


def _utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def _canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def resolve_state_dir(state_dir: str | Path | None = None) -> Path:
    """Resolve persistent state directory without creating it on disk."""
    if state_dir is not None:
        return Path(state_dir)
    env_dir = os.environ.get("OATHWARD_STATE_DIR", "").strip()
    if env_dir:
        return Path(env_dir)
    return _DEFAULT_STATE_DIR


def _ensure_restrictive_permissions(path: Path) -> None:
    """Best-effort POSIX 0600 permissions for secret key material."""
    try:
        os.chmod(path, stat.S_IRUSR | stat.S_IWUSR)
    except OSError:
        pass


def _atomic_write_json(path: Path, data: Any, *, secret: bool = False) -> None:
    """Atomically write JSON to `path`, creating parent directories lazily."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(data, indent=2, sort_keys=True, ensure_ascii=False).encode("utf-8")
    fd, tmp_name = tempfile.mkstemp(prefix=".ow-", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        if secret:
            _ensure_restrictive_permissions(tmp_path)
        os.replace(tmp_path, path)
        if secret:
            _ensure_restrictive_permissions(path)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _load_or_create_machine_key(state_dir: Path) -> bytes:
    """Load or lazily create a CSPRNG 32-byte machine-local keyfile (mode 0600)."""
    key_path = state_dir / _NODE_MASTER_KEY_FILE
    if key_path.is_file():
        raw = key_path.read_bytes().strip()
        try:
            decoded = base64.b64decode(raw, validate=True)
        except ValueError as exc:
            raise ValueError(f"Corrupt machine keyfile at {key_path}") from exc
        if len(decoded) != 32:
            raise ValueError(f"Invalid machine key length in {key_path}")
        return decoded

    state_dir.mkdir(parents=True, exist_ok=True)
    raw_key = os.urandom(32)
    encoded = base64.b64encode(raw_key)
    fd, tmp_name = tempfile.mkstemp(prefix=".ow-mk-", suffix=".tmp", dir=str(state_dir))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(encoded)
            fh.flush()
            os.fsync(fh.fileno())
        _ensure_restrictive_permissions(tmp_path)
        try:
            os.link(str(tmp_path), str(key_path))
        except FileExistsError:
            return _load_or_create_machine_key(state_dir)
        except OSError:
            flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
            try:
                out_fd = os.open(str(key_path), flags, 0o600)
            except FileExistsError:
                return _load_or_create_machine_key(state_dir)
            with os.fdopen(out_fd, "wb") as fh:
                fh.write(encoded)
                fh.flush()
                os.fsync(fh.fileno())
        _ensure_restrictive_permissions(key_path)
        return raw_key
    finally:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass


def _resolve_master_secret(
    state_dir: Path,
    *,
    master_key: bytes | str | None = None,
    create_if_missing: bool = False,
) -> tuple[bytes, str]:
    """Resolve sealing key material from explicit arg, OATHWARD_MASTER_KEY, or machine keyfile."""
    if master_key is not None:
        raw = master_key.encode("utf-8") if isinstance(master_key, str) else bytes(master_key)
        if not raw:
            raise ValueError("Explicit master_key must not be empty")
        return raw, "explicit"

    env_master = os.environ.get("OATHWARD_MASTER_KEY")
    if env_master is not None and env_master.strip():
        return env_master.strip().encode("utf-8"), "env:OATHWARD_MASTER_KEY"

    key_path = state_dir / _NODE_MASTER_KEY_FILE
    if not key_path.is_file():
        if not create_if_missing:
            raise FileNotFoundError(
                f"Neither OATHWARD_MASTER_KEY nor machine keyfile {key_path} is available"
            )
        return _load_or_create_machine_key(state_dir), f"file:{_NODE_MASTER_KEY_FILE}"
    return _load_or_create_machine_key(state_dir), f"file:{_NODE_MASTER_KEY_FILE}"


def _derive_seal_key(master_secret: bytes, salt: bytes, kdf_source: str) -> bytes:
    info = f"OathWard-NodeKeySeal-v1|{kdf_source}".encode("utf-8")
    return HKDF(
        algorithm=hashes.SHA256(),
        length=32,
        salt=salt,
        info=info,
    ).derive(master_secret)


@dataclass
class HybridSigningKeypair:
    """Dual NIST FIPS 204 ML-DSA-65 + classical Ed25519 signing keypair."""

    ed_private: ed25519.Ed25519PrivateKey
    mldsa_private: mldsa.MLDSA65PrivateKey
    key_id: str

    @classmethod
    def generate(cls, key_id: str | None = None) -> "HybridSigningKeypair":
        ed_priv = ed25519.Ed25519PrivateKey.generate()
        pq_priv = mldsa.MLDSA65PrivateKey.generate()
        ed_pub = ed_priv.public_key().public_bytes(
            serialization.Encoding.Raw, serialization.PublicFormat.Raw
        )
        pq_pub = pq_priv.public_key().public_bytes(
            serialization.Encoding.Raw, serialization.PublicFormat.Raw
        )
        kid = key_id or ("ow-pqsig-" + hashlib.sha256(ed_pub + pq_pub).hexdigest()[:12])
        return cls(ed_private=ed_priv, mldsa_private=pq_priv, key_id=kid)

    def public_bundle(self) -> dict[str, Any]:
        ed_pub = self.ed_private.public_key().public_bytes(
            serialization.Encoding.Raw, serialization.PublicFormat.Raw
        )
        pq_pub = self.mldsa_private.public_key().public_bytes(
            serialization.Encoding.Raw, serialization.PublicFormat.Raw
        )
        return {
            "key_id": self.key_id,
            "suite": "HYBRID-ML-DSA-65+Ed25519",
            "standards": ["NIST-FIPS-204", "RFC-8032"],
            "ed25519_public_b64": _b64e(ed_pub),
            "mldsa65_public_b64": _b64e(pq_pub),
            "mldsa65_public_bytes": len(pq_pub),
        }

    def sign(self, message: bytes) -> dict[str, Any]:
        domain_msg = b"OathWard-HybridSig-v1|" + message
        ed_sig = self.ed_private.sign(domain_msg)
        pq_sig = self.mldsa_private.sign(domain_msg)
        return {
            "key_id": self.key_id,
            "suite": "HYBRID-ML-DSA-65+Ed25519",
            "message_sha256": hashlib.sha256(message).hexdigest(),
            "ed25519_sig_b64": _b64e(ed_sig),
            "mldsa65_sig_b64": _b64e(pq_sig),
            "mldsa65_sig_bytes": len(pq_sig),
            "public_key": self.public_bundle(),
        }

    def sign_json(self, obj: Any) -> dict[str, Any]:
        return self.sign(_canonical_json_bytes(obj))

    def to_seed_bundle(self, *, created_at: str | None = None) -> dict[str, Any]:
        """Serialize private key seeds for encrypted at-rest persistence."""
        ed_seed = self.ed_private.private_bytes(
            serialization.Encoding.Raw,
            serialization.PrivateFormat.Raw,
            serialization.NoEncryption(),
        )
        pq_seed = self.mldsa_private.private_bytes_raw()
        return {
            "version": 1,
            "key_id": self.key_id,
            "algorithm": _HYBRID_SIG_SUITE,
            "ed25519_seed_b64": _b64e(ed_seed),
            "mldsa65_seed_b64": _b64e(pq_seed),
            "created_at": created_at or _utc_now_iso(),
        }

    @classmethod
    def from_seed_bundle(cls, bundle: dict[str, Any]) -> "HybridSigningKeypair":
        """Reconstruct a HybridSigningKeypair from raw private seeds."""
        ed_seed = _b64d(bundle["ed25519_seed_b64"])
        pq_seed = _b64d(bundle["mldsa65_seed_b64"])
        ed_priv = ed25519.Ed25519PrivateKey.from_private_bytes(ed_seed)
        pq_priv = mldsa.MLDSA65PrivateKey.from_seed_bytes(pq_seed)
        ed_pub = ed_priv.public_key().public_bytes(
            serialization.Encoding.Raw, serialization.PublicFormat.Raw
        )
        pq_pub = pq_priv.public_key().public_bytes(
            serialization.Encoding.Raw, serialization.PublicFormat.Raw
        )
        derived_kid = "ow-pqsig-" + hashlib.sha256(ed_pub + pq_pub).hexdigest()[:12]
        kid = str(bundle.get("key_id") or derived_kid)
        return cls(ed_private=ed_priv, mldsa_private=pq_priv, key_id=kid)

    def save_encrypted(
        self,
        state_dir: str | Path | None = None,
        *,
        file_name: str = _NODE_SIGNING_KEY_FILE,
        master_key: bytes | str | None = None,
        created_at: str | None = None,
    ) -> Path:
        """Seal and atomically persist private keypair with AES-256-GCM."""
        target_dir = resolve_state_dir(state_dir)
        secret, kdf_source = _resolve_master_secret(
            target_dir, master_key=master_key, create_if_missing=True
        )
        ts = created_at or _utc_now_iso()
        salt = os.urandom(16)
        nonce = os.urandom(12)
        seal_key = _derive_seal_key(secret, salt, kdf_source)
        aad = f"OathWard-SealedNodeKey-v1|{self.key_id}|{ts}".encode("utf-8")
        plaintext = _canonical_json_bytes(self.to_seed_bundle(created_at=ts))
        ciphertext = AESGCM(seal_key).encrypt(nonce, plaintext, aad)
        envelope = {
            "version": 1,
            "schema": "oathward.sealed-node-key/v1",
            "key_id": self.key_id,
            "algorithm": _HYBRID_SIG_SUITE,
            "cipher": "AES-256-GCM",
            "kdf": "HKDF-SHA256",
            "kdf_source": kdf_source,
            "salt_b64": _b64e(salt),
            "nonce_b64": _b64e(nonce),
            "ciphertext_b64": _b64e(ciphertext),
            "created_at": ts,
        }
        out_path = target_dir / file_name
        _atomic_write_json(out_path, envelope, secret=True)
        return out_path

    @classmethod
    def load_encrypted(
        cls,
        path_or_dir: str | Path | None = None,
        *,
        master_key: bytes | str | None = None,
    ) -> "HybridSigningKeypair":
        """Load and decrypt a sealed HybridSigningKeypair from disk."""
        target = resolve_state_dir(path_or_dir)
        if target.suffix == ".json" and not target.is_dir():
            key_file = target
            state_dir = target.parent
        else:
            state_dir = target
            key_file = target / _NODE_SIGNING_KEY_FILE
        envelope = json.loads(key_file.read_text(encoding="utf-8"))
        if not isinstance(envelope, dict):
            raise ValueError(f"Corrupt sealed node key envelope at {key_file}")
        if envelope.get("algorithm") != _HYBRID_SIG_SUITE:
            raise ValueError(f"Unsupported sealed key algorithm: {envelope.get('algorithm')}")
        if envelope.get("cipher") != "AES-256-GCM" or envelope.get("kdf") != "HKDF-SHA256":
            raise ValueError("Unsupported sealed key cipher or KDF metadata")
        kdf_source = str(envelope["kdf_source"])
        if kdf_source == "explicit":
            secret, _ = _resolve_master_secret(state_dir, master_key=master_key, create_if_missing=False)
        elif kdf_source == "env:OATHWARD_MASTER_KEY":
            env_master = master_key if master_key is not None else os.environ.get("OATHWARD_MASTER_KEY")
            if env_master is None or (isinstance(env_master, str) and not env_master.strip()):
                raise ValueError("OATHWARD_MASTER_KEY is required to decrypt this node signing key")
            secret = env_master.strip().encode("utf-8") if isinstance(env_master, str) else bytes(env_master)
        elif kdf_source == f"file:{_NODE_MASTER_KEY_FILE}":
            secret = _load_or_create_machine_key(state_dir)
        else:
            raise ValueError(f"Unsupported key derivation source: {kdf_source}")

        salt = _b64d(envelope["salt_b64"])
        nonce = _b64d(envelope["nonce_b64"])
        ciphertext = _b64d(envelope["ciphertext_b64"])
        key_id = str(envelope["key_id"])
        created_at = str(envelope["created_at"])
        aad = f"OathWard-SealedNodeKey-v1|{key_id}|{created_at}".encode("utf-8")
        seal_key = _derive_seal_key(secret, salt, kdf_source)
        plaintext = AESGCM(seal_key).decrypt(nonce, ciphertext, aad)
        seed_bundle = json.loads(plaintext.decode("utf-8"))
        if seed_bundle.get("key_id") and str(seed_bundle["key_id"]) != key_id:
            raise ValueError("Sealed key_id mismatch between envelope and payload")
        return cls.from_seed_bundle(seed_bundle)


def verify_hybrid_signature(
    message: bytes,
    signature_bundle: dict[str, Any],
    public_bundle: dict[str, Any] | None = None,
    *,
    require_trusted_pub: bool = False,
) -> dict[str, Any]:
    """Verify BOTH Ed25519 and ML-DSA-65 signatures (fails closed if either fails).

    When `require_trusted_pub=True`, callers MUST supply an explicit `public_bundle`;
    self-attested keys embedded inside `signature_bundle["public_key"]` are rejected.
    """
    if require_trusted_pub and public_bundle is None:
        return {
            "verified": False,
            "hash_verified": False,
            "ed25519_verified": False,
            "mldsa65_verified": False,
            "suite": _HYBRID_SIG_SUITE,
            "trusted_public_key_used": False,
            "reason": "trusted_public_key_required",
        }

    pub = public_bundle if public_bundle is not None else (signature_bundle.get("public_key") or {})
    if not isinstance(pub, dict):
        pub = {}
    pub_kid = pub.get("key_id")
    sig_kid = signature_bundle.get("key_id")
    if pub_kid and sig_kid and str(pub_kid) != str(sig_kid):
        return {
            "verified": False,
            "hash_verified": False,
            "ed25519_verified": False,
            "mldsa65_verified": False,
            "suite": _HYBRID_SIG_SUITE,
            "trusted_public_key_used": public_bundle is not None,
            "key_id": pub_kid,
            "reason": "key_id_mismatch",
        }
    domain_msg = b"OathWard-HybridSig-v1|" + message
    expected_hash = hashlib.sha256(message).hexdigest()
    hash_ok = expected_hash == signature_bundle.get("message_sha256")

    ed_ok = False
    pq_ok = False
    try:
        ed_pub = ed25519.Ed25519PublicKey.from_public_bytes(_b64d(pub["ed25519_public_b64"]))
        ed_pub.verify(_b64d(signature_bundle["ed25519_sig_b64"]), domain_msg)
        ed_ok = True
    except (InvalidSignature, KeyError, TypeError, ValueError):
        ed_ok = False

    try:
        pq_pub = mldsa.MLDSA65PublicKey.from_public_bytes(_b64d(pub["mldsa65_public_b64"]))
        pq_pub.verify(_b64d(signature_bundle["mldsa65_sig_b64"]), domain_msg)
        pq_ok = True
    except (InvalidSignature, KeyError, TypeError, ValueError):
        pq_ok = False

    return {
        "verified": bool(hash_ok and ed_ok and pq_ok),
        "hash_verified": hash_ok,
        "ed25519_verified": ed_ok,
        "mldsa65_verified": pq_ok,
        "suite": _HYBRID_SIG_SUITE,
        "trusted_public_key_used": public_bundle is not None,
        "key_id": pub.get("key_id") or signature_bundle.get("key_id"),
    }


def verify_hybrid_json_signature(
    obj: Any,
    signature_bundle: dict[str, Any],
    public_bundle: dict[str, Any] | None = None,
    *,
    require_trusted_pub: bool = False,
) -> dict[str, Any]:
    return verify_hybrid_signature(
        _canonical_json_bytes(obj),
        signature_bundle,
        public_bundle,
        require_trusted_pub=require_trusted_pub,
    )


@dataclass
class HybridKEMKeypair:
    """Dual NIST FIPS 203 ML-KEM-768 + classical X25519 key encapsulation keypair."""

    x25519_private: x25519.X25519PrivateKey
    mlkem_private: mlkem.MLKEM768PrivateKey
    key_id: str

    @classmethod
    def generate(cls, key_id: str | None = None) -> "HybridKEMKeypair":
        x_priv = x25519.X25519PrivateKey.generate()
        pq_priv = mlkem.MLKEM768PrivateKey.generate()
        x_pub = x_priv.public_key().public_bytes(
            serialization.Encoding.Raw, serialization.PublicFormat.Raw
        )
        pq_pub = pq_priv.public_key().public_bytes(
            serialization.Encoding.Raw, serialization.PublicFormat.Raw
        )
        kid = key_id or ("ow-pqkem-" + hashlib.sha256(x_pub + pq_pub).hexdigest()[:12])
        return cls(x25519_private=x_priv, mlkem_private=pq_priv, key_id=kid)

    def public_bundle(self) -> dict[str, Any]:
        x_pub = self.x25519_private.public_key().public_bytes(
            serialization.Encoding.Raw, serialization.PublicFormat.Raw
        )
        pq_pub = self.mlkem_private.public_key().public_bytes(
            serialization.Encoding.Raw, serialization.PublicFormat.Raw
        )
        return {
            "key_id": self.key_id,
            "suite": _HYBRID_KEM_SUITE,
            "standards": ["NIST-FIPS-203", "RFC-7748"],
            "x25519_public_b64": _b64e(x_pub),
            "mlkem768_public_b64": _b64e(pq_pub),
            "mlkem768_public_bytes": len(pq_pub),
        }

    def decapsulate_and_decrypt(
        self,
        envelope: dict[str, Any],
        aad: bytes = b"",
        *,
        allow_legacy_kdf: bool = False,
    ) -> bytes:
        ephem_pub_bytes = _b64d(envelope["ephemeral_x25519_pub_b64"])
        ephem_pub = x25519.X25519PublicKey.from_public_bytes(ephem_pub_bytes)
        ss_x = self.x25519_private.exchange(ephem_pub)
        pq_ct = _b64d(envelope["mlkem768_ciphertext_b64"])
        ss_pq = self.mlkem_private.decapsulate(pq_ct)
        rec_x_bytes = self.x25519_private.public_key().public_bytes(
            serialization.Encoding.Raw, serialization.PublicFormat.Raw
        )
        rec_pq_bytes = self.mlkem_private.public_key().public_bytes(
            serialization.Encoding.Raw, serialization.PublicFormat.Raw
        )
        kdf_version = envelope.get("kdf_version")
        if kdf_version == "v3":
            # Composite KEM combiner binding shared secrets to ciphertext & BOTH public keys
            context_hash = hashlib.sha256(
                pq_ct + ephem_pub_bytes + rec_x_bytes + rec_pq_bytes
            ).digest()
            kdf_info = b"OathWard-HybridKEM-MLKEM768-X25519-v3|" + context_hash
        elif kdf_version in ("v2", None):
            if not allow_legacy_kdf:
                raise ValueError(
                    f"Legacy hybrid KEM envelope (kdf_version={kdf_version!r}) rejected; pass allow_legacy_kdf=True"
                )
            context_hash = hashlib.sha256(pq_ct + ephem_pub_bytes + rec_x_bytes).digest()
            kdf_info = b"OathWard-HybridKEM-MLKEM768-X25519-v2|" + context_hash
        else:
            raise ValueError(f"Unsupported hybrid KEM kdf_version: {kdf_version!r}")

        combined_key = HKDF(
            algorithm=hashes.SHA256(),
            length=32,
            salt=None,
            info=kdf_info,
        ).derive(ss_pq + ss_x)

        nonce = _b64d(envelope["nonce_b64"])
        ct = _b64d(envelope["ciphertext_b64"])
        return AESGCM(combined_key).decrypt(nonce, ct, aad)


def hybrid_kem_encrypt(
    recipient_public: dict[str, Any],
    plaintext: bytes,
    aad: bytes = b"",
    *,
    legacy_kdf: bool = False,
) -> dict[str, Any]:
    """Encrypt bytes under Hybrid ML-KEM-768 + X25519 + AES-256-GCM."""
    rec_x_bytes = _b64d(recipient_public["x25519_public_b64"])
    rec_x = x25519.X25519PublicKey.from_public_bytes(rec_x_bytes)
    rec_pq_bytes = _b64d(recipient_public["mlkem768_public_b64"])
    rec_pq = mlkem.MLKEM768PublicKey.from_public_bytes(rec_pq_bytes)

    ephem_x = x25519.X25519PrivateKey.generate()
    ephem_pub_bytes = ephem_x.public_key().public_bytes(
        serialization.Encoding.Raw, serialization.PublicFormat.Raw
    )
    ss_x = ephem_x.exchange(rec_x)
    # cryptography MLKEM768PublicKey.encapsulate() returns (shared_key, ciphertext)
    ss_pq, pq_ct = rec_pq.encapsulate()

    if legacy_kdf:
        context_hash = hashlib.sha256(pq_ct + ephem_pub_bytes + rec_x_bytes).digest()
        kdf_info = b"OathWard-HybridKEM-MLKEM768-X25519-v2|" + context_hash
        kdf_version = "v2"
    else:
        context_hash = hashlib.sha256(
            pq_ct + ephem_pub_bytes + rec_x_bytes + rec_pq_bytes
        ).digest()
        kdf_info = b"OathWard-HybridKEM-MLKEM768-X25519-v3|" + context_hash
        kdf_version = "v3"

    combined_key = HKDF(
        algorithm=hashes.SHA256(),
        length=32,
        salt=None,
        info=kdf_info,
    ).derive(ss_pq + ss_x)

    nonce = os.urandom(12)
    ct = AESGCM(combined_key).encrypt(nonce, plaintext, aad)
    return {
        "suite": _HYBRID_KEM_SUITE,
        "kdf_version": kdf_version,
        "recipient_key_id": recipient_public.get("key_id", ""),
        "ephemeral_x25519_pub_b64": _b64e(ephem_pub_bytes),
        "mlkem768_ciphertext_b64": _b64e(pq_ct),
        "mlkem768_ciphertext_bytes": len(pq_ct),
        "nonce_b64": _b64e(nonce),
        "ciphertext_b64": _b64e(ct),
    }


class KeyLifecycleManager:
    """Persistent lifecycle manager for node PQ signing keys, rotation, cert chain, and CRL."""

    def __init__(
        self,
        state_dir: str | Path | None = None,
        *,
        master_key: bytes | str | None = None,
    ) -> None:
        self.state_dir = resolve_state_dir(state_dir)
        self._master_key = master_key
        self._lock = threading.Lock()
        self._registry_path = self.state_dir / _LIFECYCLE_REGISTRY_FILE
        self._public_key_path = self.state_dir / _NODE_PUBLIC_KEY_FILE
        self._active_key_path = self.state_dir / _NODE_SIGNING_KEY_FILE
        self._registry_stat: tuple[int, int] | None = None
        self._registry: dict[str, Any] = self._load_registry_if_exists()

    def _empty_registry(self) -> dict[str, Any]:
        return {
            "schema": "oathward.key-lifecycle-registry/v1",
            "active_key_id": None,
            "keys": {},
            "crl": [],
            "updated_at": _utc_now_iso(),
        }

    def _load_registry_if_exists(self) -> dict[str, Any]:
        if not self._registry_path.is_file():
            self._registry_stat = None
            return self._empty_registry()
        st = self._registry_path.stat()
        data = json.loads(self._registry_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"Corrupt key lifecycle registry at {self._registry_path}")
        data.setdefault("schema", "oathward.key-lifecycle-registry/v1")
        data.setdefault("active_key_id", None)
        data.setdefault("keys", {})
        data.setdefault("crl", [])
        self._registry_stat = (st.st_mtime_ns, st.st_size)
        return data

    def _refresh_registry_if_changed(self) -> None:
        """Reload registry from disk if another instance/process modified or created it."""
        if not self._registry_path.is_file():
            if self._registry_stat is not None:
                self._registry = self._empty_registry()
                self._registry_stat = None
            return
        st = self._registry_path.stat()
        fp = (st.st_mtime_ns, st.st_size)
        if fp != self._registry_stat:
            self._registry = self._load_registry_if_exists()

    def _persist_registry(self) -> None:
        self._registry["updated_at"] = _utc_now_iso()
        _atomic_write_json(self._registry_path, self._registry, secret=False)
        if self._registry_path.is_file():
            st = self._registry_path.stat()
            self._registry_stat = (st.st_mtime_ns, st.st_size)

    def _build_cert_entry(
        self,
        subject: HybridSigningKeypair,
        issuer: HybridSigningKeypair,
        *,
        issued_at: str,
        reason: str,
    ) -> dict[str, Any]:
        pub = subject.public_bundle()
        cert_body = {
            "schema": "oathward.node-key-cert/v1",
            "subject_key_id": subject.key_id,
            "issuer_key_id": issuer.key_id,
            "self_signed": subject.key_id == issuer.key_id,
            "algorithm": _HYBRID_SIG_SUITE,
            "ed25519_public_b64": pub["ed25519_public_b64"],
            "mldsa65_public_b64": pub["mldsa65_public_b64"],
            "issued_at": issued_at,
            "reason": reason,
        }
        sig = issuer.sign_json(cert_body)
        return {
            "certificate": cert_body,
            "pq_signature": sig,
        }

    def _build_node_public_key_doc(self, record: dict[str, Any]) -> dict[str, Any]:
        return {
            "schema": "oathward.node-public-key/v1",
            "key_id": record["key_id"],
            "status": record["status"],
            "algorithm": _HYBRID_SIG_SUITE,
            "suite": _HYBRID_SIG_SUITE,
            "standards": ["NIST-FIPS-204", "RFC-8032"],
            "ed25519_public_b64": record["ed25519_public_b64"],
            "mldsa65_public_b64": record["mldsa65_public_b64"],
            "mldsa65_public_bytes": record["mldsa65_public_bytes"],
            "created_at": record["created_at"],
            "cert_chain": list(record.get("cert_chain") or []),
        }

    def _register_new_key(
        self,
        keypair: HybridSigningKeypair,
        *,
        issuer: HybridSigningKeypair | None = None,
        prior_chain: list[dict[str, Any]] | None = None,
        reason: str = "initial_generation",
    ) -> dict[str, Any]:
        created_at = _utc_now_iso()
        pub = keypair.public_bundle()
        signing_issuer = issuer or keypair
        cert_entry = self._build_cert_entry(
            keypair, signing_issuer, issued_at=created_at, reason=reason
        )
        chain = list(prior_chain or []) + [cert_entry]
        record = {
            "key_id": keypair.key_id,
            "status": "active",
            "algorithm": _HYBRID_SIG_SUITE,
            "suite": _HYBRID_SIG_SUITE,
            "standards": pub["standards"],
            "ed25519_public_b64": pub["ed25519_public_b64"],
            "mldsa65_public_b64": pub["mldsa65_public_b64"],
            "mldsa65_public_bytes": pub["mldsa65_public_bytes"],
            "created_at": created_at,
            "rotated_at": None,
            "revoked_at": None,
            "revocation_reason": None,
            "cert_chain": chain,
        }
        keypair.save_encrypted(
            self.state_dir,
            file_name=_NODE_SIGNING_KEY_FILE,
            master_key=self._master_key,
            created_at=created_at,
        )
        self._registry["keys"][keypair.key_id] = record
        self._registry["active_key_id"] = keypair.key_id
        self._persist_registry()
        _atomic_write_json(
            self._public_key_path,
            self._build_node_public_key_doc(record),
            secret=False,
        )
        return record

    def ensure_active_signer(self) -> HybridSigningKeypair:
        """Load the persisted active node signer, or lazily generate & persist one."""
        with self._lock:
            self._registry = self._load_registry_if_exists()
            if self._active_key_path.is_file():
                signer = HybridSigningKeypair.load_encrypted(
                    self._active_key_path, master_key=self._master_key
                )
                rec = self._registry["keys"].get(signer.key_id)
                if rec is None:
                    created_at = _utc_now_iso()
                    pub = signer.public_bundle()
                    cert_entry = self._build_cert_entry(
                        signer, signer, issued_at=created_at, reason="imported_existing"
                    )
                    rec = {
                        "key_id": signer.key_id,
                        "status": "active",
                        "algorithm": _HYBRID_SIG_SUITE,
                        "suite": _HYBRID_SIG_SUITE,
                        "standards": pub["standards"],
                        "ed25519_public_b64": pub["ed25519_public_b64"],
                        "mldsa65_public_b64": pub["mldsa65_public_b64"],
                        "mldsa65_public_bytes": pub["mldsa65_public_bytes"],
                        "created_at": created_at,
                        "rotated_at": None,
                        "revoked_at": None,
                        "revocation_reason": None,
                        "cert_chain": [cert_entry],
                    }
                    self._registry["keys"][signer.key_id] = rec
                    self._registry["active_key_id"] = signer.key_id
                    self._persist_registry()
                if not self._public_key_path.is_file():
                    _atomic_write_json(
                        self._public_key_path,
                        self._build_node_public_key_doc(rec),
                        secret=False,
                    )
                return signer

            new_signer = HybridSigningKeypair.generate()
            self._register_new_key(new_signer, reason="initial_generation")
            return new_signer

    def export_node_public_key(self, path: str | Path | None = None) -> dict[str, Any]:
        """Export active `node_public_key.json` metadata and return its dict."""
        signer = self.ensure_active_signer()
        with self._lock:
            rec = self._registry["keys"][signer.key_id]
            doc = self._build_node_public_key_doc(rec)
            out_path = Path(path) if path is not None else self._public_key_path
            _atomic_write_json(out_path, doc, secret=False)
            return doc

    def rotate_key(
        self,
        reason: str = "scheduled_rotation",
        *,
        new_key_id: str | None = None,
    ) -> HybridSigningKeypair:
        """Rotate the active node signing keypair, archiving the old key and cross-signing the new cert."""
        old_signer = self.ensure_active_signer()
        with self._lock:
            self._registry = self._load_registry_if_exists()
            old_rec = self._registry["keys"].get(old_signer.key_id)
            rotated_at = _utc_now_iso()
            prior_chain: list[dict[str, Any]] = []
            issuer_for_new: HybridSigningKeypair | None = old_signer
            old_was_revoked = False
            if old_rec is not None:
                old_was_revoked = old_rec.get("status") == "revoked" or any(
                    e.get("key_id") == old_signer.key_id for e in self._registry["crl"]
                )
                if old_rec.get("status") == "active":
                    old_rec["status"] = "rotated"
                    old_rec["rotated_at"] = rotated_at
                    old_rec["rotation_reason"] = reason
                if old_was_revoked:
                    # Never let a revoked/compromised key endorse the replacement key.
                    issuer_for_new = None
                    prior_chain = []
                else:
                    prior_chain = list(old_rec.get("cert_chain") or [])
                archive_rel = f"{_ARCHIVED_KEYS_DIR}/{old_signer.key_id}.enc.json"
                old_signer.save_encrypted(
                    self.state_dir,
                    file_name=archive_rel,
                    master_key=self._master_key,
                    created_at=old_rec.get("created_at") or rotated_at,
                )

            new_signer = HybridSigningKeypair.generate(key_id=new_key_id)
            new_rec = self._register_new_key(
                new_signer,
                issuer=issuer_for_new,
                prior_chain=prior_chain,
                reason=reason,
            )
            if old_was_revoked:
                new_rec["replaces_revoked_key_id"] = old_signer.key_id
                self._persist_registry()
                _atomic_write_json(
                    self._public_key_path,
                    self._build_node_public_key_doc(new_rec),
                    secret=False,
                )
            return new_signer

    def revoke_key(self, key_id: str, reason: str = "key_compromise") -> dict[str, Any]:
        """Revoke a key_id and append a CRL entry."""
        with self._lock:
            self._registry = self._load_registry_if_exists()
            rec = self._registry["keys"].get(key_id)
            if rec is None:
                raise KeyError(f"Unknown key_id: {key_id}")
            revoked_at = _utc_now_iso()
            rec["status"] = "revoked"
            rec["revoked_at"] = revoked_at
            rec["revocation_reason"] = reason

            already_in_crl = any(e.get("key_id") == key_id for e in self._registry["crl"])
            if not already_in_crl:
                self._registry["crl"].append(
                    {
                        "key_id": key_id,
                        "status": "revoked",
                        "reason": reason,
                        "revoked_at": revoked_at,
                    }
                )
            self._persist_registry()
            if self._registry.get("active_key_id") == key_id:
                _atomic_write_json(
                    self._public_key_path,
                    self._build_node_public_key_doc(rec),
                    secret=False,
                )
            return dict(rec)

    def get_key_record(self, key_id: str) -> dict[str, Any] | None:
        with self._lock:
            self._refresh_registry_if_changed()
            rec = self._registry["keys"].get(key_id)
            return dict(rec) if rec is not None else None

    def get_public_bundle(self, key_id: str) -> dict[str, Any] | None:
        rec = self.get_key_record(key_id)
        if rec is None:
            return None
        return {
            "key_id": rec["key_id"],
            "suite": rec.get("suite", _HYBRID_SIG_SUITE),
            "standards": list(rec.get("standards") or ["NIST-FIPS-204", "RFC-8032"]),
            "ed25519_public_b64": rec["ed25519_public_b64"],
            "mldsa65_public_b64": rec["mldsa65_public_b64"],
            "mldsa65_public_bytes": rec["mldsa65_public_bytes"],
        }

    def list_keys(self) -> list[dict[str, Any]]:
        with self._lock:
            self._refresh_registry_if_changed()
            return [dict(v) for v in self._registry["keys"].values()]

    def get_crl(self) -> list[dict[str, Any]]:
        with self._lock:
            self._refresh_registry_if_changed()
            return [dict(e) for e in self._registry["crl"]]

    def is_revoked(self, key_id: str) -> bool:
        with self._lock:
            self._refresh_registry_if_changed()
            rec = self._registry["keys"].get(key_id)
            if rec is not None and rec.get("status") == "revoked":
                return True
            return any(e.get("key_id") == key_id for e in self._registry["crl"])

    def verify_cert_chain(self, key_id: str | None = None) -> dict[str, Any]:
        """Cryptographically verify the certificate chain for `key_id` (or the active key)."""
        with self._lock:
            self._refresh_registry_if_changed()
            target_kid = str(key_id or self._registry.get("active_key_id") or "")
            if not target_kid:
                return {"verified": False, "reason": "missing_key_id"}
            rec = self._registry["keys"].get(target_kid)
            if rec is None:
                return {"verified": False, "key_id": target_kid, "reason": "unknown_key_id"}
            chain = list(rec.get("cert_chain") or [])
            if not chain:
                return {"verified": False, "key_id": target_kid, "reason": "empty_cert_chain"}

            prev_subject_kid: str | None = None
            revoked_issuers: list[str] = []
            for idx, entry in enumerate(chain):
                cert = entry.get("certificate")
                sig = entry.get("pq_signature")
                if not isinstance(cert, dict) or not isinstance(sig, dict):
                    return {"verified": False, "key_id": target_kid, "failed_at": idx, "reason": "malformed_cert"}
                issuer_kid = str(cert.get("issuer_key_id") or "")
                subject_kid = str(cert.get("subject_key_id") or "")
                if idx == 0:
                    if not cert.get("self_signed") or issuer_kid != subject_kid:
                        return {"verified": False, "key_id": target_kid, "failed_at": idx, "reason": "invalid_root_cert"}
                    issuer_pub = {
                        "key_id": subject_kid,
                        "ed25519_public_b64": cert.get("ed25519_public_b64"),
                        "mldsa65_public_b64": cert.get("mldsa65_public_b64"),
                    }
                else:
                    if issuer_kid != prev_subject_kid:
                        return {"verified": False, "key_id": target_kid, "failed_at": idx, "reason": "broken_cert_chain"}
                    issuer_rec = self._registry["keys"].get(issuer_kid)
                    if issuer_rec is None:
                        return {"verified": False, "key_id": target_kid, "failed_at": idx, "reason": "unknown_issuer"}
                    issuer_pub = {
                        "key_id": issuer_rec["key_id"],
                        "ed25519_public_b64": issuer_rec["ed25519_public_b64"],
                        "mldsa65_public_b64": issuer_rec["mldsa65_public_b64"],
                    }
                if issuer_kid in {e.get("key_id") for e in self._registry["crl"]}:
                    revoked_issuers.append(issuer_kid)
                sig_res = verify_hybrid_json_signature(
                    cert, sig, public_bundle=issuer_pub, require_trusted_pub=True
                )
                if not sig_res["verified"]:
                    return {
                        "verified": False,
                        "key_id": target_kid,
                        "failed_at": idx,
                        "reason": sig_res.get("reason") or "cert_signature_invalid",
                    }
                prev_subject_kid = subject_kid

            if prev_subject_kid != target_kid:
                return {"verified": False, "key_id": target_kid, "reason": "leaf_key_id_mismatch"}
            leaf_cert = chain[-1]["certificate"]
            if (
                leaf_cert.get("ed25519_public_b64") != rec.get("ed25519_public_b64")
                or leaf_cert.get("mldsa65_public_b64") != rec.get("mldsa65_public_b64")
            ):
                return {"verified": False, "key_id": target_kid, "reason": "leaf_public_key_mismatch"}
            return {
                "verified": len(revoked_issuers) == 0,
                "key_id": target_kid,
                "chain_length": len(chain),
                "revoked_issuers": revoked_issuers,
                **({"reason": "revoked_issuer_in_chain"} if revoked_issuers else {}),
            }

    def verify_with_lifecycle(
        self,
        message: bytes,
        signature_bundle: dict[str, Any],
        *,
        key_id: str | None = None,
        allow_rotated: bool = True,
    ) -> dict[str, Any]:
        """Verify a hybrid signature against the registry while enforcing active/rotated/revoked status."""
        sig_kid = signature_bundle.get("key_id")
        if key_id is not None and sig_kid and str(key_id) != str(sig_kid):
            return {
                "verified": False,
                "key_id": str(key_id),
                "reason": "key_id_mismatch",
                "suite": _HYBRID_SIG_SUITE,
            }
        target_kid = str(key_id or sig_kid or "")
        if not target_kid:
            return {
                "verified": False,
                "reason": "missing_key_id",
                "suite": _HYBRID_SIG_SUITE,
            }
        rec = self.get_key_record(target_kid)
        if rec is None:
            return {
                "verified": False,
                "key_id": target_kid,
                "reason": "unknown_key_id",
                "suite": _HYBRID_SIG_SUITE,
            }
        status = rec.get("status")
        if status not in _VALID_KEY_STATUSES:
            return {
                "verified": False,
                "key_id": target_kid,
                "reason": "invalid_key_status",
                "suite": _HYBRID_SIG_SUITE,
            }
        if status == "revoked" or self.is_revoked(target_kid):
            return {
                "verified": False,
                "key_id": target_kid,
                "key_status": "revoked",
                "reason": "key_revoked",
                "suite": _HYBRID_SIG_SUITE,
            }
        if status == "rotated" and not allow_rotated:
            return {
                "verified": False,
                "key_id": target_kid,
                "key_status": "rotated",
                "reason": "key_rotated",
                "suite": _HYBRID_SIG_SUITE,
            }
        trusted_pub = self.get_public_bundle(target_kid)
        res = verify_hybrid_signature(
            message,
            signature_bundle,
            public_bundle=trusted_pub,
            require_trusted_pub=True,
        )
        res["key_status"] = status
        return res


_DEFAULT_SIGNER: HybridSigningKeypair | None = None
_DEFAULT_SIGNER_BY_STATE_DIR: dict[str, tuple[tuple[int, int, str], HybridSigningKeypair]] = {}


def _master_key_cache_tag(master_key: bytes | str | None) -> str:
    if master_key is not None:
        raw = master_key.encode("utf-8") if isinstance(master_key, str) else bytes(master_key)
        return "exp:" + hashlib.sha256(raw).hexdigest()[:16]
    env_master = os.environ.get("OATHWARD_MASTER_KEY")
    if env_master is not None and env_master.strip():
        return "env:" + hashlib.sha256(env_master.strip().encode("utf-8")).hexdigest()[:16]
    return "file"


def get_node_signer(
    state_dir: str | Path | None = None,
    *,
    persist: bool | None = None,
    master_key: bytes | str | None = None,
) -> HybridSigningKeypair:
    """Return the node's ML-DSA-65 + Ed25519 signing identity.

    Persists encrypted key material + `node_public_key.json` lazily when `state_dir`
    is explicitly passed, `OATHWARD_STATE_DIR` is set, or `persist=True`.
    When unconfigured (`persist is None` and no env/explicit dir), returns an in-memory
    memoized singleton so tests never dirty the repository root.
    """
    global _DEFAULT_SIGNER
    env_dir = os.environ.get("OATHWARD_STATE_DIR", "").strip()
    should_persist = (
        persist if persist is not None else bool(state_dir is not None or env_dir)
    )
    with _KEY_LOCK:
        if should_persist:
            resolved = resolve_state_dir(state_dir)
            cache_key = str(resolved.resolve())
            key_file = resolved / _NODE_SIGNING_KEY_FILE
            mk_tag = _master_key_cache_tag(master_key)
            cached_entry = _DEFAULT_SIGNER_BY_STATE_DIR.get(cache_key)
            if cached_entry is not None and key_file.is_file():
                st = key_file.stat()
                fp = (st.st_mtime_ns, st.st_size, mk_tag)
                if cached_entry[0] == fp:
                    return cached_entry[1]
            mgr = KeyLifecycleManager(resolved, master_key=master_key)
            signer = mgr.ensure_active_signer()
            if key_file.is_file():
                st = key_file.stat()
                _DEFAULT_SIGNER_BY_STATE_DIR[cache_key] = (
                    (st.st_mtime_ns, st.st_size, mk_tag),
                    signer,
                )
            return signer

        if _DEFAULT_SIGNER is None:
            _DEFAULT_SIGNER = HybridSigningKeypair.generate()
        return _DEFAULT_SIGNER


def get_default_pq_signer() -> HybridSigningKeypair:
    """Lazily initialize (or load persisted) node-level ML-DSA-65 + Ed25519 signing identity."""
    return get_node_signer()


def reset_default_pq_signer() -> None:
    """Clear in-memory signer caches (useful for tests or after key rotation)."""
    global _DEFAULT_SIGNER
    with _KEY_LOCK:
        _DEFAULT_SIGNER = None
        _DEFAULT_SIGNER_BY_STATE_DIR.clear()
