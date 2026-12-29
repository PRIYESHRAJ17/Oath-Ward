"""Cross-Modal Entity Graph uniting patient identities across Text, Tabular, FHIR,
Handwritten/Scanned Rx, PDF, DICOM, QR/Barcode, and Clinical Audio under unified PSNs.

Enforces hard biological/identity vetoes (incompatible sex or birth-year mismatch)
so twins or unrelated patients sharing a surname/address are never falsely merged,
flags ambiguous/twin candidates lacking a strong ID for human review, supports
optional zero-PHI SQLite WAL persistence, and exports interactive node/edge JSON
for cross-modal graph visualization.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
import sqlite3
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.translit import canonical_latin_name, full_names_match, phonetic_key

_SALT_DOMAIN = b"OW-EGraph-v2"
_ISO_DATE_RE = re.compile(r"^(\d{4})[-/](\d{1,2})[-/](\d{1,2})$")
_COMPACT_DATE_RE = re.compile(r"^(\d{4})(\d{2})(\d{2})$")
_DMY_DATE_RE = re.compile(r"^(\d{1,2})[-/](\d{1,2})[-/](\d{4})$")


def _normalize_birth_date(raw: str) -> tuple[str, int | None]:
    """Normalize YYYY-MM-DD, YYYY/MM/DD, YYYYMMDD, and DD-MM-YYYY/DD/MM/YYYY birth dates."""
    s = str(raw or "").strip()
    if not s:
        return "", None
    m = _ISO_DATE_RE.match(s)
    if m:
        yr, mo, dy = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if 1 <= mo <= 12 and 1 <= dy <= 31:
            return f"{yr:04d}-{mo:02d}-{dy:02d}", yr
    m = _COMPACT_DATE_RE.match(s)
    if m:
        yr, mo, dy = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if 1 <= mo <= 12 and 1 <= dy <= 31:
            return f"{yr:04d}-{mo:02d}-{dy:02d}", yr
    m = _DMY_DATE_RE.match(s)
    if m:
        dy, mo, yr = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if 1 <= mo <= 12 and 1 <= dy <= 31:
            return f"{yr:04d}-{mo:02d}-{dy:02d}", yr
    if len(s) >= 4 and s[:4].isdigit():
        return s, int(s[:4])
    return s, None


@dataclass
class ModalArtifactNode:
    artifact_id: str
    modality: str  # text | tabular | fhir | rx_image | pdf | dicom | qr | audio
    psn: str
    strong_ids_hashed: list[str] = field(default_factory=list)
    name_phonetic: str = ""
    raw_name_norm: str = ""
    sex: str = ""
    birth_year: int | None = None
    birth_date: str = ""
    district: str = ""
    village: str = ""
    clinical_tags: list[str] = field(default_factory=list)


def _resolve_salt(secret_salt: bytes | None) -> tuple[bytes, str]:
    """Resolve graph HMAC/BLAKE2b salt with zero hardcoded literal fallbacks."""
    if secret_salt is not None:
        if not isinstance(secret_salt, (bytes, bytearray)) or len(secret_salt) == 0:
            raise ValueError("secret_salt must be non-empty bytes")
        return bytes(secret_salt), "explicit"
    master_key = os.environ.get("OATHWARD_MASTER_KEY")
    if master_key:
        derived = hashlib.blake2b(
            master_key.encode("utf-8"),
            digest_size=32,
            person=_SALT_DOMAIN,
        ).digest()
        return derived, "env_master_key"
    return secrets.token_bytes(32), "ephemeral_csprng"


class CrossModalEntityGraph:
    """Cross-modal patient entity graph with deterministic conflict-checked merging,
    twin/ambiguity review flagging, optional SQLite WAL persistence, and zero-PHI export."""

    def __init__(
        self,
        secret_salt: bytes | None = None,
        *,
        db_path: str | Path | None = None,
        state_dir: str | Path | None = None,
    ) -> None:
        self._salt, self._salt_source = _resolve_salt(secret_salt)
        self._mac_key = hashlib.blake2b(self._salt, digest_size=32, person=_SALT_DOMAIN).digest()
        self._salt_mismatch = False
        self._lock = threading.Lock()
        self._nodes: list[ModalArtifactNode] = []
        self._clusters: list[dict[str, Any]] = []
        self._node_cluster_psn: dict[str, str] = {}
        self._review_flags: list[dict[str, Any]] = []

        self.db_path: Path | None = None
        if db_path is not None:
            self.db_path = Path(db_path)
        elif state_dir is not None:
            self.db_path = Path(state_dir) / "entity_graph.sqlite"

        self._conn: sqlite3.Connection | None = None
        if self.db_path is not None:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.execute("PRAGMA busy_timeout=5000;")
            self._init_schema()
            self._load_from_db(explicit_salt=(secret_salt is not None))

    @property
    def salt_mismatch(self) -> bool:
        """True when loaded persisted graph used a different salt than this instance."""
        return self._salt_mismatch

    def _init_schema(self) -> None:
        assert self._conn is not None
        with self._conn:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS graph_meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS graph_clusters (
                    cluster_psn TEXT PRIMARY KEY,
                    sex TEXT NOT NULL DEFAULT '',
                    birth_year INTEGER,
                    birth_date TEXT NOT NULL DEFAULT '',
                    district TEXT NOT NULL DEFAULT '',
                    village TEXT NOT NULL DEFAULT '',
                    strong_ids_json TEXT NOT NULL DEFAULT '[]',
                    modalities_json TEXT NOT NULL DEFAULT '[]',
                    name_phonetics_json TEXT NOT NULL DEFAULT '[]'
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS graph_nodes (
                    created_seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    artifact_id TEXT NOT NULL UNIQUE,
                    modality TEXT NOT NULL,
                    psn TEXT NOT NULL,
                    cluster_psn TEXT NOT NULL,
                    strong_ids_json TEXT NOT NULL DEFAULT '[]',
                    name_phonetic TEXT NOT NULL DEFAULT '',
                    sex TEXT NOT NULL DEFAULT '',
                    birth_year INTEGER,
                    birth_date TEXT NOT NULL DEFAULT '',
                    district TEXT NOT NULL DEFAULT '',
                    village TEXT NOT NULL DEFAULT '',
                    clinical_tags_json TEXT NOT NULL DEFAULT '[]'
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS graph_edges (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    cluster_psn TEXT NOT NULL,
                    source_id TEXT NOT NULL,
                    target_id TEXT NOT NULL,
                    reason TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS graph_review_flags (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    flag_type TEXT NOT NULL,
                    artifact_id TEXT NOT NULL,
                    candidate_artifact_id TEXT NOT NULL,
                    candidate_psn TEXT NOT NULL,
                    shared_attributes_json TEXT NOT NULL DEFAULT '[]',
                    reason TEXT NOT NULL
                )
                """
            )
            fp = hashlib.sha256(self._salt).hexdigest()
            self._conn.execute(
                "INSERT OR IGNORE INTO graph_meta (key, value) VALUES ('salt_fingerprint', ?)",
                (fp,),
            )

    def _load_from_db(self, *, explicit_salt: bool = False) -> None:
        assert self._conn is not None
        meta_row = self._conn.execute(
            "SELECT value FROM graph_meta WHERE key = 'salt_fingerprint'"
        ).fetchone()
        cnt_row = self._conn.execute("SELECT COUNT(*) FROM graph_nodes").fetchone()
        has_rows = bool(cnt_row and int(cnt_row[0]) > 0)
        current_fp = hashlib.sha256(self._salt).hexdigest()
        if meta_row and has_rows and str(meta_row[0]) != current_fp:
            self._salt_mismatch = True
            if explicit_salt:
                self._conn.close()
                self._conn = None
                raise ValueError(
                    "secret_salt does not match persisted entity graph salt_fingerprint"
                )

        cluster_map: dict[str, dict[str, Any]] = {}
        cur = self._conn.execute(
            """
            SELECT cluster_psn, sex, birth_year, birth_date, district, village,
                   strong_ids_json, modalities_json, name_phonetics_json
            FROM graph_clusters
            ORDER BY rowid ASC
            """
        )
        for row in cur.fetchall():
            cl = {
                "cluster_psn": row[0],
                "artifacts": [],
                "modalities": set(json.loads(row[7] or "[]")),
                "strong_ids": set(json.loads(row[6] or "[]")),
                "names": set(),  # Raw/Latin names are NEVER persisted to SQLite
                "name_phonetics": set(json.loads(row[8] or "[]")),
                "sex": row[1] or "",
                "birth_year": int(row[2]) if row[2] is not None else None,
                "birth_date": row[3] or "",
                "district": row[4] or "",
                "village": row[5] or "",
                "edges": [],
            }
            cluster_map[cl["cluster_psn"]] = cl
            self._clusters.append(cl)

        ncur = self._conn.execute(
            """
            SELECT artifact_id, modality, psn, cluster_psn, strong_ids_json,
                   name_phonetic, sex, birth_year, birth_date, district, village, clinical_tags_json
            FROM graph_nodes
            ORDER BY created_seq ASC
            """
        )
        for row in ncur.fetchall():
            node = ModalArtifactNode(
                artifact_id=row[0],
                modality=row[1],
                psn=row[2],
                strong_ids_hashed=json.loads(row[4] or "[]"),
                name_phonetic=row[5] or "",
                raw_name_norm="",
                sex=row[6] or "",
                birth_year=int(row[7]) if row[7] is not None else None,
                birth_date=row[8] or "",
                district=row[9] or "",
                village=row[10] or "",
                clinical_tags=json.loads(row[11] or "[]"),
            )
            self._nodes.append(node)
            self._node_cluster_psn[node.artifact_id] = row[3]
            cl = cluster_map.get(row[3])
            if cl is not None:
                cl["artifacts"].append(
                    {
                        "artifact_id": node.artifact_id,
                        "modality": node.modality,
                        "clinical_tags": node.clinical_tags,
                    }
                )

        ecur = self._conn.execute(
            "SELECT cluster_psn, source_id, target_id, reason FROM graph_edges ORDER BY id ASC"
        )
        for row in ecur.fetchall():
            cl = cluster_map.get(row[0])
            if cl is not None:
                cl["edges"].append(
                    {
                        "source": row[1],
                        "target": row[2],
                        "reason": row[3],
                    }
                )

        fcur = self._conn.execute(
            """
            SELECT flag_type, artifact_id, candidate_artifact_id, candidate_psn,
                   shared_attributes_json, reason
            FROM graph_review_flags
            ORDER BY id ASC
            """
        )
        for row in fcur.fetchall():
            self._review_flags.append(
                {
                    "flag_type": row[0],
                    "artifact_id": row[1],
                    "candidate_artifact_id": row[2],
                    "candidate_psn": row[3],
                    "shared_attributes": json.loads(row[4] or "[]"),
                    "reason": row[5],
                }
            )

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                self._conn.close()
                self._conn = None

    def __enter__(self) -> CrossModalEntityGraph:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _hash_id(self, val: str) -> str:
        norm = "".join(ch for ch in val.upper() if ch.isalnum())
        return hashlib.blake2b(
            norm.encode("utf-8"),
            key=self._mac_key,
            digest_size=16,
            person=b"OW-ID-v2",
        ).hexdigest()

    def _hash_field(self, domain: bytes, val: str) -> str:
        """Keyed domain-separated BLAKE2b digest so quasi-identifiers never touch disk in plaintext."""
        if not val:
            return ""
        if val.startswith("h:") and len(val) == 34:
            return val
        digest = hashlib.blake2b(
            val.encode("utf-8"),
            key=self._mac_key,
            digest_size=16,
            person=domain[:16],
        ).hexdigest()
        return f"h:{digest}"

    def _check_twin_ambiguity(
        self,
        node: ModalArtifactNode,
        existing_nodes: list[ModalArtifactNode],
    ) -> list[dict[str, Any]]:
        """Detect candidate twin/ambiguity collisions sharing date/sex/location without a strong ID."""
        flags: list[dict[str, Any]] = []
        node_ids = set(node.strong_ids_hashed)
        for other in existing_nodes:
            if other.artifact_id == node.artifact_id:
                continue
            other_ids = set(other.strong_ids_hashed)
            # If both carry strong IDs (shared anchor OR distinct proven IDs), not an ID-less ambiguity
            if node_ids and other_ids:
                continue

            date_match = False
            date_attr = ""
            if node.birth_date and other.birth_date:
                if node.birth_date == other.birth_date:
                    date_match = True
                    date_attr = "birth_date"
            elif node.birth_year is not None and other.birth_year is not None:
                if node.birth_year == other.birth_year:
                    date_match = True
                    date_attr = "birth_year"

            sex_match = bool(node.sex and other.sex and node.sex == other.sex)

            loc_match = False
            loc_attr = ""
            if node.village and other.village:
                if node.village == other.village:
                    loc_match = True
                    loc_attr = "village"
            elif node.district and other.district:
                if node.district == other.district:
                    loc_match = True
                    loc_attr = "district"

            if date_match and sex_match and loc_match:
                cand_psn = self._node_cluster_psn.get(other.artifact_id, other.psn)
                flags.append(
                    {
                        "flag_type": "TWIN_OR_AMBIGUITY_REVIEW",
                        "artifact_id": node.artifact_id,
                        "candidate_artifact_id": other.artifact_id,
                        "candidate_psn": cand_psn,
                        "shared_attributes": [date_attr, "sex", loc_attr],
                        "reason": "shared_demographics_without_strong_id",
                    }
                )
        return flags

    def _persist_addition(
        self,
        node: ModalArtifactNode,
        cluster: dict[str, Any],
        new_edge: dict[str, Any] | None,
        new_flags: list[dict[str, Any]],
    ) -> None:
        if self._conn is None:
            return
        with self._conn:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO graph_clusters (
                    cluster_psn, sex, birth_year, birth_date, district, village,
                    strong_ids_json, modalities_json, name_phonetics_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    cluster["cluster_psn"],
                    cluster["sex"],
                    cluster["birth_year"],
                    cluster["birth_date"],
                    cluster["district"],
                    cluster["village"],
                    json.dumps(sorted(cluster["strong_ids"])),
                    json.dumps(sorted(cluster["modalities"])),
                    json.dumps(sorted(cluster["name_phonetics"])),
                ),
            )
            self._conn.execute(
                """
                INSERT OR REPLACE INTO graph_nodes (
                    artifact_id, modality, psn, cluster_psn, strong_ids_json,
                    name_phonetic, sex, birth_year, birth_date, district, village, clinical_tags_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    node.artifact_id,
                    node.modality,
                    node.psn,
                    cluster["cluster_psn"],
                    json.dumps(node.strong_ids_hashed),
                    node.name_phonetic,
                    node.sex,
                    node.birth_year,
                    node.birth_date,
                    node.district,
                    node.village,
                    json.dumps(node.clinical_tags),
                ),
            )
            if new_edge is not None:
                self._conn.execute(
                    """
                    INSERT INTO graph_edges (cluster_psn, source_id, target_id, reason)
                    VALUES (?, ?, ?, ?)
                    """,
                    (
                        cluster["cluster_psn"],
                        new_edge["source"],
                        new_edge["target"],
                        new_edge["reason"],
                    ),
                )
            for fl in new_flags:
                self._conn.execute(
                    """
                    INSERT INTO graph_review_flags (
                        flag_type, artifact_id, candidate_artifact_id, candidate_psn,
                        shared_attributes_json, reason
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        fl["flag_type"],
                        fl["artifact_id"],
                        fl["candidate_artifact_id"],
                        fl["candidate_psn"],
                        json.dumps(fl["shared_attributes"]),
                        fl["reason"],
                    ),
                )

    def add_artifact(
        self,
        artifact_id: str,
        modality: str,
        psn: str,
        *,
        strong_ids: list[str] | None = None,
        name: str = "",
        sex: str = "",
        birth_year: int | None = None,
        birth_date: str = "",
        district: str = "",
        village: str = "",
        clinical_tags: list[str] | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            if self._salt_mismatch:
                raise ValueError(
                    "Cannot add artifacts: graph salt does not match persisted salt_fingerprint"
                )
            if artifact_id in self._node_cluster_psn:
                raise ValueError(f"Duplicate artifact_id: {artifact_id}")

            hashed_ids = sorted({self._hash_id(v) for v in (strong_ids or []) if v and v.strip()})
            norm_bdate, parsed_year = _normalize_birth_date(birth_date)
            eff_birth_year = int(birth_year) if birth_year is not None else parsed_year
            raw_phonetic = phonetic_key(name) if name else ""
            raw_district = district.strip().casefold() if district else ""
            raw_village = village.strip().casefold() if village else ""
            node = ModalArtifactNode(
                artifact_id=artifact_id,
                modality=modality,
                psn=psn,
                strong_ids_hashed=hashed_ids,
                name_phonetic=self._hash_field(b"OW-PHON-v2", raw_phonetic),
                raw_name_norm=canonical_latin_name(name) if name else "",
                sex=sex.strip().upper()[:1] if sex else "",
                birth_year=eff_birth_year,
                birth_date=self._hash_field(b"OW-BDATE-v2", norm_bdate),
                district=self._hash_field(b"OW-DIST-v2", raw_district),
                village=self._hash_field(b"OW-VILL-v2", raw_village),
                clinical_tags=list(clinical_tags or []),
            )
            prior_nodes = list(self._nodes)

            # Find best matching existing cluster subject to hard biological vetoes
            matched_cluster: dict[str, Any] | None = None
            match_reason = "new_cluster"
            for cl in self._clusters:
                # Hard veto 1: sex conflict
                if node.sex and cl["sex"] and node.sex != cl["sex"]:
                    continue
                # Hard veto 2: birth year conflict (>1 year gap)
                if node.birth_year is not None and cl["birth_year"] is not None:
                    if abs(node.birth_year - cl["birth_year"]) > 1:
                        continue
                # Strong ID intersection (QR UHID == DICOM PatientID == FHIR MRN, etc.)
                if node.strong_ids_hashed and (set(node.strong_ids_hashed) & cl["strong_ids"]):
                    # Even on strong ID, check name veto if both names clearly contradict (twin sharing phone)
                    if node.raw_name_norm and cl["names"] and not any(
                        full_names_match(node.raw_name_norm, n) for n in cl["names"]
                    ):
                        continue
                    matched_cluster = cl
                    match_reason = "strong_id_cross_modal_link"
                    break
                # Cross-script phonetic full-name match + demographic consistency
                if node.raw_name_norm and cl["names"]:
                    if any(full_names_match(node.raw_name_norm, n) for n in cl["names"]):
                        if (node.birth_year is not None and cl["birth_year"] is not None) or (
                            node.district and cl["district"] and node.district == cl["district"]
                        ) or (
                            node.village and cl["village"] and node.village == cl["village"]
                        ):
                            matched_cluster = cl
                            match_reason = "trilingual_phonetic_cross_modal_link"
                            break
                elif node.name_phonetic and cl.get("name_phonetics") and node.name_phonetic in cl["name_phonetics"]:
                    # Reloaded cluster fallback (raw names not persisted to disk)
                    if (
                        (node.birth_year is not None and cl["birth_year"] is not None)
                        or (node.district and cl["district"] and node.district == cl["district"])
                        or (node.village and cl["village"] and node.village == cl["village"])
                    ):
                        matched_cluster = cl
                        match_reason = "trilingual_phonetic_cross_modal_link"
                        break

            # Flag twin/ambiguity collisions when sharing date/sex/village(district) without a strong ID
            new_flags = self._check_twin_ambiguity(node, prior_nodes)

            new_edge: dict[str, Any] | None = None
            if matched_cluster is None:
                matched_cluster = {
                    "cluster_psn": node.psn,
                    "artifacts": [],
                    "modalities": set(),
                    "strong_ids": set(),
                    "names": set(),
                    "name_phonetics": set(),
                    "sex": node.sex,
                    "birth_year": node.birth_year,
                    "birth_date": node.birth_date,
                    "district": node.district,
                    "village": node.village,
                    "edges": [],
                }
                self._clusters.append(matched_cluster)
            else:
                prev_art = matched_cluster["artifacts"][-1]["artifact_id"]
                new_edge = {
                    "source": prev_art,
                    "target": node.artifact_id,
                    "reason": match_reason,
                }
                matched_cluster["edges"].append(new_edge)
                if not matched_cluster["sex"] and node.sex:
                    matched_cluster["sex"] = node.sex
                if matched_cluster["birth_year"] is None and node.birth_year is not None:
                    matched_cluster["birth_year"] = node.birth_year
                if not matched_cluster["birth_date"] and node.birth_date:
                    matched_cluster["birth_date"] = node.birth_date
                if not matched_cluster["district"] and node.district:
                    matched_cluster["district"] = node.district
                if not matched_cluster["village"] and node.village:
                    matched_cluster["village"] = node.village

            matched_cluster["strong_ids"].update(node.strong_ids_hashed)
            if node.raw_name_norm:
                matched_cluster["names"].add(node.raw_name_norm)
            if node.name_phonetic:
                matched_cluster.setdefault("name_phonetics", set()).add(node.name_phonetic)
            matched_cluster["modalities"].add(node.modality)
            matched_cluster["artifacts"].append(
                {
                    "artifact_id": node.artifact_id,
                    "modality": node.modality,
                    "clinical_tags": node.clinical_tags,
                }
            )
            self._nodes.append(node)
            self._node_cluster_psn[node.artifact_id] = matched_cluster["cluster_psn"]
            self._review_flags.extend(new_flags)

            self._persist_addition(node, matched_cluster, new_edge, new_flags)

            return {
                "artifact_id": node.artifact_id,
                "unified_psn": matched_cluster["cluster_psn"],
                "match_reason": match_reason,
                "review_required": bool(new_flags),
                "review_flags": new_flags,
            }

    def export_summary(self) -> dict[str, Any]:
        """Return zero-PHI graph topology (never includes raw names or raw IDs)."""
        with self._lock:
            clusters_out = []
            multi_modal_count = 0
            for cl in self._clusters:
                mods = sorted(cl["modalities"])
                if len(mods) > 1:
                    multi_modal_count += 1
                clusters_out.append(
                    {
                        "unified_psn": cl["cluster_psn"],
                        "modalities": mods,
                        "artifact_count": len(cl["artifacts"]),
                        "artifacts": list(cl["artifacts"]),
                        "edges": list(cl["edges"]),
                    }
                )
            return {
                "total_artifacts": len(self._nodes),
                "unified_patients": len(clusters_out),
                "cross_modal_patients": multi_modal_count,
                "ambiguity_review_count": len(self._review_flags),
                "review_flags": list(self._review_flags),
                "clusters": clusters_out,
            }

    def export_graph_json(self) -> dict[str, Any]:
        """Export zero-PHI interactive node/edge JSON linking QR <-> DICOM <-> PDF <-> Audio <-> FHIR."""
        with self._lock:
            flagged_ids: set[str] = set()
            for fl in self._review_flags:
                flagged_ids.add(fl["artifact_id"])
                flagged_ids.add(fl["candidate_artifact_id"])

            modality_by_artifact: dict[str, str] = {n.artifact_id: n.modality for n in self._nodes}
            modality_counts: dict[str, int] = {}
            nodes_out: list[dict[str, Any]] = []
            edges_out: list[dict[str, Any]] = []
            bridge_counts: dict[tuple[str, str], int] = {}
            multi_modal_count = 0

            for n in self._nodes:
                modality_counts[n.modality] = modality_counts.get(n.modality, 0) + 1
                nodes_out.append(
                    {
                        "id": n.artifact_id,
                        "type": "artifact",
                        "modality": n.modality,
                        "unified_psn": self._node_cluster_psn.get(n.artifact_id, n.psn),
                        "clinical_tags": list(n.clinical_tags),
                        "review_required": n.artifact_id in flagged_ids,
                    }
                )

            edge_idx = 0
            for cl in self._clusters:
                psn_id = cl["cluster_psn"]
                mods = sorted(cl["modalities"])
                if len(mods) > 1:
                    multi_modal_count += 1
                nodes_out.append(
                    {
                        "id": f"psn:{psn_id}",
                        "type": "patient_psn",
                        "modality": "psn_hub",
                        "unified_psn": psn_id,
                        "modalities": mods,
                        "artifact_count": len(cl["artifacts"]),
                        "review_required": any(a["artifact_id"] in flagged_ids for a in cl["artifacts"]),
                    }
                )
                for art in cl["artifacts"]:
                    edge_idx += 1
                    edges_out.append(
                        {
                            "id": f"e-{edge_idx}",
                            "source": f"psn:{psn_id}",
                            "target": art["artifact_id"],
                            "kind": "patient_cluster",
                            "reason": "unified_psn_membership",
                            "source_modality": "psn_hub",
                            "target_modality": art["modality"],
                        }
                    )
                for ed in cl["edges"]:
                    edge_idx += 1
                    src_mod = modality_by_artifact.get(ed["source"], "unknown")
                    dst_mod = modality_by_artifact.get(ed["target"], "unknown")
                    edges_out.append(
                        {
                            "id": f"e-{edge_idx}",
                            "source": ed["source"],
                            "target": ed["target"],
                            "kind": "cross_modal_link",
                            "reason": ed["reason"],
                            "source_modality": src_mod,
                            "target_modality": dst_mod,
                        }
                    )
                    if src_mod != dst_mod:
                        pair = tuple(sorted((src_mod, dst_mod)))
                        bridge_counts[pair] = bridge_counts.get(pair, 0) + 1

            for fl in self._review_flags:
                edge_idx += 1
                src_mod = modality_by_artifact.get(fl["artifact_id"], "unknown")
                dst_mod = modality_by_artifact.get(fl["candidate_artifact_id"], "unknown")
                edges_out.append(
                    {
                        "id": f"e-{edge_idx}",
                        "source": fl["artifact_id"],
                        "target": fl["candidate_artifact_id"],
                        "kind": "ambiguity_review",
                        "reason": fl["reason"],
                        "shared_attributes": list(fl["shared_attributes"]),
                        "source_modality": src_mod,
                        "target_modality": dst_mod,
                    }
                )

            modality_bridges = [
                {"source_modality": pair[0], "target_modality": pair[1], "count": cnt}
                for pair, cnt in sorted(bridge_counts.items())
            ]

            return {
                "schema": "oathward.entity_graph.v2",
                "zero_phi": True,
                "salt_source": self._salt_source,
                "stats": {
                    "total_artifacts": len(self._nodes),
                    "unified_patients": len(self._clusters),
                    "cross_modal_patients": multi_modal_count,
                    "node_count": len(nodes_out),
                    "edge_count": len(edges_out),
                    "ambiguity_review_count": len(self._review_flags),
                    "modality_counts": modality_counts,
                },
                "nodes": nodes_out,
                "edges": edges_out,
                "modality_bridges": modality_bridges,
                "review_flags": list(self._review_flags),
            }
