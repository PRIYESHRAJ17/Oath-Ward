"""HIPS-v2 SORV-Hardened Surrogate Replacement Engine (EN / HI / KN).

Addresses Single-Occurrence Re-identification Vulnerability (SORV) and LLM Parrot attacks by:
1. Mapping distinct PII tokens into frequency-flattened equivalence buckets (deterministic per secret).
2. Preserving script consistency (English -> English, Hindi -> Devanagari, Kannada -> Kannada)
   and optional grammatical gender (`M`/`F`/`N`) across 100+ culturally natural names per script.
3. Keyed HKDF-SHA256 masked Aadhaar surrogates (`XXXX-XXXX-<hmac4>`, never static `0000`).
4. Document-wide collision guard ensuring two distinct patients in the same document never share a surrogate.
5. Empirical `verify_sorv_flattening()` entropy & max-occurrence flatness verification helper.
"""
from __future__ import annotations

import hashlib
import hmac
import math
import os
import re
import secrets
from collections import Counter
from typing import Any

from src.translit import has_devanagari, has_kannada


def _hkdf_sha256(ikm: bytes, salt: bytes, info: bytes, length: int = 32) -> bytes:
    """Minimal stdlib HKDF-SHA256 (RFC 5869) subkey derivation."""
    prk = hmac.new(salt, ikm, hashlib.sha256).digest()
    okm = bytearray()
    t = b""
    counter = 1
    while len(okm) < length:
        t = hmac.new(prk, t + info + bytes([counter]), hashlib.sha256).digest()
        okm.extend(t)
        counter += 1
    return bytes(okm[:length])


# ---------------------------------------------------------------------------
# Purely synthetic, culturally natural gendered (M / F / N) surrogate pools
# (116 unique first names + 42 unique surnames + 28 localities per script)
# ---------------------------------------------------------------------------

_EN_FIRST_M = (
    "Aravind", "Deepak", "Harish", "Madhav", "Prakash", "Raghav", "Tarun", "Varun",
    "Gopal", "Siddharth", "Karthik", "Nikhil", "Vivek", "Sandeep", "Rajesh", "Mahesh",
    "Suresh", "Ramesh", "Girish", "Naveen", "Prasad", "Chetan", "Vikram", "Sanjay",
    "Ajay", "Mohan", "Dinesh", "Satish", "Yogesh", "Hemant", "Gaurav", "Manish",
    "Pankaj", "Ashish", "Abhishek", "Rohit", "Sumit", "Anil", "Sunil", "Praveen",
    "Vinay", "Santosh", "Devendra", "Bharat",
)
_EN_FIRST_F = (
    "Kavya", "Lakshmi", "Nandini", "Sandhya", "Usha", "Yamini", "Bhavna", "Ananya",
    "Deepa", "Divya", "Priya", "Sneha", "Swati", "Pooja", "Meera", "Radha",
    "Rekha", "Geeta", "Savita", "Anita", "Sunita", "Kalpana", "Sadhana", "Shobha",
    "Latha", "Sudha", "Shalini", "Neha", "Ritu", "Komal", "Pallavi", "Vaishali",
    "Archana", "Rashmi", "Gayathri", "Shruti", "Bhargavi", "Padma", "Vijaya", "Sujata",
    "Aarti", "Jyoti", "Kalyani", "Hemalatha",
)
_EN_FIRST_N = (
    "Kiran", "Suman", "Sagar", "Chandra", "Shashi", "Darshan", "Charan", "Pavan",
    "Nayan", "Surya", "Arya", "Roshan", "Anoop", "Mithun", "Nitin", "Harsha",
    "Bala", "Jaya", "Kamal", "Manu", "Noor", "Prem", "Raji", "Shree",
    "Tejas", "Uday", "Vani", "Yash",
)
def _interleave_gendered(
    male: tuple[str, ...],
    female: tuple[str, ...],
    neutral: tuple[str, ...],
) -> tuple[str, ...]:
    """Interleave M/F/N pools round-robin so small SORV buckets stay gender-balanced."""
    out: list[str] = []
    max_len = max(len(male), len(female), len(neutral))
    for i in range(max_len):
        if i < len(male):
            out.append(male[i])
        if i < len(female):
            out.append(female[i])
        if i < len(neutral):
            out.append(neutral[i])
    return tuple(out)


_EN_FIRST = _interleave_gendered(_EN_FIRST_M, _EN_FIRST_F, _EN_FIRST_N)
_EN_LAST = (
    "Rao", "Iyer", "Nair", "Desai", "Kulkarni", "Reddy", "Bose", "Patil",
    "Joshi", "Verma", "Menon", "Bhat", "Saxena", "Chauhan", "Pillai", "Hegde",
    "Kamath", "Shetty", "Deshpande", "Pandey", "Mishra", "Tiwari", "Gupta", "Sharma",
    "Murthy", "Acharya", "Shukla", "Pathak", "Trivedi", "Yadav", "Thakur", "Rathore",
    "Kapoor", "Malhotra", "Mehta", "Banerjee", "Chatterjee", "Mukherjee", "Prabhu", "Shenoy",
    "Pai", "Nayak",
)

_HI_FIRST_M = (
    "अरविंद", "दीपक", "हरीश", "माधव", "प्रकाश", "राघव", "तरुण", "वरुण",
    "गोपाल", "सिद्धार्थ", "कार्तिक", "निखिल", "विवेक", "संदीप", "राजेश", "महेश",
    "सुरेश", "रमेश", "गिरीश", "नवीन", "प्रसाद", "चेतन", "विक्रम", "संजय",
    "अजय", "मोहन", "दिनेश", "सतीश", "योगेश", "हेमंत", "गौरव", "मनीष",
    "पंकज", "आशीष", "अभिषेक", "रोहित", "सुमित", "अनिल", "सुनील", "प्रवीण",
    "विनय", "संतोष", "देवेंद्र", "भरत",
)
_HI_FIRST_F = (
    "काव्या", "लक्ष्मी", "नंदिनी", "संध्या", "उषा", "यामिनी", "भावना", "अनन्या",
    "दीपा", "दिव्या", "प्रिया", "स्नेहा", "स्वाति", "पूजा", "मीरा", "राधा",
    "रेखा", "गीता", "सविता", "अनीता", "सुनीता", "कल्पना", "साधना", "शोभा",
    "लता", "सुधा", "शालिनी", "नेहा", "ऋतु", "कोमल", "पल्लवी", "वैशाली",
    "अर्चना", "रश्मि", "गायत्री", "श्रुति", "भार्गवी", "पद्मा", "विजया", "सुजाता",
    "आरती", "ज्योति", "कल्याणी", "हेमलता",
)
_HI_FIRST_N = (
    "किरण", "सुमन", "सागर", "चंद्र", "शशि", "दर्शन", "चरण", "पवन",
    "नयन", "सूर्य", "आर्य", "रोशन", "अनूप", "मिथुन", "नितिन", "हर्ष",
    "बाला", "जया", "कमल", "मनु", "नूर", "प्रेम", "राजी", "श्री",
    "तेजस", "उदय", "वाणी", "यश",
)
_HI_FIRST = _interleave_gendered(_HI_FIRST_M, _HI_FIRST_F, _HI_FIRST_N)
_HI_LAST = (
    "वर्मा", "जोशी", "तिवारी", "पांडे", "मिश्रा", "सक्सेना", "चौहान", "राठौर",
    "गुप्ता", "पाठक", "त्रिवेदी", "यादव", "ठाकुर", "चतुर्वेदी", "द्विवेदी", "शुक्ला",
    "शर्मा", "दुबे", "त्रिपाठी", "उपाध्याय", "श्रीवास्तव", "भटनागर", "माथुर", "मेहता",
    "कपूर", "मल्होत्रा", "खन्ना", "अग्रवाल", "बंसल", "गोयल", "मित्तल", "सिंघल",
    "चौधरी", "सैनी", "पाल", "माली", "सोलंकी", "परमार", "कुलकर्णी", "देशपांडे",
    "पाटिल", "नायर",
)

_KN_FIRST_M = (
    "ಅರವಿಂದ", "ದೀಪಕ್", "ಹರೀಶ್", "ಮಾಧವ", "ಪ್ರಕಾಶ್", "ರಾಘವ", "ತರುಣ್", "ವರುಣ್",
    "ಗೋಪಾಲ", "ಸಿದ್ಧಾರ್ಥ", "ಕಾರ್ತಿಕ್", "ನಿಖಿಲ್", "ವಿವೇಕ್", "ಸಂದೀಪ್", "ರಾಜೇಶ್", "ಮಹೇಶ್",
    "ಸುರೇಶ್", "ರಮೇಶ್", "ಗಿರೀಶ್", "ನವೀನ್", "ಪ್ರಸಾದ್", "ಚೇತನ್", "ವಿಕ್ರಮ್", "ಸಂಜಯ್",
    "ಅಜಯ್", "ಮೋಹನ್", "ದಿನೇಶ್", "ಸತೀಶ್", "ಯೋಗೇಶ್", "ಹೇಮಂತ್", "ಗೌರವ್", "ಮನೀಶ್",
    "ಪಂಕಜ್", "ಆಶೀಶ್", "ಅಭಿಷೇಕ್", "ರೋಹಿತ್", "ಸುಮಿತ್", "ಅನಿಲ್", "ಸುನಿಲ್", "ಪ್ರವೀಣ್",
    "ವಿನಯ್", "ಸಂತೋಷ್", "ದೇವೇಂದ್ರ", "ಭರತ್",
)
_KN_FIRST_F = (
    "ಕಾವ್ಯ", "ಲಕ್ಷ್ಮಿ", "ನಂದಿನಿ", "ಸಂಧ್ಯಾ", "ಉಷಾ", "ಯಾಮಿನಿ", "ಭಾವನಾ", "ಅನನ್ಯ",
    "ದೀಪಾ", "ದಿವ್ಯಾ", "ಪ್ರಿಯಾ", "ಸ್ನೇಹಾ", "ಸ್ವಾತಿ", "ಪೂಜಾ", "ಮೀರಾ", "ರಾಧಾ",
    "ರೇಖಾ", "ಗೀತಾ", "ಸವಿತಾ", "ಅನಿತಾ", "ಸುನಿತಾ", "ಕಲ್ಪನಾ", "ಸಾಧನಾ", "ಶೋಭಾ",
    "ಲತಾ", "ಸುಧಾ", "ಶಾಲಿನಿ", "ನೇಹಾ", "ಋತು", "ಕೋಮಲ", "ಪಲ್ಲವಿ", "ವೈಶಾಲಿ",
    "ಅರ್ಚನಾ", "ರಶ್ಮಿ", "ಗಾಯತ್ರಿ", "ಶ್ರುತಿ", "ಭಾರ್ಗವಿ", "ಪದ್ಮಾ", "ವಿಜಯಾ", "ಸುಜಾತಾ",
    "ಆರತಿ", "ಜ್ಯೋತಿ", "ಕಲ್ಯಾಣಿ", "ಹೇಮಲತಾ",
)
_KN_FIRST_N = (
    "ಕಿರಣ್", "ಸುಮನ್", "ಸಾಗರ್", "ಚಂದ್ರ", "ಶಶಿ", "ದರ್ಶನ್", "ಚರಣ್", "ಪವನ್",
    "ನಯನ್", "ಸೂರ್ಯ", "ಆರ್ಯ", "ರೋಷನ್", "ಅನೂಪ್", "ಮಿಥುನ್", "ನಿತಿನ್", "ಹರ್ಷ",
    "ಬಾಲ", "ಜಯ", "ಕಮಲ್", "ಮನು", "ನೂರ್", "ಪ್ರೇಮ್", "ರಾಜಿ", "ಶ್ರೀ",
    "ತೇಜಸ್", "ಉದಯ್", "ವಾಣಿ", "ಯಶ್",
)
_KN_FIRST = _interleave_gendered(_KN_FIRST_M, _KN_FIRST_F, _KN_FIRST_N)
_KN_LAST = (
    "ರಾವ್", "ಹೆಗ್ಡೆ", "ಭಟ್", "ಕುಲಕರ್ಣಿ", "ಪಾಟೀಲ್", "ದೇಶಪಾಂಡೆ", "ಶೆಟ್ಟಿ", "ಕಾಮತ್",
    "ನಾಯಕ್", "ಆಚಾರ್ಯ", "ಶರ್ಮಾ", "ಮೂರ್ತಿ", "ಪ್ರಭು", "ಜೋಶಿ", "ಪೈ", "ರಂಗನಾಥ್",
    "ಶೆಣೈ", "ದೇಸಾಯಿ", "ಕಿಣಿ", "ಉಪಾಧ್ಯ", "ಮಲ್ಯ", "ಬಲ್ಲಾಳ್", "ಆಳ್ವ", "ಹೊಲ್ಲ",
    "ಅಡಿಗ", "ಸಾಮಗ", "ಕೋಡೂರ್", "ಪುತ್ರನ್", "ಭಂಡಾರಿ", "ಕಾರ್ಣಿಕ್", "ವರ್ಮ", "ಗುಪ್ತ",
    "ತಿವಾರಿ", "ಪಾಂಡೆ", "ಮಿಶ್ರ", "ನಾಯರ್", "ಮೆನನ್", "ರೆಡ್ಡಿ", "ಅಯ್ಯರ್", "ಪಿಲ್ಲೈ",
    "ಸಕ್ಸೇನಾ", "ಚೌಹಾಣ್",
)

_EN_VILLAGES = (
    "Shantinagar", "Rajajinagar", "Indiranagar", "Vijayanagar", "Adarshnagar", "Kalyanpur",
    "Govindpur", "Ramnagar", "Krishnapur", "Suryanagar", "Lakshmipur", "Vidyanagar",
    "Jayanagar", "Basavanagudi", "Malleshwaram", "Sadashivanagar", "Ashoknagar", "Gandhinagar",
    "Nehrunagar", "Subhashnagar", "Tilaknagar", "Patelnagar", "Shivnagar", "Premnagar",
    "Anandnagar", "Keshavnagar", "Saraswatipur", "Devarahalli",
)
_HI_VILLAGES = (
    "शांतिनगर", "आदर्शनगर", "कल्याणपुर", "गोविंदपुर", "विजयनगर", "रामनगर",
    "कृष्णपुर", "सूर्यनगर", "लक्ष्मीपुर", "विद्यानगर", "जयनगर", "अशोकनगर",
    "गांधीनगर", "नेहरूनगर", "सुभाषनगर", "तिलकनगर", "पटेलनगर", "शिवनगर",
    "प्रेमनगर", "आनंदनगर", "केशवनगर", "सरस्वतीपुर", "माधवपुर", "गंगापुर",
    "सोनपुर", "महेशपुर", "हनुमाननगर", "तुलसीनगर",
)
_KN_VILLAGES = (
    "ಶಾಂತಿನಗರ", "ಆದರ್ಶನಗರ", "ವಿಜಯನಗರ", "ಜಯನಗರ", "ಕಲ್ಯಾಣನಗರ", "ಬಸವನಗುಡಿ",
    "ರಾಜಾಜಿನಗರ", "ಇಂದಿರಾನಗರ", "ಮಲ್ಲೇಶ್ವರಂ", "ಸದಾಶಿವನಗರ", "ಅಶೋಕನಗರ", "ಗಾಂಧಿನಗರ",
    "ವಿದ್ಯಾನಗರ", "ಸೂರ್ಯನಗರ", "ಲಕ್ಷ್ಮೀಪುರ", "ರಾಮನಗರ", "ಕೃಷ್ಣಾಪುರ", "ಗೋವಿಂದಪುರ",
    "ಶಿವನಗರ", "ಪ್ರೇಮನಗರ", "ಆನಂದನಗರ", "ಕೇಶವನಗರ", "ಸರಸ್ವತೀಪುರ", "ದೇವರಹಳ್ಳಿ",
    "ಹನುಮಂತನಗರ", "ನಂದಿನಿನಗರ", "ಮಾರುತಿನಗರ", "ಬನಶಂಕರಿ",
)

_GENDERED_FIRST_POOLS: dict[str, dict[str, tuple[str, ...]]] = {
    "en": {"M": _EN_FIRST_M, "F": _EN_FIRST_F, "N": _EN_FIRST_N},
    "hi": {"M": _HI_FIRST_M, "F": _HI_FIRST_F, "N": _HI_FIRST_N},
    "kn": {"M": _KN_FIRST_M, "F": _KN_FIRST_F, "N": _KN_FIRST_N},
}

_PLACEHOLDER_RE = re.compile(r"\[(PERSON|RELATIVE|PHONE|ID|AADHAAR|ABHA|ABHA_ADDR|PAN|EMAIL|INSURANCE_ID|VILLAGE|PIN)\]")


def get_surrogate_pool_stats() -> dict[str, dict[str, int]]:
    """Return pool counts per script (first names by gender, surnames, and localities)."""
    stats: dict[str, dict[str, int]] = {}
    for script, lasts, villages in (
        ("en", _EN_LAST, _EN_VILLAGES),
        ("hi", _HI_LAST, _HI_VILLAGES),
        ("kn", _KN_LAST, _KN_VILLAGES),
    ):
        gpools = _GENDERED_FIRST_POOLS[script]
        stats[script] = {
            "first_M": len(gpools["M"]),
            "first_F": len(gpools["F"]),
            "first_N": len(gpools["N"]),
            "first_total": len(gpools["M"]) + len(gpools["F"]) + len(gpools["N"]),
            "surnames": len(lasts),
            "villages": len(villages),
        }
    return stats


def _shannon_entropy(counts: list[int]) -> float:
    total = sum(counts)
    if total <= 0:
        return 0.0
    h = 0.0
    for c in counts:
        if c > 0:
            p = c / total
            h -= p * math.log2(p)
    return h


class SORVSurrogateEngine:
    """Deterministic script-preserving surrogate generator hardened against SORV frequency leaks."""

    def __init__(self, secret_key: bytes, bucket_size: int = 8) -> None:
        if not secret_key:
            raise ValueError("secret_key is required for SORVSurrogateEngine")
        self._key = secret_key
        # Dedicated HKDF-derived subkey for masked Aadhaar last-4 surrogates
        self._aadhaar_key = _hkdf_sha256(
            ikm=secret_key,
            salt=b"oathward:sorv:v2:aadhaar-salt",
            info=b"OathWard-Keyed-Masked-Aadhaar-v2",
            length=32,
        )
        # Bucket modulus flattens singleton occurrences into shared plausible classes (SORV mitigation)
        self._bucket_size = max(4, min(bucket_size, len(_EN_FIRST_N)))
        # Document-scoped collision guard: doc_id -> {anchor_key: surrogate_person_name}
        self._doc_anchor_names: dict[str, dict[str, str]] = {}
        self._doc_used_names: dict[str, set[str]] = {}

    def reset_document_guards(self, document_id: str | None = None) -> None:
        """Clear document-scoped collision tracking (for one document or all)."""
        if document_id is None:
            self._doc_anchor_names.clear()
            self._doc_used_names.clear()
        else:
            self._doc_anchor_names.pop(document_id, None)
            self._doc_used_names.pop(document_id, None)

    def _hmac_int(self, tag: str, value: str, key: bytes | None = None) -> int:
        k = key if key is not None else self._key
        dig = hmac.new(k, f"oathward:sorv:v2:{tag}:{value}".encode("utf-8"), hashlib.sha256).digest()
        return int.from_bytes(dig[:8], "big")

    def _resolve_person_pools(self, script: str, gender: str | None) -> tuple[tuple[str, ...], tuple[str, ...]]:
        norm_script = script if script in ("en", "hi", "kn") else "en"
        lasts = _HI_LAST if norm_script == "hi" else _KN_LAST if norm_script == "kn" else _EN_LAST
        g_norm = (gender or "").strip().upper()[:1]
        if g_norm in ("M", "F", "N"):
            firsts = _GENDERED_FIRST_POOLS[norm_script][g_norm]
        else:
            firsts = _HI_FIRST if norm_script == "hi" else _KN_FIRST if norm_script == "kn" else _EN_FIRST
        return firsts, lasts

    def make_person(
        self,
        seed_token: str,
        script: str = "en",
        forbidden: set[str] | None = None,
        *,
        gender: str | None = None,
    ) -> str:
        firsts, lasts = self._resolve_person_pools(script, gender)
        g_tag = (gender or "all").strip().upper()[:1] or "A"
        h = self._hmac_int(f"person:{script}:{g_tag}", seed_token)
        bsize = min(self._bucket_size, len(firsts), len(lasts))
        # Frequency-flattened bucket selection first
        fi = h % bsize
        li = (h >> 8) % bsize
        cand = f"{firsts[fi]} {lasts[li]}"
        if forbidden:
            forb_cf = {t.casefold() for t in forbidden if t}
            if cand.casefold() in forb_cf:
                found = False
                # Search inside bucket first to preserve SORV flattening when possible
                for df in range(bsize):
                    for dl in range(bsize):
                        c_try = f"{firsts[(fi + df) % bsize]} {lasts[(li + dl) % bsize]}"
                        if c_try.casefold() not in forb_cf:
                            cand = c_try
                            found = True
                            break
                    if found:
                        break
                # Expand across full expanded pool if the bucket is exhausted
                if not found:
                    total_f = len(firsts)
                    total_l = len(lasts)
                    max_tries = total_f * total_l
                    step = 0
                    while cand.casefold() in forb_cf and step < max_tries:
                        step += 1
                        f_idx = (h + step) % total_f
                        l_idx = ((h >> 8) + (step * 7) + (step // total_f)) % total_l
                        cand = f"{firsts[f_idx]} {lasts[l_idx]}"
        return cand

    def make_village(self, seed_token: str, script: str = "en") -> str:
        pool = _HI_VILLAGES if script == "hi" else _KN_VILLAGES if script == "kn" else _EN_VILLAGES
        return pool[self._hmac_int(f"village:{script}", seed_token) % len(pool)]

    def make_phone(self, seed_token: str) -> str:
        h = self._hmac_int("phone", seed_token)
        # Reserved fictional display range 90000-xxxxx style starting with 9
        return f"90{(h % 100000000):08d}"

    def make_mrn(self, seed_token: str) -> str:
        h = self._hmac_int("mrn", seed_token)
        return f"SYN-{h % 900000 + 100000}"

    def make_abha(self, seed_token: str) -> str:
        h = self._hmac_int("abha", seed_token)
        return f"91-{h % 9000 + 1000}-{(h >> 16) % 9000 + 1000}-{(h >> 32) % 9000 + 1000}"

    def make_aadhaar(self, seed_token: str) -> str:
        """Return keyed HKDF-HMAC masked Aadhaar surrogate `XXXX-XXXX-<hmac4>` (never static 0000)."""
        h = self._hmac_int("aadhaar_last4", seed_token, key=self._aadhaar_key)
        last4 = (h % 9999) + 1
        return f"XXXX-XXXX-{last4:04d}"

    def make_pin(self, seed_token: str) -> str:
        h = self._hmac_int("pin", seed_token)
        return f"560{(h % 900 + 100):03d}"

    def replace_placeholders(
        self,
        redacted_text: str,
        anchor: str,
        primary_script: str = "en",
        original_tokens: set[str] | None = None,
        *,
        gender: str | None = None,
        document_id: str | None = None,
        used_surrogates: set[str] | None = None,
    ) -> tuple[str, dict[str, str]]:
        """Replace redaction tags with script-coherent, SORV-flattened synthetic surrogates.

        When `document_id` or `used_surrogates` is provided, guarantees that distinct patients
        (`anchor` values) in the same document NEVER receive the same surrogate name while
        keeping repeated mentions of the same `anchor` consistent.
        """
        script = primary_script if primary_script in ("en", "hi", "kn") else "en"
        base_forbidden = {t.casefold() for t in (original_tokens or set()) if t}
        internal_used: set[str] = (
            self._doc_used_names.setdefault(document_id, set()) if document_id is not None else set()
        )
        doc_anchor_map: dict[str, str] = (
            self._doc_anchor_names.setdefault(document_id, {}) if document_id is not None else {}
        )
        mapping_counts: dict[str, int] = {}
        surrogate_map: dict[str, str] = {}

        def _allocate_person(anchor_key: str, seed_val: str) -> str:
            if anchor_key in doc_anchor_map:
                existing = doc_anchor_map[anchor_key]
                internal_used.add(existing)
                if used_surrogates is not None:
                    used_surrogates.add(existing)
                return existing
            # Exclude original raw tokens AND any surrogate already assigned in either guard set
            blocked = set(base_forbidden) | {s.casefold() for s in internal_used}
            if used_surrogates is not None:
                blocked |= {s.casefold() for s in used_surrogates}
            chosen = self.make_person(seed_val, script=script, forbidden=blocked, gender=gender)
            internal_used.add(chosen)
            if used_surrogates is not None:
                used_surrogates.add(chosen)
            doc_anchor_map[anchor_key] = chosen
            return chosen

        def _sub(m: re.Match[str]) -> str:
            kind = m.group(1)
            idx = mapping_counts.get(kind, 0)
            mapping_counts[kind] = idx + 1
            seed = f"{anchor}:{kind}" if idx == 0 or kind in ("PERSON", "ID", "PHONE", "ABHA", "AADHAAR") else f"{anchor}:{kind}:{idx}"
            if kind == "PERSON":
                val = _allocate_person(f"PERSON:{anchor}", seed)
            elif kind == "RELATIVE":
                val = _allocate_person(f"RELATIVE:{anchor}:{idx}", f"rel:{seed}")
            elif kind == "PHONE":
                val = self.make_phone(seed)
            elif kind in ("ID", "INSURANCE_ID"):
                val = self.make_mrn(seed)
            elif kind == "ABHA":
                val = self.make_abha(seed)
            elif kind == "ABHA_ADDR":
                val = f"syn{self._hmac_int('abha_addr', seed) % 99999}@abdm"
            elif kind == "AADHAAR":
                val = self.make_aadhaar(seed)
            elif kind == "PAN":
                val = f"SYNTH{self._hmac_int('pan', seed) % 9000 + 1000}Z"
            elif kind == "EMAIL":
                val = f"patient-{self._hmac_int('email', seed) % 99999}@example.invalid"
            elif kind == "VILLAGE":
                val = self.make_village(seed, script=script)
            elif kind == "PIN":
                val = self.make_pin(seed)
            else:
                val = f"[{kind}]"
            surrogate_map[f"{kind}#{idx}"] = val
            return val

        replaced = _PLACEHOLDER_RE.sub(_sub, redacted_text)
        return replaced, surrogate_map

    def verify_sorv_flattening(
        self,
        raw_tokens: list[str],
        surrogate_tokens: list[str] | None = None,
        *,
        script: str = "en",
        gender: str | None = None,
    ) -> dict[str, Any]:
        """Measure frequency entropy & max-occurrence flatness of surrogates vs raw tokens."""
        clean_raw = [t for t in raw_tokens if t]
        if not clean_raw:
            return {
                "sample_count": 0,
                "unique_raw": 0,
                "unique_surrogates": 0,
                "raw_entropy_bits": 0.0,
                "surrogate_entropy_bits": 0.0,
                "raw_singleton_rate": 0.0,
                "surrogate_singleton_rate": 0.0,
                "raw_max_occurrence": 0,
                "surrogate_max_occurrence": 0,
                "max_occurrence_flatness": 1.0,
                "flattening_effective": False,
            }

        if surrogate_tokens is not None:
            clean_sur = [t for t in surrogate_tokens if t]
        else:
            clean_sur = [
                self.make_person(f"sorv-eval:{tok}", script=script, gender=gender)
                for tok in clean_raw
            ]

        raw_counts = Counter(clean_raw)
        sur_counts = Counter(clean_sur)
        raw_vals = list(raw_counts.values())
        sur_vals = list(sur_counts.values())

        raw_h = _shannon_entropy(raw_vals)
        sur_h = _shannon_entropy(sur_vals)
        raw_singletons = sum(1 for v in raw_vals if v == 1)
        sur_singletons = sum(1 for v in sur_vals if v == 1)
        raw_sing_rate = raw_singletons / max(1, len(raw_vals))
        sur_sing_rate = sur_singletons / max(1, len(sur_vals))
        raw_max = max(raw_vals)
        sur_max = max(sur_vals) if sur_vals else 0
        sur_min = min(sur_vals) if sur_vals else 0
        flatness = (sur_min / sur_max) if sur_max > 0 else 1.0
        effective = bool(
            (len(sur_vals) < len(raw_vals) and sur_h <= raw_h)
            or (sur_sing_rate < raw_sing_rate)
        )

        return {
            "sample_count": len(clean_raw),
            "unique_raw": len(raw_vals),
            "unique_surrogates": len(sur_vals),
            "raw_entropy_bits": round(raw_h, 4),
            "surrogate_entropy_bits": round(sur_h, 4),
            "entropy_reduction_bits": round(max(0.0, raw_h - sur_h), 4),
            "raw_singleton_rate": round(raw_sing_rate, 4),
            "surrogate_singleton_rate": round(sur_sing_rate, 4),
            "raw_max_occurrence": raw_max,
            "surrogate_max_occurrence": sur_max,
            "max_occurrence_flatness": round(flatness, 4),
            "flattening_effective": effective,
        }


def verify_sorv_flattening(
    raw_tokens: list[str],
    surrogate_tokens: list[str] | None = None,
    *,
    secret_key: bytes | None = None,
    script: str = "en",
    bucket_size: int = 8,
    gender: str | None = None,
) -> dict[str, Any]:
    """Module-level wrapper measuring SORV surrogate entropy & max-occurrence flatness vs raw input."""
    if secret_key:
        key = secret_key
    else:
        env_secret = os.environ.get("OATHWARD_MASTER_KEY", "").strip() or os.environ.get("RAKSHA_SECRET", "").strip()
        if env_secret:
            key = _hkdf_sha256(
                ikm=env_secret.encode("utf-8"),
                salt=b"oathward:sorv:v2:verify-salt",
                info=b"OathWard-SORV-Verify-Flattening-v2",
                length=32,
            )
        else:
            key = secrets.token_bytes(32)
    engine = SORVSurrogateEngine(key, bucket_size=bucket_size)
    return engine.verify_sorv_flattening(raw_tokens, surrogate_tokens, script=script, gender=gender)


def infer_primary_script(text: str) -> str:
    if has_kannada(text):
        return "kn"
    if has_devanagari(text):
        return "hi"
    return "en"
