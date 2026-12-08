"""SSL/TLS certificate validation and security analysis for SecureCert Analyzer.

Uses Python standard-library modules (datetime, ipaddress, re, socket, ssl, urllib.parse)
alongside the `cryptography` package to decode DER-encoded X.509 certificates.

Security & Verification Design:
- Trusted validation ALWAYS uses ssl.create_default_context() with
  check_hostname = True and verify_mode = ssl.CERT_REQUIRED.
- If trusted verification fails, an optional unverified inspection helper may
  connect with CERT_NONE solely to retrieve the peer DER certificate and
  negotiated TLS parameters for diagnostic display.
- Unverified inspection is strictly separated from trusted validation and never
  marks a certificate as trusted or hostname-verified.
"""

from datetime import datetime, timezone
import ipaddress
import re
import socket
import ssl
from urllib.parse import urlparse

from cryptography import x509
from cryptography.exceptions import InvalidSignature, UnsupportedAlgorithm
from cryptography.hazmat.primitives.asymmetric import dsa, ec, ed448, ed25519, padding, rsa
from cryptography.x509 import ExtensionNotFound
from cryptography.x509.oid import NameOID


# Each DNS label must be 1-63 chars, alphanumeric or hyphen, not starting/ending with '-'.
_LABEL_RE = re.compile(r"^(?!-)[A-Za-z0-9-]{1,63}(?<!-)$")

# Common OpenSSL X.509 verification codes when exposed by SSLCertVerificationError.
_X509_V_ERR_CERT_NOT_YET_VALID = 9
_X509_V_ERR_CERT_HAS_EXPIRED = 10
_X509_V_ERR_HOSTNAME_MISMATCH = 62
_X509_V_ERR_IP_ADDRESS_MISMATCH = 64


def _format_x509_name_tuple(name_tuple) -> str | None:
    """Format an X.509 subject or issuer tuple from getpeercert() into readable text."""
    if not name_tuple:
        return None
    parts: list[str] = []
    for rdn in name_tuple:
        for key, value in rdn:
            parts.append(f"{key}={value}")
    return ", ".join(parts) if parts else None


def _parse_cert_utc(date_str: str | None) -> datetime | None:
    """Parse an OpenSSL certificate timestamp string into a UTC-aware datetime."""
    if not date_str:
        return None
    parsed = datetime.strptime(date_str, "%b %d %H:%M:%S %Y %Z")
    return parsed.replace(tzinfo=timezone.utc)


def _ensure_utc(dt: datetime | None) -> datetime | None:
    """Ensure a datetime object from cryptography is timezone-aware UTC."""
    if dt is None:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _format_crypto_name(name: x509.Name | None) -> str | None:
    """Convert a cryptography X.509 Name (Subject or Issuer) into readable text."""
    if name is None:
        return None

    short_names = {
        NameOID.COMMON_NAME: "CN",
        NameOID.ORGANIZATION_NAME: "O",
        NameOID.ORGANIZATIONAL_UNIT_NAME: "OU",
        NameOID.COUNTRY_NAME: "C",
        NameOID.STATE_OR_PROVINCE_NAME: "ST",
        NameOID.LOCALITY_NAME: "L",
    }

    parts: list[str] = []
    for attr in name:
        label = short_names.get(attr.oid, attr.oid.dotted_string)
        parts.append(f"{label}={attr.value}")
    return ", ".join(parts) if parts else None


def _extract_san_from_crypto_cert(cert: x509.Certificate) -> list[str]:
    """Extract Subject Alternative Names (SAN) safely from a cryptography Certificate."""
    san_entries: list[str] = []
    try:
        san_ext = cert.extensions.get_extension_for_oid(
            x509.oid.ExtensionOID.SUBJECT_ALTERNATIVE_NAME
        )
    except ExtensionNotFound:
        return []
    except Exception:
        return []

    san_value = san_ext.value
    if not isinstance(san_value, x509.SubjectAlternativeName):
        return []

    for dns_name in san_value.get_values_for_type(x509.DNSName):
        san_entries.append(f"DNS: {dns_name}")

    for ip_addr in san_value.get_values_for_type(x509.IPAddress):
        san_entries.append(f"IP Address: {ip_addr}")

    for rfc822_name in san_value.get_values_for_type(x509.RFC822Name):
        san_entries.append(f"email: {rfc822_name}")

    for uri_name in san_value.get_values_for_type(x509.UniformResourceIdentifier):
        san_entries.append(f"URI: {uri_name}")

    return san_entries


def _extract_public_key_info(cert: x509.Certificate) -> dict | None:
    """Extract public key algorithm and size/curve details when available."""
    try:
        pub_key = cert.public_key()
    except Exception:
        return None

    if isinstance(pub_key, rsa.RSAPublicKey):
        return {
            "algorithm": "RSA",
            "key_size_bits": pub_key.key_size,
            "curve": None,
        }
    if isinstance(pub_key, ec.EllipticCurvePublicKey):
        curve_name = pub_key.curve.name if pub_key.curve else None
        return {
            "algorithm": "EC",
            "key_size_bits": pub_key.key_size,
            "curve": curve_name,
        }
    if isinstance(pub_key, dsa.DSAPublicKey):
        return {
            "algorithm": "DSA",
            "key_size_bits": pub_key.key_size,
            "curve": None,
        }
    if isinstance(pub_key, ed25519.Ed25519PublicKey):
        return {
            "algorithm": "Ed25519",
            "key_size_bits": 256,
            "curve": "Ed25519",
        }
    if isinstance(pub_key, ed448.Ed448PublicKey):
        return {
            "algorithm": "Ed448",
            "key_size_bits": 448,
            "curve": "Ed448",
        }

    key_size = getattr(pub_key, "key_size", None)
    return {
        "algorithm": type(pub_key).__name__,
        "key_size_bits": (
            key_size
            if isinstance(key_size, int) and not isinstance(key_size, bool)
            else None
        ),
        "curve": None,
    }


def _verify_rsa_signature(
    cert: x509.Certificate,
    pub_key: rsa.RSAPublicKey,
    signature: bytes,
    tbs_bytes: bytes,
    hash_alg,
) -> bool:
    """Verify an RSA certificate signature using its actual padding parameters."""
    params = cert.signature_algorithm_parameters
    if hash_alg is None or not isinstance(params, (padding.PSS, padding.PKCS1v15)):
        return False

    pub_key.verify(signature, tbs_bytes, params, hash_alg)
    return True


def _verify_self_signature(cert: x509.Certificate) -> bool:
    """Verify whether `cert`'s signature is valid under its own public key.

    Returns True only when cryptographic signature verification succeeds.
    Returns False safely if the key type/hash/parameters are unsupported or
    if signature verification fails.
    """
    try:
        pub_key = cert.public_key()
        signature = cert.signature
        tbs_bytes = cert.tbs_certificate_bytes
        hash_alg = cert.signature_hash_algorithm

        if isinstance(pub_key, (ed25519.Ed25519PublicKey, ed448.Ed448PublicKey)):
            pub_key.verify(signature, tbs_bytes)
            return True

        if isinstance(pub_key, rsa.RSAPublicKey):
            return _verify_rsa_signature(
                cert=cert,
                pub_key=pub_key,
                signature=signature,
                tbs_bytes=tbs_bytes,
                hash_alg=hash_alg,
            )

        if hash_alg is None:
            return False

        if isinstance(pub_key, ec.EllipticCurvePublicKey):
            pub_key.verify(signature, tbs_bytes, ec.ECDSA(hash_alg))
            return True

        if isinstance(pub_key, dsa.DSAPublicKey):
            pub_key.verify(signature, tbs_bytes, dsa.DSS(hash_alg))
            return True

        return False
    except (InvalidSignature, TypeError, ValueError, UnsupportedAlgorithm):
        return False
    except Exception:
        return False


def _is_self_signed_der(der_bytes: bytes | None) -> bool:
    """Check if raw DER bytes represent a genuinely self-signed X.509 certificate.

    Requires BOTH subject == issuer AND a valid cryptographic signature created by
    the certificate's own public key. Never claims a certificate is self-signed
    merely from matching names or if signature verification cannot be completed.
    """
    if not der_bytes or not isinstance(der_bytes, (bytes, bytearray)):
        return False

    try:
        cert = x509.load_der_x509_certificate(bytes(der_bytes))
    except Exception:
        return False

    if cert.subject != cert.issuer:
        return False

    return _verify_self_signature(cert)


def _decode_der_certificate(
    der_bytes: bytes | None, now_utc: datetime
) -> tuple[dict, str | None]:
    """Decode raw DER certificate bytes using cryptography.x509.

    Returns (certificate_dict, decode_error_message).
    Never fabricates missing fields; returns None or [] when unavailable.
    """
    empty_cert = {
        "subject": None,
        "issuer": None,
        "valid_from": None,
        "valid_until": None,
        "days_remaining": None,
        "is_expired": None,
        "is_not_yet_valid": None,
        "san": [],
        "public_key": None,
    }

    if not der_bytes or not isinstance(der_bytes, (bytes, bytearray)):
        return empty_cert, "No DER certificate bytes were available to decode."

    try:
        x509_cert = x509.load_der_x509_certificate(bytes(der_bytes))
    except Exception as exc:
        return empty_cert, f"Failed to decode DER certificate with cryptography: {exc}"

    valid_from_dt = _ensure_utc(getattr(x509_cert, "not_valid_before_utc", None))
    valid_until_dt = _ensure_utc(getattr(x509_cert, "not_valid_after_utc", None))

    days_remaining: int | None = None
    is_expired: bool | None = None
    if valid_until_dt is not None:
        days_remaining = (valid_until_dt - now_utc).days
        is_expired = valid_until_dt <= now_utc

    is_not_yet_valid: bool | None = None
    if valid_from_dt is not None:
        is_not_yet_valid = now_utc < valid_from_dt

    decoded = {
        "subject": _format_crypto_name(x509_cert.subject),
        "issuer": _format_crypto_name(x509_cert.issuer),
        "valid_from": valid_from_dt.isoformat() if valid_from_dt else None,
        "valid_until": valid_until_dt.isoformat() if valid_until_dt else None,
        "days_remaining": days_remaining,
        "is_expired": is_expired,
        "is_not_yet_valid": is_not_yet_valid,
        "san": _extract_san_from_crypto_cert(x509_cert),
        "public_key": _extract_public_key_info(x509_cert),
    }
    return decoded, None


def _compute_within_validity_period(
    is_expired: bool | None, is_not_yet_valid: bool | None
) -> bool | None:
    """Compute whether the current UTC time is within [valid_from, valid_until]."""
    if is_expired is True or is_not_yet_valid is True:
        return False
    if is_expired is False and is_not_yet_valid is False:
        return True
    return None


def _is_valid_domain(hostname: str) -> bool:
    """Validate a normalized hostname (rejecting empty values, IPs, and bad labels)."""
    if not hostname or len(hostname) > 253 or "." not in hostname:
        return False

    if hostname.startswith("[") or hostname.endswith("]"):
        return False

    try:
        ipaddress.ip_address(hostname)
        return False
    except ValueError:
        pass

    parts = hostname.split(".")
    if all(part.isdigit() for part in parts):
        return False

    for label in parts:
        if not _LABEL_RE.match(label):
            return False

    tld = parts[-1]
    if len(tld) < 2 or tld.isdigit():
        return False

    return True


def parse_target(
    raw_input: object, default_port: int = 443
) -> tuple[str | None, int | None, str | None]:
    """Parse and validate a domain or URL (with optional port) into (host, port, error)."""
    if (
        not isinstance(default_port, int)
        or isinstance(default_port, bool)
        or not (1 <= default_port <= 65535)
    ):
        return None, None, f"Invalid default port: {default_port}."

    if not isinstance(raw_input, str):
        return None, None, "Domain input must be a text string."

    text = raw_input.strip()
    if not text:
        return None, None, "Please enter a website domain name (for example, example.com)."

    if any(ch.isspace() for ch in text):
        return None, None, "Domain input cannot contain spaces."

    candidate_url = text if "://" in text else f"https://{text}"

    try:
        parsed = urlparse(candidate_url)
    except ValueError as exc:
        return None, None, f"Malformed URL or domain input: {exc}"

    if "://" in text and parsed.scheme.lower() not in ("http", "https"):
        return (
            None,
            None,
            f"Unsupported URL scheme '{parsed.scheme}'. Enter a domain or https:// URL.",
        )

    try:
        parsed_port = parsed.port
    except ValueError:
        return None, None, "Invalid port number in input. Port must be between 1 and 65535."

    host = parsed.hostname
    if not host:
        return None, None, "Could not find a valid domain name in the input."

    host = host.lower().rstrip(".")
    if not _is_valid_domain(host):
        return (
            None,
            None,
            f"Invalid domain name '{host}'. Enter a valid domain such as google.com.",
        )

    port = parsed_port if parsed_port is not None else default_port
    if not (1 <= port <= 65535):
        return None, None, f"Invalid port number '{port}'. Port must be between 1 and 65535."

    return host, port, None


def _extract_verified_cert_details(
    tls_sock: ssl.SSLSocket, now_utc: datetime
) -> tuple[dict, str | None]:
    """Extract certificate details from a verified TLS connection using DER + cryptography."""
    der_bytes = tls_sock.getpeercert(binary_form=True)
    cert_details, decode_error = _decode_der_certificate(der_bytes, now_utc=now_utc)

    # Fallback to parsed dict from getpeercert() only if DER decoding was unavailable.
    if decode_error:
        peer_dict = tls_sock.getpeercert()
        if peer_dict:
            valid_from_dt = _parse_cert_utc(peer_dict.get("notBefore"))
            valid_until_dt = _parse_cert_utc(peer_dict.get("notAfter"))
            days_remaining = (
                (valid_until_dt - now_utc).days if valid_until_dt is not None else None
            )
            is_expired = (
                (valid_until_dt <= now_utc) if valid_until_dt is not None else None
            )
            is_not_yet_valid = (
                (now_utc < valid_from_dt) if valid_from_dt is not None else None
            )
            san_list = [
                f"{item[0]}: {item[1]}"
                for item in (peer_dict.get("subjectAltName") or ())
                if isinstance(item, tuple) and len(item) == 2
            ]
            cert_details = {
                "subject": _format_x509_name_tuple(peer_dict.get("subject")),
                "issuer": _format_x509_name_tuple(peer_dict.get("issuer")),
                "valid_from": valid_from_dt.isoformat() if valid_from_dt else None,
                "valid_until": valid_until_dt.isoformat() if valid_until_dt else None,
                "days_remaining": days_remaining,
                "is_expired": is_expired,
                "is_not_yet_valid": is_not_yet_valid,
                "san": san_list,
                "public_key": None,
            }

    return cert_details, decode_error


def _inspect_peer_metadata(
    domain: str, port: int, timeout: float, now_utc: datetime
) -> dict | None:
    """Separate UNVERIFIED TLS inspection connection (CERT_NONE).

    Used only after trusted verification fails so administrators or students can
    inspect what certificate and TLS parameters the server actually presented.
    Never marks the certificate as trusted or hostname-verified.
    """
    inspect_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    inspect_ctx.check_hostname = False
    inspect_ctx.verify_mode = ssl.CERT_NONE

    try:
        with socket.create_connection((domain, port), timeout=timeout) as sock:
            sock.settimeout(timeout)
            with inspect_ctx.wrap_socket(sock, server_hostname=domain) as tls_sock:
                der_cert = tls_sock.getpeercert(binary_form=True)
                decoded_cert, decode_error = _decode_der_certificate(
                    der_cert, now_utc=now_utc
                )
                cipher_info = tls_sock.cipher()
                protocol_version = tls_sock.version()

                return {
                    "inspection_type": "unverified_diagnostic_inspection",
                    "trusted": False,
                    "hostname_verified": False,
                    "self_signed_verified": _is_self_signed_der(der_cert),
                    "inspection_note": (
                        "Retrieved via a separate unverified connection (CERT_NONE) "
                        "after trusted verification failed. This does NOT establish trust."
                    ),
                    "der_available": bool(der_cert),
                    "der_length_bytes": len(der_cert) if der_cert else 0,
                    "decode_error": decode_error,
                    "certificate": decoded_cert,
                    "tls": {
                        "protocol_version": protocol_version,
                        "cipher_name": cipher_info[0] if cipher_info else None,
                        "cipher_protocol": (
                            cipher_info[1] if cipher_info and len(cipher_info) > 1 else None
                        ),
                        "cipher_bits": (
                            cipher_info[2] if cipher_info and len(cipher_info) > 2 else None
                        ),
                    },
                    "inspected_at_utc": now_utc.isoformat(),
                }
    except OSError:
        return None


def _classify_verification_error(
    exc: ssl.SSLCertVerificationError,
    inspected_meta: dict,
    decoded_cert: dict,
) -> tuple[str, str, str]:
    """Classify an SSLCertVerificationError into (status, error_type, detail_text).

    Uses verify_code and verify_message when present, with safe fallback to str(exc).
    Avoids misclassifying hostname mismatch when expiration, not-yet-valid, or
    chain trust failure occurred before hostname verification was reached.
    """
    verify_code = getattr(exc, "verify_code", None)
    verify_msg = getattr(exc, "verify_message", None)
    detail_text = str(verify_msg).strip() if verify_msg else str(exc).strip()
    combined_lower = f"{detail_text} {exc}".lower()

    decoded_is_expired = decoded_cert.get("is_expired")
    decoded_not_yet_valid = decoded_cert.get("is_not_yet_valid")

    if (
        decoded_is_expired is True
        or verify_code == _X509_V_ERR_CERT_HAS_EXPIRED
        or "certificate has expired" in combined_lower
        or "cert has expired" in combined_lower
    ):
        return "expired", "certificate_expired", detail_text

    if (
        decoded_not_yet_valid is True
        or verify_code == _X509_V_ERR_CERT_NOT_YET_VALID
        or "not yet valid" in combined_lower
        or "certificate is not yet valid" in combined_lower
    ):
        return "not_yet_valid", "certificate_not_yet_valid", detail_text

    is_hostname_or_ip_mismatch = (
        verify_code in (_X509_V_ERR_HOSTNAME_MISMATCH, _X509_V_ERR_IP_ADDRESS_MISMATCH)
        or "hostname mismatch" in combined_lower
        or "ip address mismatch" in combined_lower
        or "does not match" in combined_lower
        or "no matching subject alternative name" in combined_lower
    )
    if is_hostname_or_ip_mismatch:
        return "hostname_mismatch", "hostname_mismatch", detail_text

    if bool(inspected_meta.get("self_signed_verified")):
        return "self_signed", "self_signed_certificate", detail_text

    return "untrusted", "certificate_untrusted", detail_text


def _empty_report(raw_input: str, domain: str | None, port: int | None) -> dict:
    """Return a consistent dictionary structure for all outcomes."""
    return {
        "status": "error",
        "severity": "error",
        "raw_input": raw_input,
        "domain": domain,
        "port": port,
        "error_type": None,
        "error_message": None,
        # Trusted validation is strictly separated from unverified inspection.
        "trusted_validation": {
            "performed": False,
            "passed": False,
            "trust_store": "system_default",
            "hostname_checked": True,
        },
        "inspected_metadata": None,
        "certificate": {
            "subject": None,
            "issuer": None,
            "valid_from": None,
            "valid_until": None,
            "days_remaining": None,
            "is_expired": None,
            "is_not_yet_valid": None,
            "san": [],
            "public_key": None,
        },
        "tls": {
            "protocol_version": None,
            "cipher_name": None,
            "cipher_protocol": None,
            "cipher_bits": None,
        },
        "checks": {
            "input_valid": False,
            "tcp_reachable": False,
            "certificate_trusted": False,
            "hostname_matched": None,
            "not_expired": None,
            "within_validity_period": None,
        },
        "warnings": [],
        "recommendations": [],
        "security_notice": (
            "A valid SSL/TLS certificate verifies encrypted transport and server identity "
            "at the time of connection; it does not prove a website is completely safe "
            "or free from phishing, malware, or application vulnerabilities."
        ),
    }


def analyze_certificate(domain: str, port: int = 443, timeout: float = 5.0) -> dict:
    """Validate a domain's TLS certificate using system trust and hostname verification.

    Args:
        domain: Domain name or URL (optionally including ':port', such as example.com:8443).
        port: Default TCP port to connect to when no port is given in `domain` (default 443).
        timeout: Socket connection and handshake timeout in seconds.

    Returns:
        A structured dictionary with status classified as one of:
        'valid', 'expired', 'not_yet_valid', 'hostname_mismatch',
        'self_signed', 'untrusted', or 'error'.
    """
    raw_input = domain if isinstance(domain, str) else ""
    now_utc = datetime.now(timezone.utc)
    report = _empty_report(raw_input=raw_input, domain=None, port=None)

    if (
        not isinstance(timeout, (int, float))
        or isinstance(timeout, bool)
        or timeout <= 0
    ):
        timeout = 5.0

    # 1. Parse and validate domain and port.
    host, target_port, parse_error = parse_target(domain, default_port=port)
    if parse_error or host is None or target_port is None:
        report["status"] = "error"
        report["severity"] = "error"
        report["error_type"] = "invalid_input"
        report["error_message"] = parse_error or "Invalid domain or port input."
        report["warnings"].append(report["error_message"])
        report["recommendations"].append(
            "Enter a valid domain name (such as example.com) or a valid host:port (such as example.com:8443)."
        )
        return report

    report["domain"] = host
    report["port"] = target_port
    report["checks"]["input_valid"] = True

    # 2. Build a strict SSL context using default system CAs and hostname verification.
    context = ssl.create_default_context()
    context.check_hostname = True
    context.verify_mode = ssl.CERT_REQUIRED
    report["trusted_validation"]["performed"] = True

    # 3. Connect and perform verified TLS handshake.
    try:
        with socket.create_connection((host, target_port), timeout=timeout) as sock:
            sock.settimeout(timeout)
            report["checks"]["tcp_reachable"] = True

            with context.wrap_socket(sock, server_hostname=host) as tls_sock:
                # Verified TLS handshake succeeded with CA trust and hostname match.
                report["trusted_validation"]["passed"] = True
                report["checks"]["certificate_trusted"] = True
                report["checks"]["hostname_matched"] = True

                cert_details, decode_error = _extract_verified_cert_details(
                    tls_sock, now_utc=now_utc
                )
                report["certificate"] = cert_details

                if decode_error:
                    report["warnings"].append(decode_error)

                if cert_details["is_expired"] is not None:
                    report["checks"]["not_expired"] = not cert_details["is_expired"]
                report["checks"]["within_validity_period"] = _compute_within_validity_period(
                    cert_details["is_expired"], cert_details["is_not_yet_valid"]
                )

                cipher_info = tls_sock.cipher()
                protocol_version = tls_sock.version()
                cipher_name = cipher_info[0] if cipher_info else None
                cipher_proto = (
                    cipher_info[1] if cipher_info and len(cipher_info) > 1 else None
                )
                cipher_bits = (
                    cipher_info[2] if cipher_info and len(cipher_info) > 2 else None
                )

                report["tls"] = {
                    "protocol_version": protocol_version,
                    "cipher_name": cipher_name,
                    "cipher_protocol": cipher_proto,
                    "cipher_bits": cipher_bits,
                }

                days_left = cert_details["days_remaining"]
                if cert_details["is_not_yet_valid"] is True:
                    report["status"] = "not_yet_valid"
                    report["severity"] = "critical"
                    report["warnings"].append(
                        "The server certificate is not yet valid based on its start date."
                    )
                    report["recommendations"].append(
                        "Check the server and client UTC clocks and ensure the certificate validity window has started."
                    )
                elif cert_details["is_expired"] is True:
                    report["status"] = "expired"
                    report["severity"] = "critical"
                    report["warnings"].append("The server certificate has expired.")
                    report["recommendations"].append(
                        "Renew and deploy a valid certificate from a trusted Certificate Authority immediately."
                    )
                else:
                    report["status"] = "valid"
                    report["severity"] = "pass"

                    if isinstance(days_left, int) and days_left <= 14:
                        report["severity"] = "warning"
                        report["warnings"].append(
                            f"Certificate expires in {days_left} day(s)."
                        )
                        report["recommendations"].append(
                            "Renew the certificate soon and verify automated renewal is working."
                        )
                    elif isinstance(days_left, int) and days_left <= 30:
                        report["severity"] = "warning"
                        report["warnings"].append(
                            f"Certificate expires within 30 days ({days_left} day(s) remaining)."
                        )
                        report["recommendations"].append(
                            "Plan certificate renewal ahead of expiration to avoid service disruption."
                        )

                if protocol_version in ("SSLv2", "SSLv3", "TLSv1", "TLSv1.1"):
                    report["severity"] = "warning"
                    report["warnings"].append(
                        f"Outdated TLS protocol version negotiated ({protocol_version})."
                    )
                    report["recommendations"].append(
                        "Disable TLS 1.1 and older protocols; support TLS 1.2 and TLS 1.3."
                    )

                if isinstance(cipher_bits, int) and cipher_bits < 128:
                    report["severity"] = "warning"
                    report["warnings"].append(
                        f"Weak cipher key length negotiated ({cipher_bits} bits)."
                    )
                    report["recommendations"].append(
                        "Configure strong modern cipher suites with at least 128-bit encryption."
                    )

                if not report["recommendations"]:
                    report["recommendations"].append(
                        "Maintain automated certificate renewal and keep TLS libraries updated."
                    )

                return report

    except socket.gaierror as exc:
        report["status"] = "error"
        report["severity"] = "error"
        report["error_type"] = "dns_error"
        report["error_message"] = f"DNS lookup failed for '{host}': {exc}"
        report["warnings"].append("Unable to resolve the domain name to an IP address.")
        report["recommendations"].append(
            "Check the domain spelling and verify your DNS and network connection."
        )
        return report

    except TimeoutError:
        report["status"] = "error"
        report["severity"] = "error"
        report["error_type"] = "timeout"
        report["error_message"] = (
            f"Connection to '{host}:{target_port}' timed out after {timeout} seconds."
        )
        report["warnings"].append(
            "The server or network did not respond before the timeout expired."
        )
        report["recommendations"].append(
            f"Verify that '{host}' is reachable on port {target_port} and check firewall or network settings."
        )
        return report

    except ConnectionRefusedError as exc:
        report["status"] = "error"
        report["severity"] = "error"
        report["error_type"] = "connection_refused"
        report["error_message"] = f"Connection refused by '{host}:{target_port}': {exc}"
        report["checks"]["tcp_reachable"] = False
        report["warnings"].append(
            f"Target host actively refused connection on port {target_port}."
        )
        report["recommendations"].append(
            f"Confirm a TLS/HTTPS service is running and listening on port {target_port}."
        )
        return report

    except ssl.SSLCertVerificationError as exc:
        # Trusted verification did not pass; unverified diagnostic inspection may
        # inspect the peer certificate separately without granting trust.
        report["trusted_validation"]["passed"] = False
        report["checks"]["certificate_trusted"] = False
        report["checks"]["hostname_matched"] = None
        report["inspected_metadata"] = _inspect_peer_metadata(
            host, target_port, timeout=timeout, now_utc=now_utc
        )

        inspected_meta = (
            report["inspected_metadata"]
            if isinstance(report["inspected_metadata"], dict)
            else {}
        )
        decoded_cert = (
            inspected_meta.get("certificate", {})
            if isinstance(inspected_meta.get("certificate"), dict)
            else {}
        )

        decoded_is_expired = decoded_cert.get("is_expired")
        if isinstance(decoded_is_expired, bool):
            report["checks"]["not_expired"] = not decoded_is_expired

        decoded_not_yet_valid = decoded_cert.get("is_not_yet_valid")
        report["checks"]["within_validity_period"] = _compute_within_validity_period(
            decoded_is_expired if isinstance(decoded_is_expired, bool) else None,
            decoded_not_yet_valid if isinstance(decoded_not_yet_valid, bool) else None,
        )

        status_label, error_type_label, detail_text = _classify_verification_error(
            exc=exc,
            inspected_meta=inspected_meta,
            decoded_cert=decoded_cert,
        )

        report["status"] = status_label
        report["severity"] = "critical"
        report["error_type"] = error_type_label

        if status_label == "expired":
            report["checks"]["not_expired"] = False
            report["checks"]["within_validity_period"] = False
            report["error_message"] = (
                f"Certificate verification failed because the certificate is expired for '{host}:{target_port}': {detail_text}"
            )
            report["warnings"].append(
                "The server certificate has expired and failed trust verification."
            )
            report["recommendations"].append(
                "Renew and install a current TLS certificate from a trusted Certificate Authority."
            )
        elif status_label == "not_yet_valid":
            report["checks"]["within_validity_period"] = False
            report["error_message"] = (
                f"Certificate verification failed because the certificate is not yet valid for '{host}:{target_port}': {detail_text}"
            )
            report["warnings"].append(
                "The server certificate validity start date is in the future."
            )
            report["recommendations"].append(
                "Verify system/server UTC time settings and check the certificate's valid-from date."
            )
        elif status_label == "hostname_mismatch":
            report["checks"]["hostname_matched"] = False
            report["error_message"] = (
                f"Hostname verification failed for '{host}' on port {target_port}: {detail_text}"
            )
            report["warnings"].append(
                f"The certificate does not match the requested domain '{host}'."
            )
            report["recommendations"].append(
                f"Ensure '{host}' (or a matching wildcard) is listed in the certificate Subject Alternative Names (SAN)."
            )
        elif status_label == "self_signed":
            report["error_message"] = (
                f"Certificate trust verification failed for '{host}:{target_port}' because the certificate is self-signed: {detail_text}"
            )
            report["warnings"].append(
                "The server presented a self-signed certificate that is not trusted by default root CAs."
            )
            report["recommendations"].append(
                "Replace the self-signed certificate with one signed by a trusted Certificate Authority for public TLS endpoints."
            )
        else:
            report["error_message"] = (
                f"Certificate trust verification failed for '{host}:{target_port}': {detail_text}"
            )
            report["warnings"].append(
                "The certificate could not be verified against trusted root Certificate Authorities."
            )
            report["recommendations"].append(
                "Use a certificate issued by a trusted CA and verify the complete certificate chain is served."
            )

        return report

    except ssl.SSLError as exc:
        report["status"] = "error"
        report["severity"] = "error"
        report["error_type"] = "ssl_error"
        report["error_message"] = f"TLS/SSL error with '{host}:{target_port}': {exc}"
        report["warnings"].append("A TLS/SSL protocol or handshake error occurred.")
        report["recommendations"].append(
            "Verify that the server speaks TLS on the target port and supports standard TLS versions."
        )
        return report

    except OSError as exc:
        report["status"] = "error"
        report["severity"] = "error"
        report["error_type"] = "connection_error"
        report["error_message"] = (
            f"Network connection error for '{host}:{target_port}': {exc}"
        )
        report["warnings"].append("A network or socket error occurred while connecting.")
        report["recommendations"].append(
            "Check your internet connection, local firewall rules, and port reachability."
        )
        return report