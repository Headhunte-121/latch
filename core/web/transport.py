"""
Fetch a public web page without letting the request reach anything private.

An address the model asks for could point at this computer, your router or a cloud
machine's credentials service. So only ordinary public addresses are read: the name is
looked up once, every address it has must be public, and the connection goes to an
address that was checked, so a second lookup cannot send it elsewhere. A redirect to
another site is not followed; it has to be asked for in its own right.

Certificates are checked with the system's own rules if the truststore package is there:
Python on Windows otherwise refuses some good sites. System proxy settings are not used.
"""
import http.client
import ipaddress
import re
import socket
import ssl
import time
import zlib
from dataclasses import dataclass
from typing import Callable, List, Optional, Union
from urllib.parse import quote, urljoin, urlsplit

USER_AGENT = "Latch/0.3 (local coding assistant)"
MAX_ADDRESS = 2000
MAX_BYTES = 2_000_000
TIMEOUT = 15          # seconds for one step of a connection
TOTAL_SECONDS = 30    # for reading a whole page
MAX_REDIRECTS = 5
PORTS = {"http": 80, "https": 443}
_REDIRECTS = (301, 302, 303, 307, 308)
_LOCAL_NAMES = (".localhost", ".local", ".internal", ".lan", ".home.arpa")
_HOST_NAME = re.compile(r"[a-z0-9_-]+(\.[a-z0-9_-]+)+")
_NAT64 = ipaddress.ip_network("64:ff9b::/96")  # how IPv6-only networks reach IPv4
_MIME = re.compile(r"[a-z0-9.+-]{1,60}/[a-z0-9.+-]{1,60}")
_TEXT_TYPE = re.compile(r"text/.+|application/(json|xml|javascript|x-yaml|yaml|toml)|.+\+(json|xml)")


class WebError(Exception):
    """Why something on the web could not be read. Never repeats what a server sent."""


@dataclass(frozen=True)
class Address:
    scheme: str
    host: str    # plain ASCII, lower case
    target: str  # path and query, ready to send

    @property
    def url(self) -> str:
        host = f"[{self.host}]" if ":" in self.host else self.host
        return f"{self.scheme}://{host}{self.target}"


@dataclass(frozen=True)
class Fetched:
    url: str
    content_type: str
    text: str
    cut: bool  # the page was longer than Latch reads


@dataclass(frozen=True)
class Moved:
    """The page redirects to another site, which was not contacted."""
    url: str


def is_public(address: str) -> bool:
    """Whether an IP address belongs to the public internet."""
    try:
        ip = ipaddress.ip_address(address.split("%")[0])
    except ValueError:
        return False
    if ip.version == 6:
        if ip.ipv4_mapped:
            return is_public(str(ip.ipv4_mapped))
        if ip in _NAT64:
            return is_public(str(ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF)))
        if ip.sixtofour or ip.teredo:  # old ways of carrying IPv4, which could hide anything
            return False
    return ip.is_global and not ip.is_multicast


def parse_address(url: str) -> Address:
    """
    Check how an address is written, without looking anything up: even a name lookup can
    carry data away, so nothing leaves the computer before the user allows it.
    """
    text = (url or "").strip()
    if not text:
        raise WebError("Give a web address.")
    if len(text) > MAX_ADDRESS:
        raise WebError("That address is too long.")
    if any(character <= " " or character in "\x7f\\" for character in text):
        raise WebError("A web address cannot contain spaces, backslashes or control characters.")
    if "://" not in text:
        text = f"https://{text}"
    try:
        parts = urlsplit(text)
        port = parts.port
    except ValueError:
        raise WebError("That is not a valid web address.") from None
    scheme = parts.scheme.lower()
    if scheme not in PORTS:
        raise WebError("Only http and https addresses can be read.")
    if "@" in parts.netloc:
        raise WebError("A web address with a user name or password is not read.")
    if port not in (None, PORTS[scheme]):
        raise WebError("Only the standard web ports (80 and 443) can be read.")
    host = (parts.hostname or "").rstrip(".")
    private = WebError("Only public web addresses can be read, not this computer or a local network.")
    try:
        ipaddress.ip_address(host)
    except ValueError:
        try:
            host = host.encode("idna").decode("ascii").lower()
        except UnicodeError:
            raise WebError("That is not a valid web address.") from None
        # A name without a dot, or ending in a number, is not a public site.
        if (not _HOST_NAME.fullmatch(host) or host.endswith(_LOCAL_NAMES)
                or host.rsplit(".", 1)[1].isdigit()):
            raise private from None
    else:
        if not is_public(host):
            raise private
    safe = "/%:@!$&'()*+,;=-._~[]"
    target = quote(parts.path or "/", safe=safe)
    if parts.query:
        target += "?" + quote(parts.query, safe=safe + "?")
    return Address(scheme, host, target)


def resolve(host: str, port: int) -> List[str]:
    """The host's addresses, if every one of them is public."""
    try:
        found = [item[4][0] for item in socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)]
    except (OSError, UnicodeError):
        found = []
    if not found:
        raise WebError(f"Could not find {host}.")
    if not all(is_public(address) for address in found):
        raise WebError(f"{host} points at this computer or a private network, which Latch does "
                       "not read.")
    return found


class _Connection(http.client.HTTPConnection):
    """Connects to an address already checked, while asking for the host by name."""

    def __init__(self, host: str, port: int, addresses: List[str], context=None):
        super().__init__(host, port, timeout=TIMEOUT)
        self.default_port = port  # so the Host header does not repeat it
        self._addresses = addresses
        self._context = context

    def connect(self) -> None:
        problem: OSError = OSError("no address")
        for address in self._addresses[:3]:
            try:
                sock = socket.create_connection((address, self.port), self.timeout)
                break
            except OSError as exc:
                problem = exc
        else:
            raise problem
        if self._context:  # the certificate must be the named host's
            sock = self._context.wrap_socket(sock, server_hostname=self.host)
        self.sock = sock


def _tls_context():
    """A context that verifies the certificate and the host name."""
    try:
        import truststore
    except ImportError:
        return ssl.create_default_context()
    return truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)


def open_connection(address: Address) -> http.client.HTTPConnection:
    port = PORTS[address.scheme]
    context = _tls_context() if address.scheme == "https" else None
    return _Connection(address.host, port, resolve(address.host, port), context)


def _same_site(old: Address, new: Address) -> bool:
    """Whether a redirect stays on the site that was asked for. Never from https to http."""
    return (old.host.removeprefix("www.") == new.host.removeprefix("www.")
            and (old.scheme == new.scheme or new.scheme == "https"))


def _read(response, deadline: float):
    """The body, unpacked, and whether it was cut at the size limit."""
    encoding = (response.headers.get("Content-Encoding") or "identity").strip().lower()
    if encoding in ("identity", ""):
        unpack = None
    elif encoding in ("gzip", "x-gzip", "deflate"):
        unpack = zlib.decompressobj(zlib.MAX_WBITS | 32)
    else:
        raise WebError("The page is compressed in a way Latch cannot read.")
    parts, size = [], 0
    while size <= MAX_BYTES:
        if time.monotonic() > deadline:
            raise TimeoutError
        chunk = response.read1(65536)
        if not chunk:
            break
        if unpack:  # never unpacks more than the limit, however small the download
            chunk = unpack.decompress(chunk, MAX_BYTES + 1 - size)
        parts.append(chunk)
        size += len(chunk)
    body = b"".join(parts)
    return body[:MAX_BYTES], len(body) > MAX_BYTES


def _decode(body: bytes, headers, kind: str) -> str:
    charset = headers.get_content_charset()
    if not charset and "html" in kind:
        found = re.search(rb"<meta[^>]+charset=[\"']?([A-Za-z0-9_-]+)", body[:4096], re.IGNORECASE)
        charset = found.group(1).decode("ascii") if found else None
    try:
        return body.decode(charset or "utf-8", "replace")
    except (LookupError, ValueError):
        return body.decode("utf-8", "replace")


def fetch(url: str,
          connect: Optional[Callable[[Address], http.client.HTTPConnection]] = None
          ) -> Union[Fetched, Moved]:
    """Read one page of text. Raises WebError."""
    connect = connect or open_connection
    address = parse_address(url)
    deadline = time.monotonic() + TOTAL_SECONDS
    for _ in range(MAX_REDIRECTS + 1):
        host = address.host
        connection = connect(address)
        try:
            connection.request("GET", address.target, headers={
                "User-Agent": USER_AGENT, "Accept-Encoding": "identity",
                "Accept": "text/html, text/plain, application/json;q=0.9, */*;q=0.1",
                "Connection": "close"})
            response = connection.getresponse()
            if response.status in _REDIRECTS:
                location = response.headers.get("Location")
                try:
                    if not location:
                        raise WebError("")
                    target = parse_address(urljoin(address.url, location))
                except (WebError, ValueError):
                    raise WebError(f"{host} redirects to an address Latch does not read.") from None
                if not _same_site(address, target):
                    return Moved(target.url)
                address = target
                continue
            if response.status != 200:
                meaning = http.client.responses.get(response.status, "")
                raise WebError(f"{host} answered {response.status} {meaning}".rstrip() + ".")
            kind = response.headers.get_content_type()
            if not (_MIME.fullmatch(kind) and _TEXT_TYPE.fullmatch(kind)):
                what = kind if _MIME.fullmatch(kind) else "something else"
                raise WebError(f"That address holds {what}, not text.")
            body, cut = _read(response, deadline)
            if b"\0" in body[:1024] and "charset=utf-16" not in str(response.headers).lower():
                raise WebError("That address holds binary data, not text.")
            return Fetched(address.url, kind, _decode(body, response.headers, kind), cut)
        except ssl.SSLCertVerificationError:
            raise WebError(f"The certificate of {host} could not be verified, so nothing was "
                           "read.") from None
        except ssl.SSLError:
            raise WebError(f"The secure connection to {host} failed.") from None
        except TimeoutError:
            raise WebError(f"{host} took too long to answer.") from None
        except (OSError, http.client.HTTPException, ValueError, zlib.error):
            raise WebError(f"Could not read from {host}.") from None
        finally:
            connection.close()
    raise WebError(f"{address.host} redirects too many times.")
