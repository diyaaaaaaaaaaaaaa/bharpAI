"""Whether a web request really comes from this computer, and not through a tunnel or a proxy."""
import re

from fastapi import Request

HOST = "127.0.0.1"
# Headers that a tunnel or a proxy adds. A program on this computer sends none of them.
_FORWARDED = re.compile(r"(?i)forwarded|via|x-forwarded-.*|x-real-ip|cf-.*|cdn-loop|.*zrok.*")


def is_from_this_computer(request: Request, port: int) -> bool:
    came_from, address = request.client.host if request.client else "", f"{HOST}:{port}"
    return (came_from == HOST and request.headers.get("host") == address
            and request.headers.get("origin") in (None, f"http://{address}")
            and not any(_FORWARDED.fullmatch(name) for name in request.headers))
