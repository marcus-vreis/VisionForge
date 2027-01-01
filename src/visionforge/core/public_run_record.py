"""Local paths and address credentials out of a run record that leaves the computer.

A run.json written on this machine names the run folder and the dataset folder
by absolute path, and a path under the home folder carries the account name
(``C:\\Users\\<name>\\...``, ``/home/<name>/...``). A record shared on a public
archive keeps only the final name of each path: the dataset stays recognizable
(``exemplo-anomalia``) and the fingerprint still identifies its contents. A web
address loses its user and password (ADR-174). The Hub checkpoint (ADR-288) and the
tracker parameters (ADR-170) follow the same rules.
"""

from __future__ import annotations

import re
from pathlib import PurePosixPath, PureWindowsPath
from typing import Any

# https://user:token@host/... A user alone may be a token too (GitHub takes one). A
# quote or > followed by a delimiter closes the address, as in "https://a.com","b@c.com";
# any other may be part of a password.
_USER_INFO = re.compile(r"://((?:(?![\"'>][\s,;:)\]}>])[^\s/?#])*)@")
# The short form of a Git remote, user@host:path, with no scheme. The user, which may
# come with its Windows domain (DOM\user), starts the text or follows a delimiter, never
# a slash, where the @ is in a path. The host has a letter or is an IP, which leaves
# mAP@0.5:0.95 alone, and the path has a slash, starts at a Windows drive or ends in
# .git, which tells it from an e-mail address or a port. No e-mail address has a bare
# IP for a host, so there a single name is a path too. pkg@https://... is no host, and
# neither is the IoU of AP@IoU:0.5/0.95: only AP and mAP, written so, are the metric.
_DELIMITER = r"\s'\"`<>()\[\]{}|,;:="
_IPV4 = r"\d+(?:\.\d+){3}"
_IPV6 = r"\[[\da-fA-F:.]+(?:%[\w.~-]+)?\]"
_SHORT_HOST = rf"(?:[\d.-]*[A-Za-z][\w.-]*|{_IPV4}|{_IPV6})"
# The :: tells an address from the thresholds of AP@[.5:.95].
_SURE_IP = rf"(?:{_IPV4}|(?=\[[^\]]*::){_IPV6})"
_SHORT_PATH = r"(?:[A-Za-z]:\\|[^\s'\"<>|,;@]*?(?:/|\.git\b))"
_SHORT_USER = re.compile(
    rf"(?<![^{_DELIMITER}])(?!m?AP@(?i:iou):0?\.\d)"
    rf"((?:[\w.-]+\\{{1,2}})?[^{_DELIMITER}\\/]+)@"
    rf"(?={_SHORT_HOST}:(?!//){_SHORT_PATH}|{_SURE_IP}:[A-Za-z_~])"
)
# The user every Git host shares over SSH: no secret, and the address needs it.
_SHARED_GIT_USER = "git"
# The rest of a path inside free text, up to the first space or quote. Only the folder
# of an account, the one after Users or home, may hold spaces ("Ana Silva"): it must be
# closed by a slash, so the text after a path that ends there is not taken for it.
_ACCOUNT = r"[^\\/:;,=+*?'\"<>|\[\]\r\n]*[^\s\\/:;,=+*?'\"<>|\[\]](?=[\\/])"
_PATH_REST = (
    rf"(?:(?:[^\s'\"<>|]*[\\/])?(?i:Users|home)[\\/]+{_ACCOUNT})?" r"[^\s'\"<>|]*"
)
# A file: address (file:///home/..., file:///C:/..., file://server/...) names the
# same folders as the path in it.
_FILE_ADDRESS = re.compile(rf"\bfile:[\\/]{_PATH_REST}", re.I)
# A drive or UNC path inside free text.
_EMBEDDED_WINDOWS = re.compile(rf"(?:\b[A-Za-z]:[\\/]|\\\\){_PATH_REST}")
# The POSIX folders that hold accounts, mounts and notebooks (Colab's /content).
_EMBEDDED_POSIX = re.compile(
    r"(?<![\w.~/])/"
    r"(?=(?:home|Users|root|content|mnt|media|tmp|var|opt|srv|workspace)/)"
    rf"{_PATH_REST}"
)
# An account folder that ends a quoted path: only there may its name hold spaces.
_QUOTED_ACCOUNT = re.compile(
    r"(['\"])(?=file:[\\/]|[A-Za-z]:[\\/]|[\\/])[^'\"<>|\r\n]*[\\/](?i:Users|home)"
    r"[\\/]+[^\\/'\"<>|\r\n]+[\\/]*\1"
)
# What the folder of an account becomes when a path ends there.
_HOME_NAME = "~"
_ACCOUNT_PARENTS = {"users", "home"}
_CLOSING = ".,;:)]}"
# An approximate rate, ~ms/step, has the form of ~ana/x. Only a known unit per a
# known unit, with no further folder or extension, is one.
_UNIT = (
    r"(?:[num]?s|secs?|min|h|[KMGT]?i?B|its?|iters?|steps?|epochs?|batch(?:es)?"
    r"|imgs?|images?|frames?|samples?|tokens?)"
)
_RATE = rf"{_UNIT}/{_UNIT}(?![\w\\/-]|\.\w)"
# A home folder, ~/x, ~\x or ~ana/x. After a slash the ~ms is an account in a web
# address, never a rate. tracking_privacy reads the same rule.
HOME_FOLDER = rf"(?:(?<=[\\/~])~|~(?!{_RATE}))(?:[A-Za-z_][\w.-]*)?[\\/]"
_HOME = re.compile(HOME_FOLDER)
# The ~ana of a web address is not a folder of this machine.
_EMBEDDED_HOME = re.compile(rf"(?<![\w~\\/]){HOME_FOLDER}[^\s'\"<>|]*")


def without_local_paths(value: Any) -> Any:
    """``value`` with local absolute paths reduced to their final name.

    A path that ends at the folder of an account becomes ``~``, since its final
    name is the account's. An address in it also loses its user and password. Dictionaries and lists
    are rebuilt; numbers, booleans and ``None`` pass through unchanged.
    """
    if isinstance(value, dict):
        return {key: without_local_paths(item) for key, item in value.items()}
    if isinstance(value, list):
        return [without_local_paths(item) for item in value]
    if isinstance(value, str):
        return _text_without_local_paths(value)
    return value


def without_user_info(text: str) -> str:
    """``text`` with no user or password in an address; ``git@`` alone stays.

    Both forms count: ``scheme://user:password@host`` and ``user@host:path``.
    """
    text = _USER_INFO.sub(_address_start, text)
    return _SHORT_USER.sub(_short_address_start, text)


def _address_start(address: re.Match[str]) -> str:
    return address.group() if address.group(1) == _SHARED_GIT_USER else "://"


def _short_address_start(user: re.Match[str]) -> str:
    return user.group() if user.group(1) == _SHARED_GIT_USER else ""


def _text_without_local_paths(text: str) -> str:
    text = without_user_info(text)
    if _is_absolute(text):
        return _final_name(text)
    text = _QUOTED_ACCOUNT.sub(rf"\1{_HOME_NAME}\1", text)
    for embedded in (
        _FILE_ADDRESS,
        _EMBEDDED_WINDOWS,
        _EMBEDDED_POSIX,
        _EMBEDDED_HOME,
    ):
        text = embedded.sub(lambda match: _final_name(match.group()), text)
    return text


def _is_absolute(text: str) -> bool:
    if PureWindowsPath(text).is_absolute():
        return True
    if _HOME.match(text) or _FILE_ADDRESS.match(text):
        return True
    return text.startswith("/") and len(PurePosixPath(text).parts) > 1


def _final_name(path: str) -> str:
    *folders, name = path.replace("\\", "/").rstrip("/").split("/")
    parents = [folder for folder in folders if folder]
    account = parents[-1].lower() in _ACCOUNT_PARENTS if parents else name[:1] == "~"
    if not account:
        return name
    # The punctuation belongs to the text around the path, not to the name.
    return _HOME_NAME + name[len(name.rstrip(_CLOSING)) :]
