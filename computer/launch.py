"""Permission-gated application launch capability."""

from __future__ import annotations

import subprocess
import os
import shutil
import sys
import re
import logging
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any
from tools.base import PermissionLevel, RiskLevel, Tool, ToolMetadata, ToolResult

logger = logging.getLogger(__name__)

#: A mistyped application name is only corrected when a known name is at least
#: this similar, the length gap is small, and the best match beats the runner-up
#: by a clear margin. These bound a fuzzy guess; they do not create one.
_APPLICATION_TYPO_CUTOFF = 0.82
_APPLICATION_TYPO_MARGIN = 0.05
_MAX_TYPO_LENGTH_GAP = 3
# Curated aliases mapping friendly names to real executables. This is a small
# interoperability table (not command recognition): users say "calculator" but
# the binary is `calc.exe`, "vscode" but the binary is `Code.exe`, and so on.
_APPLICATION_ALIASES: dict[str, tuple[str, ...]] = {
    "notepad": ("notepad.exe",),
    "calculator": ("calc.exe",),
    "calc": ("calc.exe",),
    "paint": ("mspaint.exe",),
    "explorer": ("explorer.exe",),
    "file explorer": ("explorer.exe",),
    "task manager": ("Taskmgr.exe",),
    "command prompt": ("cmd.exe",),
    "cmd": ("cmd.exe",),
    "terminal": ("wt.exe", "powershell.exe"),
    "powershell": ("powershell.exe",),
    "windows terminal": ("wt.exe",),
    "vscode": ("Code.exe",),
    "vs code": ("Code.exe",),
    "visual studio code": ("Code.exe",),
    "chrome": ("chrome.exe",),
    "google chrome": ("chrome.exe",),
    "edge": ("msedge.exe",),
    "microsoft edge": ("msedge.exe",),
    "firefox": ("firefox.exe",),
    "word": ("WINWORD.EXE",),
    "excel": ("EXCEL.EXE",),
    "powerpoint": ("POWERPNT.EXE",),
    "outlook": ("OUTLOOK.EXE",),
    "spotify": ("Spotify.exe",),
    "discord": ("Discord.exe",),
    "steam": ("steam.exe",),
    "vlc": ("vlc.exe",),
    "settings": ("SystemSettings.exe",),
    "fallout new vegas": ("FalloutNV.exe", "FalloutNVLauncher.exe"),
    "fallout nv": ("FalloutNV.exe", "FalloutNVLauncher.exe"),
    "fnv": ("FalloutNV.exe", "FalloutNVLauncher.exe"),
}

def known_application_names() -> tuple[str, ...]:
    """Friendly application names Atlas can resolve to a real executable.

    This is the single registry other layers validate a destination against, so
    destination recognition is registry-driven instead of duplicated as a
    keyword list in the interpreter or the intent engine.
    """

    return tuple(_APPLICATION_ALIASES)


def _windows_search_dirs() -> list[Path]:
    system_root = Path(os.environ.get("SystemRoot", "C:\\Windows"))
    return [system_root / "System32", system_root]

def _find_executable_below(root: Path, executable_name: str, *, max_depth: int = 3) -> list[Path]:
    # Shallow, case-insensitive search for an executable under a root.
    if not root.is_dir():
        return []
    matches: list[Path] = []
    target = executable_name.casefold()
    stack: list[tuple[Path, int]] = [(root, 0)]
    while stack:
        directory, depth = stack.pop()
        try:
            entries = list(directory.iterdir())
        except OSError:
            continue
        for entry in entries:
            try:
                if entry.is_file() and entry.name.casefold() == target:
                    matches.append(entry)
                elif entry.is_dir() and depth < max_depth:
                    stack.append((entry, depth + 1))
            except OSError:
                continue
    return matches

def _alias_executables(normalized: str) -> list[str]:
    # Return executable names for a friendly application name.
    aliases = list(_APPLICATION_ALIASES.get(normalized, ()))
    # Also match "notepad app", "the calculator", etc.
    for key, names in _APPLICATION_ALIASES.items():
        if key and key in normalized:
            aliases.extend(names)
    return aliases

def _confident_application_correction(normalized: str) -> str:
    """Return a confident correction for a mistyped application name, or "".

    People type "open chrmoe" and "open vsocde". Rather than growing a list of
    misspellings, the request is compared against the names Atlas already knows
    (the alias table and the executables it maps to) and the installed
    application list. A correction is only returned when exactly one candidate
    is close *and* clearly closer than the rest; anything ambiguous is left
    alone so Atlas reports "I could not find that application" instead of
    opening the wrong program.
    """

    if not normalized or len(normalized) < 3:
        return ""
    vocabulary: set[str] = set()
    for key, executables in _APPLICATION_ALIASES.items():
        vocabulary.add(key.casefold())
        for executable in executables:
            vocabulary.add(executable.removesuffix(".exe").casefold())
    scored: list[tuple[float, str]] = []
    for candidate in vocabulary:
        if candidate == normalized:
            return ""  # Already spelled correctly; no correction is warranted.
        if abs(len(candidate) - len(normalized)) > _MAX_TYPO_LENGTH_GAP:
            continue
        ratio = SequenceMatcher(None, normalized, candidate).ratio()
        if ratio >= _APPLICATION_TYPO_CUTOFF:
            scored.append((ratio, candidate))
    if not scored:
        return ""
    scored.sort(reverse=True)
    best_ratio, best = scored[0]
    if len(scored) > 1 and best_ratio - scored[1][0] < _APPLICATION_TYPO_MARGIN:
        # Two names are equally plausible: guessing would open the wrong app.
        return ""
    return best


def resolve_application_name(name: str, *, _allow_correction: bool = True) -> Path | None:
    """Resolve an installed application name to a concrete executable."""

    normalized = name.strip().casefold()
    candidates: list[Path] = []
    local_app_data = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
    program_files = Path(os.environ.get("ProgramFiles", "C:\\Program Files"))
    executable_name = normalized if normalized.endswith(".exe") else f"{normalized}.exe"

    # 1. Resolve through the alias table (friendly name -> real binary).
    for alias in _alias_executables(normalized):
        for directory in _windows_search_dirs():
            alias_candidate = directory / alias
            if alias_candidate.is_file():
                candidates.append(alias_candidate)
        located = shutil.which(alias)
        if located:
            candidates.append(Path(located))
        # Per-user installs (VS Code, etc.) live under %LOCALAPPDATA%\Programs.
        candidates.extend(_find_executable_below(local_app_data / "Programs", alias))

    # 2. Resolve directly by name via PATH and Windows system directories.
    executable = shutil.which(executable_name) or shutil.which(name)
    if executable:
        candidates.append(Path(executable))
    for directory in _windows_search_dirs():
        direct_candidate = directory / executable_name
        if direct_candidate.is_file():
            candidates.append(direct_candidate)

    candidates.extend([
        local_app_data / normalized / executable_name,
        program_files / normalized / executable_name,
        Path(os.environ.get("ProgramFiles(x86)", "C:\\Program Files (x86)")) / normalized / executable_name,
    ])
    candidates.extend(_registry_application_executables(normalized))

    # Portable and per-user applications often install under a directory whose
    # name matches the request. Match on any meaningful token ("razer synapse"
    # -> "Razer") and scan a few levels deep for the real executable.
    name_tokens = {token for token in re.findall(r"[a-z0-9]+", normalized) if len(token) >= 3}
    program_files_x86 = Path(os.environ.get("ProgramFiles(x86)", "C:\\Program Files (x86)"))
    for root in (local_app_data, program_files, program_files_x86):
        if not root.is_dir():
            continue
        for directory in root.iterdir():
            directory_name = directory.name.casefold()
            if normalized not in directory_name and not (name_tokens & set(re.findall(r"[a-z0-9]+", directory_name))):
                continue
            try:
                for depth_glob in ("*.exe", "*/*.exe", "*/*.exe"):
                    candidates.extend(directory.glob(depth_glob))
            except OSError:
                continue
    # Rank candidates: exact/named matches and non-helper binaries first, so a
    # nested engine (RazerAppEngine.exe) beats an uninstaller/setup stub.
    def _rank(candidate: Path) -> tuple[int, int, int, int, str]:
        stem = candidate.stem.casefold()
        noise = any(marker in stem for marker in _REGISTRY_EXE_NOISE)
        named = stem == normalized or stem in name_tokens
        # Exact match on the full normalized name (e.g., "fallout new vegas" vs "vegas")
        exact_full = stem == normalized.replace(" ", "")
        # Count how many request tokens appear in the stem
        token_match_count = sum(1 for token in name_tokens if token in stem)
        # Also check parent directory name for token matches (helps with abbreviated exe names)
        parent_dir_tokens = set()
        try:
            parent_name = candidate.parent.name.casefold()
            parent_dir_tokens = {token for token in re.findall(r"[a-z0-9]+", parent_name) if len(token) >= 3}
        except Exception:
            pass
        parent_token_match_count = sum(1 for token in name_tokens if token in parent_dir_tokens)
        total_token_matches = token_match_count + parent_token_match_count
        # Tier 0: exact full name match (highest priority)
        # Tier 1: exact stem match or named token match
        # Tier 2: multiple token matches without noise (more tokens = better)
        # Tier 3: single token match without noise
        # Tier 4: no token match, no noise
        # Tier 5: noise (installers, helpers, etc.)
        if exact_full:
            tier = 0
        elif named:
            tier = 1
        elif total_token_matches >= 2 and not noise:
            tier = 2
        elif total_token_matches == 1 and not noise:
            tier = 3
        elif not noise:
            tier = 4
        else:
            tier = 5
        # Negative total_token_matches so more matches = better (lower tuple)
        return (tier, -total_token_matches, -parent_token_match_count, len(stem), stem)

    candidates.sort(key=_rank)
    for candidate in candidates:
        if candidate.is_file() and candidate.suffix.casefold() == ".exe":
            return candidate.resolve()
    if _allow_correction:
        # A near-miss name ("chrmoe", "vsocde") is retried once against a
        # confidently corrected spelling. The correction must actually resolve,
        # so a typo of an application that is not installed still fails here.
        corrected = _confident_application_correction(normalized)
        if corrected and corrected != normalized:
            logger.info("Retrying application resolution with corrected name: %s", corrected)
            return resolve_application_name(corrected, _allow_correction=False)
    return None


# Substrings that mark an executable as an installer/updater/helper rather than
# the application itself. These are de-prioritized so the real binary wins.
_REGISTRY_EXE_NOISE = (
    "uninstall",
    "installer",
    "setup",
    "upgrade",
    "update",
    "helper",
    "service",
    "crashpad",
    "crashreport",
)


def _name_tokens(text: str) -> set[str]:
    return {token for token in re.findall(r"[a-z0-9]+", text.casefold()) if len(token) >= 3}


def _matches_registry_entry(normalized_name: str, display_name: str, install_location: Path | None) -> bool:
    # Accept if the full request appears, or if every meaningful token of the
    # request appears (e.g. "razer synapse" matches "Razer Synapse 3").
    haystacks = [display_name]
    if install_location is not None:
        haystacks.append(install_location.as_posix().casefold())
    for haystack in haystacks:
        if normalized_name in haystack:
            return True
        request_tokens = _name_tokens(normalized_name)
        if request_tokens and request_tokens.issubset(_name_tokens(haystack)):
            return True
    return False

def _registry_application_executables(normalized_name: str) -> list[Path]:
    if sys.platform != "win32":
        return []
    try:
        import winreg
    except ImportError:
        return []

    locations = (
        (winreg.HKEY_CURRENT_USER, r"Software\Microsoft\Windows\CurrentVersion\Uninstall"),
        (winreg.HKEY_LOCAL_MACHINE, r"Software\Microsoft\Windows\CurrentVersion\Uninstall"),
        (winreg.HKEY_LOCAL_MACHINE, r"Software\Wow6432Node\Microsoft\Windows\CurrentVersion\Uninstall"),
    )
    candidates: list[Path] = []
    for root, path in locations:
        try:
            with winreg.OpenKey(root, path) as uninstall_key:
                for index in range(winreg.QueryInfoKey(uninstall_key)[0]):
                    try:
                        with winreg.OpenKey(uninstall_key, winreg.EnumKey(uninstall_key, index)) as app_key:
                            display_name = str(_registry_value(app_key, winreg, "DisplayName") or "").casefold()
                            install_location_value = str(_registry_value(app_key, winreg, "InstallLocation") or "").strip()
                            install_location = Path(install_location_value) if install_location_value else None
                            display_icon = str(_registry_value(app_key, winreg, "DisplayIcon") or "")
                            if not _matches_registry_entry(normalized_name, display_name, install_location):
                                continue
                            icon_path = Path(re.split(r",\s*-?\d+$", display_icon.strip('"'), maxsplit=1)[0])
                            if icon_path.suffix.casefold() == ".exe":
                                candidates.append(icon_path)
                            # Some entries leave InstallLocation empty but the
                            # DisplayIcon sits inside the real install dir (Razer
                            # Synapse: ProgramData\Razer\Razer Synapse\synapse.ico).
                            if install_location is None and display_icon:
                                icon_dir = icon_path.parent
                                if icon_dir.is_dir():
                                    install_location = icon_dir
                            if install_location is not None and install_location.is_dir():
                                # Scan a few levels deep and rank by name match so
                                # nested engines (RazerAppEngine) are found while
                                # uninstallers/setup stubs are pushed down.
                                for depth_glob in ("*.exe", "*/*.exe", "*/*.exe"):
                                    for found in install_location.glob(depth_glob):
                                        if found.is_file():
                                            candidates.append(found)
                    except OSError:
                        continue
        except OSError:
            continue
    return _rank_registry_candidates(normalized_name, candidates)


def _rank_registry_candidates(normalized_name: str, candidates: list[Path]) -> list[Path]:
    # Best candidate first: stem shares a token with the request and is not an
    # installer/updater/helper. Sorting here lets resolve_application_name pick
    # the real binary rather than the alphabetically-first helper exe.
    request_tokens = _name_tokens(normalized_name)
    unique: list[Path] = []
    seen: set[str] = set()
    for candidate in candidates:
        key = str(candidate).casefold()
        if key not in seen:
            seen.add(key)
            unique.append(candidate)

    def score(candidate: Path) -> tuple[int, int, int, int, str]:
        stem = candidate.stem.casefold()
        noise = any(marker in stem for marker in _REGISTRY_EXE_NOISE)
        token_match_count = sum(1 for token in request_tokens if token in stem)
        # Also check parent directory name for token matches (helps with abbreviated exe names)
        parent_dir_tokens = set()
        try:
            parent_name = candidate.parent.name.casefold()
            parent_dir_tokens = {token for token in re.findall(r"[a-z0-9]+", parent_name) if len(token) >= 3}
        except Exception:
            pass
        parent_token_match_count = sum(1 for token in request_tokens if token in parent_dir_tokens)
        total_token_matches = token_match_count + parent_token_match_count
        exact_full = stem == normalized_name.replace(" ", "")
        # Tier 0: exact full name match
        # Tier 1: multiple token matches without noise
        # Tier 2: single token match without noise
        # Tier 3: no noise but no token match
        # Tier 4: noise (installers, helpers, etc.)
        if exact_full:
            tier = 0
        elif total_token_matches >= 2 and not noise:
            tier = 1
        elif total_token_matches == 1 and not noise:
            tier = 2
        elif not noise:
            tier = 3
        else:
            tier = 4
        return (tier, -total_token_matches, -parent_token_match_count, len(stem), stem)

    return sorted(unique, key=score)


def _registry_value(key: Any, winreg: Any, name: str) -> Any:
    try:
        return winreg.QueryValueEx(key, name)[0]
    except OSError:
        return None


class ApplicationLaunchTool(Tool):
    metadata = ToolMetadata(
        name="applications.launch",
        description="Launch one explicitly selected Windows executable.",
        category="computer.applications",
        input_schema={
            "executable": {"type": "string"},
            "arguments": {"type": "array", "items": {"type": "string"}},
        },
        output_schema={"pid": {"type": "integer"}, "executable": {"type": "string"}},
        permission_level=PermissionLevel.LOW_RISK,
        risk_level=RiskLevel.LOW,
        # Launching twice opens a second window: a duplicate side effect.
        retry_safe=False,
    )

    def execute(self, parameters: dict[str, Any]) -> ToolResult:
        try:
            self.validate(parameters)
            executable = Path(str(parameters["executable"])).expanduser().resolve()
            arguments = parameters.get("arguments", [])
            if not executable.is_file():
                return ToolResult.failure(f"Executable not found: {executable}")
            if executable.suffix.casefold() != ".exe":
                return ToolResult.failure("Application launch only accepts .exe files")
            if not isinstance(arguments, list) or not all(isinstance(item, str) for item in arguments):
                return ToolResult.failure("Application arguments must be a list of strings")

            process = subprocess.Popen(
                [str(executable), *arguments],
                shell=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            return ToolResult(
                success=True,
                status="started",
                output={"pid": process.pid, "executable": str(executable)},
            )
        except (KeyError, OSError, ValueError, subprocess.SubprocessError) as exc:
            return ToolResult.failure(str(exc), recoverable=True)


class NamedApplicationLaunchTool(Tool):
    metadata = ToolMetadata(
        name="applications.launch_named",
        description="Resolve and launch a trusted installed Windows application by name.",
        category="computer.applications",
        input_schema={"application": {"type": "string"}},
        output_schema={"pid": {"type": "integer"}, "application": {"type": "string"}, "executable": {"type": "string"}},
        permission_level=PermissionLevel.LOW_RISK,
        risk_level=RiskLevel.LOW,
        # Launching twice opens a second window: a duplicate side effect.
        retry_safe=False,
    )

    def execute(self, parameters: dict[str, Any]) -> ToolResult:
        try:
            self.validate(parameters)
            application = str(parameters["application"]).strip()
            if not application:
                return ToolResult.failure("Application name cannot be empty")
            executable = resolve_application_name(application)
            if executable is None:
                return ToolResult.failure(f"Could not resolve a trusted executable for: {application}", recoverable=True)
            process = subprocess.Popen(
                [str(executable)],
                shell=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            return ToolResult(
                success=True,
                status="started",
                output={"pid": process.pid, "application": application, "executable": str(executable)},
            )
        except (KeyError, OSError, ValueError, subprocess.SubprocessError) as exc:
            return ToolResult.failure(str(exc), recoverable=True)
