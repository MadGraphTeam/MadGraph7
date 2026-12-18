"""The loop-induced matrix elements in a gridpack: the files their libraries read
at run time, at the same relative paths as in the process directory, and for
MadLoop the shared libraries its workers are linked to."""
import os
import re
import shutil
import subprocess
import sys

# next to SubProcesses; the workers look for their shared libraries here first
# (loop_umami.cpp)
RUNTIME_LIBRARIES = "runtime_lib"
# part of the C library, which has to be the one of the machine
_GLIBC = re.compile(
    r"(ld-linux.*|linux-vdso|linux-gate|lib(c|m|dl|rt|pthread|util|resolv|mvec))\.so")


def _ldd(path: str) -> dict:
    """The shared libraries of an executable on Linux as {name: path}."""
    output = subprocess.run(["ldd", path], capture_output=True, text=True, check=True).stdout
    missing = re.findall(r"(\S+) => not found", output)
    if missing:
        raise RuntimeError(f"cannot find {', '.join(missing)}, needed by {path}")
    return {name: target for name, target in re.findall(r"(\S+) => (/\S+)", output)
            if not _GLIBC.match(name)}


def _otool(path: str) -> dict:
    """The same on macOS, without the libraries of the system."""
    found = {}
    pending = [(path, [])]
    while pending:
        current, inherited = pending.pop()
        directory = os.path.dirname(os.path.realpath(current))

        def expand(name):
            return name.replace("@loader_path", directory).replace(
                "@executable_path", os.path.dirname(os.path.realpath(path)))

        text = subprocess.run(["otool", "-l", current],
                              capture_output=True, text=True, check=True).stdout
        rpaths = inherited + [expand(rpath) for rpath in re.findall(
            r"cmd LC_RPATH\n.*\n\s+path (.*) \(offset", text)]
        for name in re.findall(
                r"cmd LC_LOAD_(?:WEAK_)?DYLIB\n.*\n\s+name (.*) \(offset", text):
            base = os.path.basename(name)
            if name.startswith(("/usr/lib/", "/System/")) or base in found:
                continue
            candidates = ([os.path.join(rpath, name[len("@rpath/"):]) for rpath in rpaths]
                          if name.startswith("@rpath/") else [expand(name)])
            target = next((c for c in candidates if os.path.exists(c)), None)
            if target is None:
                raise RuntimeError(f"cannot find {name}, needed by {current}")
            found[base] = target
            pending.append((target, rpaths))
    return found


def shared_libraries(path: str) -> dict:
    return (_otool if sys.platform == "darwin" else _ldd)(path)


def copy_loop_induced(metas: list, gridpack_path: str) -> None:
    """Copy what the loop-induced subprocesses of ``metas`` need at run time from
    the process directory, the current one, to the gridpack."""
    for meta in metas:
        library = meta["me_path"]
        source = os.path.dirname(library)
        target = os.path.join(gridpack_path, source)
        os.makedirs(target, exist_ok=True)
        shutil.copy(library, target)
        if meta["backend"] == "pyamplicol_loop":
            shutil.copytree(os.path.join(source, "pyamplicol"),
                            os.path.join(target, "pyamplicol"))
            continue
        worker = os.path.join(source, "loop_worker")
        shutil.copy(worker, target)
        # files in place of the links to the rest of the output
        shutil.copytree(os.path.join(source, "MadLoop5_resources"),
                        os.path.join(target, "MadLoop5_resources"))
        madloop = os.path.dirname(os.path.dirname(source))
        # the model code looks for this one in the directories above
        cards = os.path.join(gridpack_path, madloop, "Cards")
        os.makedirs(cards, exist_ok=True)
        shutil.copy(os.path.join(madloop, "Cards", "ident_card.dat"), cards)
        libraries = os.path.join(gridpack_path, madloop, RUNTIME_LIBRARIES)
        os.makedirs(libraries, exist_ok=True)
        for name, path in shared_libraries(worker).items():
            if not os.path.exists(os.path.join(libraries, name)):
                shutil.copy(path, os.path.join(libraries, name))
