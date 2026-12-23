"""Build the standalone Blood encoder and/or its matched Rust control."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import statistics
import subprocess
import tempfile
from time import perf_counter

here = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--opt", default="3", choices=["3", "s", "z"])
parser.add_argument("--engine", choices=["blood", "rust", "rust-indexed", "both"], default="blood")
parser.add_argument("--trials", type=int, help="time N clean compiler + linker runs per engine")
parser.add_argument("--reuse-cache", action="store_true", help="keep the toolchain cache between clean trials")
args = parser.parse_args()
if args.trials is not None and args.trials < 1:
    parser.error("--trials must be positive")
opt = args.opt
root = here.parent
dist = root / "dist"
dist.mkdir(exist_ok=True)
model = (root / "model.bin").read_bytes()
if hashlib.sha256(model).hexdigest() != "a0d8fa9aaf66347299e6b3876aa7727b60ef226c30ccef0d7246d7635623b6eb":
    raise ValueError("Expected the NanoSig-841K checkpoint")


def lexicon():
    # One probe for all categories. Store the word too, for exact matching.
    source = (root / "src/lexicon.rs").read_text()
    groups = (
        "PRON_1 PRON_2 PRON_3 ARTICLES PREPS CCONJ SCONJ AUX MODALS NEG "
        "FORMAL_DISC HEDGES INTENS INFORMAL ARCHAIC WH_WORDS QUANT"
    )
    words = {}
    for i, name in enumerate(groups.split()):
        table = re.search(rf"pub const {name}: .*?= &\[(.*?)\];", source, re.S)[1]
        entries = re.findall(r'b"([a-z\']+)"', table)
        if not entries or len(entries) != table.count('b"'):
            raise ValueError(f"Unexpected lexicon format in {name}")
        for word in entries:
            words[word] = words.get(word, 0) | (1 << min(i, 15))
    if len(words) >= 512:
        raise ValueError("Lexicon needs a larger probe table")
    data = bytearray(1024)
    for word, mask in words.items():
        h = 0xcbf29ce484222325
        for b in word.encode():
            h = (h ^ b) * 0x100000001b3 & 511
        while data[h*2:h*2+2] != b"\0\0":
            h = (h + 1) & 511
        data[h*2:h*2+2] = len(data).to_bytes(2, "little")
        data.extend(mask.to_bytes(2, "little") + bytes([len(word)]) + word.encode())
    return data


def compile_wasm(engine, tmp, target):
    ld = os.getenv("BLOOD_WASM_LD", "wasm-ld")
    flags = [str(tmp / "abi.o"), "--export=reserve", "--export=embed", "--export=width",
             "--export=embed_post", "-z", "stack-size=393216", "--strip-all"]
    if engine.startswith("rust"):
        features = "+simd128,+bulk-memory,+nontrapping-fptoint,+sign-ext"
        command = [
            "rustc", "--edition=2024", "--crate-type=cdylib", "--target=wasm32-unknown-unknown",
            "-C", f"opt-level={opt}", "-C", "lto=thin", "-C", "codegen-units=1",
            "-C", "panic=abort", "-C", f"target-feature={features}", "-C", f"linker={ld}",
            "--remap-path-prefix", f"{root}=/build",
        ]
        if engine == "rust-indexed":
            command.extend(["--cfg", "indexed"])
        for flag in flags:
            command.extend(["-C", f"link-arg={flag}"])
        command.extend(["rust/encoder.rs", "-o", target])
        env = os.environ.copy()
    else:
        linker = tmp / "link"
        linker.write_text(f'#!/bin/sh\nexec {shlex.quote(ld)} "$@" {shlex.join(flags)}\n')
        linker.chmod(0o755)
        env = {**os.environ, "BLOOD_WASM_LD": str(linker)}
        store = here / ".blood" / f"wasm-{opt}"
        if args.trials:
            store = target.parent / "store"
            env["BLOOD_OBJ_CACHE"] = "0"
        command = ["blood", "--db", store, "build", "nano.encode", "--emit", "cdylib",
                   "--target", "wasm32-unknown-unknown", "--release", "--opt", opt, "-o", target]
    if args.trials and not args.reuse_cache:
        env["XDG_CACHE_HOME"] = str(target.parent / "cache")
    start = perf_counter()
    subprocess.run(command, env=env, cwd=here, check=True)
    return perf_counter() - start


with tempfile.TemporaryDirectory(dir=dist) as tmp:
    tmp = Path(tmp)
    with (tmp / "data.h").open("w") as header:
        for name, data in [("model", model), ("lexicon", lexicon())]:
            print(f"static const unsigned char {name}[] = {{", file=header)
            for i in range(0, len(data), 64):
                print(",".join(map(str, data[i:i+64])) + ",", file=header)
            print("};", file=header)
    obj = tmp / "abi.o"
    subprocess.run([os.getenv("BLOOD_CC", "clang"), "--target=wasm32", "-Oz", "-I", tmp,
                    "-c", here / "abi.c", "-o", obj], check=True)
    engines = ["blood", "rust"] if args.engine == "both" else [args.engine]
    times = {engine: [] for engine in engines}
    # Alternate build order. Both consume the same prepared object. Exclude
    # shared data generation, clang and Binaryen from compiler timings.
    for trial in range(args.trials or 1):
        for engine in (engines if trial % 2 == 0 else reversed(engines)):
            with tempfile.TemporaryDirectory(dir=tmp) as run:
                target = Path(run) / "encoder.wasm"
                times[engine].append(compile_wasm(engine, tmp, target))
                target.replace(tmp / f"{engine}.wasm")
    # Only the extension ABI is public. In particular, exclude Blood's allocator:
    # its heap would overlap the region used by reserve().
    graph = tmp / "exports.json"
    graph.write_text(json.dumps([dict(name=s, export=s, root=True)
                                for s in ("memory", "reserve", "embed", "embed_post", "width")]))
    for engine in engines:
        subprocess.run(["wasm-metadce", "--enable-simd", "--enable-bulk-memory",
                        "--enable-nontrapping-float-to-int", "--enable-sign-ext",
                        tmp / f"{engine}.wasm", "-f", graph, "-o", tmp / "final.wasm"], check=True)
        name = "blood.wasm" if engine == "blood" and opt == "3" else f"{engine}-{opt}.wasm"
        (tmp / "final.wasm").replace(dist / name)
        if args.trials:
            print(f"{name} clean compile + link median: {statistics.median(times[engine]):.3f}s",
                  [round(t, 3) for t in times[engine]])
