#!/usr/bin/env python3
import argparse
import json
import re
import sys
from collections import OrderedDict
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(
        description="Check PTO Micro Instruction Set manifest/spec/TD/test inventory consistency."
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Treat missing lowering/test references as failures.",
    )
    return parser.parse_args()


ROOT = Path(__file__).resolve().parents[3]
MANIFEST = ROOT / "docs/vpto-manifest.json"
SPEC = ROOT / "docs/vpto-spec.md"
PTO_TD = ROOT / "include/PTO/IR/PTOOps.td"
VPTO_TD = ROOT / "include/PTO/IR/VPTOOps.td"

PTO_MICRO = {"castptr", "addptr", "set_flag", "wait_flag", "get_buf", "rls_buf", "barrier"}
TEST_GLOBS = ["test/phase1/**/*.mlir", "test/phase2/**/*.mlir", "test/phase3/**/*.mlir", "test/vpto/**/*"]
LOWERING_FILES = [
    ROOT / "lib/PTO/Transforms/PTOToVPTO.cpp",
    ROOT / "lib/PTO/Transforms/PTOToVPTOLowering.cpp",
    ROOT / "lib/PTO/Transforms/VPTOLowering.cpp",
    ROOT / "lib/PTO/Transforms/VPTOLLVMEmitter.cpp",
    ROOT / "lib/PTO/Transforms/VPTOTextEmitter.cpp",
    ROOT / "lib/PTO/Transforms/PTOVPTOExpandBridgeOps.cpp",
    ROOT / "lib/PTO/Transforms/PTOVPTOPtrBoundary.cpp",
]
DIRECT_EMITTER_FILE = ROOT / "lib/PTO/Transforms/VPTOLLVMEmitter.cpp"


def entry_matches_text(entry, text: str):
    mnemonic = entry["mnemonic"]
    td_def = entry.get("td_def") or ""
    cpp_op = ""
    if td_def.endswith("Op"):
        if td_def.startswith("PTO_"):
            cpp_op = "pto::" + td_def[len("PTO_") :]
        else:
            cpp_op = "pto::" + td_def
    if td_def and td_def in text:
        return True
    if cpp_op and cpp_op in text:
        return True
    return f'pto.{mnemonic}' in text or f'"{mnemonic}"' in text


def load_manifest():
    data = json.loads(MANIFEST.read_text())
    ops = data["ops"]
    by_name = OrderedDict((entry["mnemonic"], entry) for entry in ops)
    alias_map = {}
    for entry in ops:
        alias_map[entry["mnemonic"]] = entry["mnemonic"]
        for alias in entry.get("spec_aliases", []):
            alias_map[alias] = entry["mnemonic"]
    return by_name, alias_map


def parse_td_ops(path: Path):
    text = path.read_text()
    pattern = re.compile(r'^def\s+([A-Za-z0-9_]+Op)\s*:\s*[^\n]*<"([^"]+)"', re.M)
    return OrderedDict((mnemonic, td_def) for td_def, mnemonic in pattern.findall(text))


def parse_declared_ops():
    pto_ops = parse_td_ops(PTO_TD)
    vpto_ops = parse_td_ops(VPTO_TD)
    declared = OrderedDict((mnemonic, ("include/PTO/IR/PTOOps.td", td_def))
                           for mnemonic, td_def in pto_ops.items()
                           if mnemonic in PTO_MICRO)
    for mnemonic, td_def in vpto_ops.items():
        declared[mnemonic] = ("include/PTO/IR/VPTOOps.td", td_def)
    return declared


def parse_spec_ops(alias_map):
    raw_ops = re.findall(r"### `pto\.([a-z0-9_]+)`", SPEC.read_text())
    normalized = OrderedDict()
    for op in raw_ops:
        normalized[op] = alias_map.get(op, op)
    return raw_ops, normalized


def parse_test_ops(alias_map):
    pattern = re.compile(r"pto\.([a-z0-9_]+)")
    found = set()
    for glob in TEST_GLOBS:
        for path in ROOT.glob(glob):
            if not path.is_file():
                continue
            try:
                text = path.read_text()
            except UnicodeDecodeError:
                continue
            for op in pattern.findall(text):
                normalized = alias_map.get(op)
                if normalized is not None:
                    found.add(normalized)
    return found


def parse_lowered_ops(entries):
    combined = "\n".join(path.read_text() for path in LOWERING_FILES if path.exists())
    lowered = set()
    for mnemonic, entry in entries.items():
        if entry_matches_text(entry, combined):
            lowered.add(mnemonic)
    return lowered


def parse_direct_emitter_ops(entries):
    if not DIRECT_EMITTER_FILE.exists():
        return set()
    emitter_text = DIRECT_EMITTER_FILE.read_text()
    emitted = set()
    for mnemonic, entry in entries.items():
        if entry_matches_text(entry, emitter_text):
            emitted.add(mnemonic)
    return emitted


def main():
    args = parse_args()
    manifest_ops, alias_map = load_manifest()
    declared_ops = parse_declared_ops()
    _, spec_ops = parse_spec_ops(alias_map)
    test_ops = parse_test_ops(alias_map)
    lowered_ops = parse_lowered_ops(manifest_ops)
    direct_emitter_ops = parse_direct_emitter_ops(manifest_ops)

    failures = []
    warnings = []

    spec_missing = sorted(set(spec_ops.values()) - set(manifest_ops))
    if spec_missing:
        failures.append(
            "spec headings missing from manifest: " + ", ".join(spec_missing)
        )

    declared_missing = sorted(set(declared_ops) - set(manifest_ops))
    if declared_missing:
        failures.append(
            "declared ops missing from manifest: " + ", ".join(declared_missing)
        )

    manifest_decl_mismatch = []
    for mnemonic, entry in manifest_ops.items():
        if entry["status"] == "spec_only":
            continue
        declared = declared_ops.get(mnemonic)
        if not declared:
            manifest_decl_mismatch.append(mnemonic)
            continue
        decl_path, td_def = declared
        if entry.get("declared_in") != decl_path or entry.get("td_def") != td_def:
            manifest_decl_mismatch.append(mnemonic)
    if manifest_decl_mismatch:
        failures.append(
            "manifest declaration metadata drift: " + ", ".join(sorted(manifest_decl_mismatch))
        )

    tested_missing = sorted(test_ops - set(manifest_ops))
    if tested_missing:
        failures.append(
            "test-referenced ops missing from manifest: " + ", ".join(tested_missing)
        )

    implemented_ops = {
        mnemonic for mnemonic, entry in manifest_ops.items() if entry["status"] == "implemented"
    }
    untested = sorted(implemented_ops - test_ops)
    unlowered = sorted(implemented_ops - lowered_ops)
    direct_emitter_missing = sorted(implemented_ops - direct_emitter_ops)
    spec_only_declared = sorted(
        mnemonic for mnemonic, entry in manifest_ops.items()
        if entry["status"] == "spec_only" and mnemonic in declared_ops
    )

    if spec_only_declared:
        warnings.append(
            "spec_only entries are now declared and should be promoted: "
            + ", ".join(spec_only_declared)
        )
    if untested:
        warnings.append("implemented ops without direct test reference: " + ", ".join(untested))
    if unlowered:
        warnings.append("implemented ops without lowering reference: " + ", ".join(unlowered))
    if direct_emitter_missing:
        failures.append(
            "implemented ops without direct HIVM emitter reference: "
            + ", ".join(direct_emitter_missing)
        )

    print(
        f"PTO Micro Instruction Set manifest summary: manifest={len(manifest_ops)} declared={len(declared_ops)} "
        f"spec={len(spec_ops)} tested={len(test_ops)} lowered={len(lowered_ops)}"
    )

    if failures:
        for item in failures:
            print(f"FAIL: {item}", file=sys.stderr)
    if warnings:
        for item in warnings:
            stream = sys.stderr if args.strict else sys.stdout
            prefix = "FAIL" if args.strict else "WARN"
            print(f"{prefix}: {item}", file=stream)

    if failures or (args.strict and warnings):
        return 1
    print("OK: PTO Micro Instruction Set manifest inventory check passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
