"""RCAS reads inside its source image (runtime/shaders/fsr_rcas.comp FsrRcasLoadF), without game files or a GPU.

RCAS reads the pixel p and its four neighbours p +- 1, so every pixel on the image's four edges reads one texel outside
it, in both of its uses (the window scaling's FSR 1, vk_fsr.c, and FSR 3.1's sharpening, vk_fsr3.c via vk_fsr_rcas),
and FsrRcasLoadF clamps p to the image. This reads the committed SPIR-V (runtime/fsr_rcas_spv.h, built from the shader
by tools/build_shaders.py, which --check keeps in step with it) and checks that the module queries the image's size
(OpImageQuerySizeLod or OpImageQuerySize), that it fetches texels, and that every OpImageFetch coordinate is produced by
a clamp whose upper bound derives from that size query: an OpExtInst GLSL.std.450 SClamp or UClamp, an SMin or UMin
with the size on one side (under an SMax or UMax for the lower bound), or an OpCompositeConstruct of such components.
The bound is traced through the operands of the instructions that define it (a subtraction of one, a conversion), so a
clamp to a constant or to nothing fails.

What the clamp gives at the edge (a texel at the border sharpened against its own value instead of an unspecified read)
needs a GPU and is not checked here.

Usage: python tests/fsr_rcas_clamp_test.py [--header PATH]
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

OP_EXT_INST, OP_LOAD, OP_COMPOSITE_CONSTRUCT, OP_IMAGE_FETCH = 12, 61, 80, 95
OP_IMAGE_QUERY_SIZE_LOD, OP_IMAGE_QUERY_SIZE = 103, 104
# GLSL.std.450 instructions: UMin 38, SMin 39, UMax 41, SMax 42, UClamp 44, SClamp 45
MIN, MAX, CLAMP = {38, 39}, {41, 42}, {44, 45}
# opcodes that carry a result type and a result id first (the ones this reads)
RESULT_OPS = set(range(79, 82)) | {OP_EXT_INST, OP_LOAD, OP_IMAGE_FETCH, 100, OP_IMAGE_QUERY_SIZE_LOD,
                                   OP_IMAGE_QUERY_SIZE} | set(range(124, 135)) | set(range(109, 115))


def words_of(header):
    text = header.read_text(encoding='utf-8')
    body = text[text.index('{') + 1:text.rindex('}')]
    return [int(w, 16) for w in body.replace('\n', ' ').split(',') if w.strip()]


def definitions(words):
    """id -> (opcode, operand words) for the instructions that define a result."""
    defs = {}
    i = 5
    while i < len(words):
        op, n = words[i] & 0xffff, words[i] >> 16
        a = words[i + 1:i + n]
        if op in RESULT_OPS and len(a) >= 2:
            defs[a[1]] = (op, a[2:])
        i += n
    return defs


def derives_from_size(defs, ident, seen=None):
    seen = set() if seen is None else seen
    if ident in seen or ident not in defs:
        return False
    seen.add(ident)
    op, operands = defs[ident]
    if op in (OP_IMAGE_QUERY_SIZE_LOD, OP_IMAGE_QUERY_SIZE):
        return True
    return any(derives_from_size(defs, w, seen) for w in operands)


def clamped(defs, ident):
    if ident not in defs:
        return False
    op, operands = defs[ident]
    if op == OP_EXT_INST:
        inst, args = operands[1], operands[2:]
        if inst in CLAMP:
            return derives_from_size(defs, args[2])
        if inst in MIN:
            return any(derives_from_size(defs, a) for a in args)
        if inst in MAX:
            return any(clamped(defs, a) for a in args)
    if op == OP_COMPOSITE_CONSTRUCT:
        return all(clamped(defs, a) for a in operands)
    return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--header', default=str(ROOT / 'runtime/fsr_rcas_spv.h'))
    args = parser.parse_args()
    words = words_of(Path(args.header))
    if words[0] != 0x07230203:
        print('not a SPIR-V module')
        return 1
    defs = definitions(words)
    fetches = [(ident, operands) for ident, (op, operands) in defs.items() if op == OP_IMAGE_FETCH]
    queries = [ident for ident, (op, _) in defs.items() if op in (OP_IMAGE_QUERY_SIZE_LOD, OP_IMAGE_QUERY_SIZE)]
    failures = 0
    if not fetches:
        print('FAIL the module fetches no texel')
        failures += 1
    if not queries:
        print('FAIL the module never queries the image size')
        failures += 1
    for ident, operands in fetches:
        coordinate = operands[1]
        if not clamped(defs, coordinate):
            print(f'FAIL OpImageFetch %{ident} takes coordinate %{coordinate}, which is not a clamp to the image size')
            failures += 1
    print(f'fsr_rcas: {len(fetches)} fetches, {len(queries)} size queries, {failures} failures')
    return 1 if failures else 0


if __name__ == '__main__':
    sys.exit(main())
