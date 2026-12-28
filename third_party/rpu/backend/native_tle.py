"""Lower a bounded subset of straight-line TLE TTIR to RPU-C.

The verified FlagTree MLIR binding supplies SSA edges, types and control flow.
Its Python operation wrapper does not expose non-string attributes. The
canonical text is used only to decode the few supported immediate attributes.
Unsupported operations/attributes fail before emitting executable code.
"""
from dataclasses import dataclass
import re
import struct
from pathlib import Path


@dataclass(frozen=True)
class Type:
    atom: str
    count: int

    @property
    def pointer(self):
        return self.atom.startswith('!tt.ptr<')

    @property
    def pointee(self):
        if not self.pointer:
            raise ValueError(f'expected pointer, got {self.atom}')
        return self.atom[8:-1]

    @property
    def cpp(self):
        return 'LogicalPointer' if self.pointer or self.atom == 'i64' else 'unsigned'

    @property
    def width(self):
        return {'i8': 1, 'i32': 4, 'i64': 8, 'f32': 4}[self.pointee]


def type_of(value):
    text = str(value.get_type())
    vector = re.fullmatch(r'tensor<([1-9][0-9]*)x(.+)>', text)
    count, atom = (int(vector[1]), vector[2]) if vector else (0, text)
    if count > 64 or not re.fullmatch(r'i1|i8|i32|i64|f32|!tt\.ptr<(?:i8|i32|i64|f32)>', atom):
        raise ValueError(f'unsupported type: {text}')
    return Type(atom, count)


def u32(number):
    return f'0x{number & 0xffffffff:08x}u'


def constant(item_type, immediate):
    if item_type.atom == 'f32':
        if immediate.startswith('0x'):
            return u32(int(immediate, 16))
        return u32(struct.unpack('<I', struct.pack('<f', float(immediate)))[0])
    if immediate in ('true', 'false'):
        return '1u' if immediate == 'true' else '0u'
    number = int(immediate, 10)
    if item_type.atom == 'i64':
        return '{' + u32(number) + ', ' + u32(number >> 32) + '}'
    return u32(number)


BINARY = {'addi': '+', 'subi': '-', 'muli': '*', 'andi': '&', 'ori': '|', 'xori': '^'}
COMPARE = {'eq': '==', 'ne': '!=', 'lt': '<', 'le': '<=', 'gt': '>', 'ge': '>='}
OP_LINE = re.compile(r'^ *(?:%\w+ = )?(\w+\.\w+)\b(.*)$')
ARITH_VALUE = re.compile(r'^ (dense<([^<>]+)>|[^: ]+) : ')
PREDICATE = re.compile(r'^ (eq|ne|[su](?:lt|le|gt|ge)), ')
RANGE = re.compile(r'^ \{end = (-?\d+) : i32, start = (-?\d+) : i32\} : ')
AXIS = re.compile(r'^ ([xyz]) : i32$')

PRELUDE = '''#include "spm_typed_memory.h"
#include "binary32_mul.h"

inline LogicalPointer sign_extend(unsigned bits) {
    return {bits, 0u - (bits >> 31)};
}

inline LogicalPointer wide_add(LogicalPointer a, LogicalPointer b) {
    unsigned lo = a.lo + b.lo;
    return {lo, a.hi + b.hi + (lo < a.lo)};
}

template <unsigned Bits>
inline LogicalPointer wide_shift(LogicalPointer value) {
    static_assert(Bits < 32);
    if constexpr (Bits == 0)
        return value;
    else
        return {value.lo << Bits, (value.hi << Bits) | (value.lo >> (32 - Bits))};
}

inline LogicalPointer wide_mul(LogicalPointer a, LogicalPointer b) {
    const unsigned ax = a.lo & 65535u, ay = a.lo >> 16;
    const unsigned bx = b.lo & 65535u, by = b.lo >> 16;
    const unsigned c = ax * bx, d = ay * bx + (c >> 16);
    const unsigned e = ax * by + (d & 65535u);
    return {(e << 16) | (c & 65535u),
            ay * by + (d >> 16) + (e >> 16) + a.lo * b.hi + a.hi * b.lo};
}

inline bool signed_less(unsigned a, unsigned b) {
    return (a ^ 0x80000000u) < (b ^ 0x80000000u);
}
'''


class Emitter:

    def __init__(self):
        self.names = {}
        self.vector_expressions = {}
        self.output = []
        self.constants = {}
        self.pointer_origins = {}
        self.loaded_pointer_fields = {}
        self.required_fields = set()
        self.signature = []
        self.scratch_words = 0

    def record_pointer_metadata(self, op, result, operands, attrs):
        """Trace unmasked pointer fields to their original tensor argument."""
        name, key = op.get_name(), result.id()
        result_type = type_of(result)
        keys = [operand.id() for operand in operands]
        if name == 'arith.constant' and result_type.atom in ('i32', 'i64') and not result_type.count:
            match = ARITH_VALUE.match(attrs)
            if match:
                self.constants[key] = int(match[1])
        if name in ('arith.addi', 'arith.muli', 'arith.extsi') and not result_type.count:
            if keys and all(k in self.constants for k in keys):
                lhs = self.constants[keys[0]]
                if name == 'arith.extsi':
                    lhs = lhs & 0xffffffff
                    self.constants[key] = lhs - (1 << 32) if lhs >= (1 << 31) else lhs
                else:
                    rhs = self.constants[keys[1]]
                    self.constants[key] = lhs + rhs if name == 'arith.addi' else lhs * rhs
        if name == 'tt.bitcast' and result_type.pointer and not result_type.count:
            if keys[0] in self.pointer_origins:
                self.pointer_origins[key] = self.pointer_origins[keys[0]]
        if name == 'tt.addptr' and not result_type.count:
            if keys[0] in self.pointer_origins and keys[1] in self.constants:
                arg, base = self.pointer_origins[keys[0]]
                index_type = type_of(operands[1]).atom
                bits = 64 if index_type == 'i64' else 32
                index = self.constants[keys[1]] & ((1 << bits) - 1)
                if index >= (1 << (bits - 1)):
                    index -= 1 << bits
                offset = base + index * result_type.width
                if 0 <= offset < 2**32 - 8:
                    self.pointer_origins[key] = (arg, offset)
        if name == 'tt.load' and result_type.atom == 'i64' and not result_type.count:
            if len(keys) == 1 and keys[0] in self.pointer_origins:
                self.loaded_pointer_fields[key] = self.pointer_origins[keys[0]]
        if name == 'tt.int_to_ptr':
            if keys[0] not in self.loaded_pointer_fields:
                raise ValueError('indirect pointer must come from an unmasked, fixed byte offset of a pointer argument')
            self.required_fields.add(self.loaded_pointer_fields[keys[0]])

    def metadata(self):
        return {
            'argument_types': self.signature, 'pointer_fields': [list(pair) for pair in sorted(self.required_fields)],
            'scratch_words': max(8, self.scratch_words)
        }

    def declare(self, result):
        t = type_of(result)
        v = 'v' + str(len(self.names))
        self.names[result.id()] = v
        arrays = f'[{t.count}]' if t.count else ''
        if t.count:
            if t.cpp != 'unsigned':
                raise ValueError('staged vector memory is limited to 32-bit values')
            self.output.append(f'    volatile unsigned* const {v} = &packet->scratch[{self.scratch_words}];')
            self.scratch_words += t.count
        else:
            self.output.append(f'    {t.cpp} {v}{arrays};')
        return t, v

    def operand(self, val, lane):
        if val.id() in self.vector_expressions:
            if not lane:
                raise ValueError("vector operand in scalar expression")
            return "(" + self.vector_expressions[val.id()] + ")"
        return self.names[val.id()] + ('[lane]' if lane and type_of(val).count else '')

    def op(self, op, attrs):
        kind = op.get_name()
        args = [op.get_operand(i) for i in range(op.get_num_operands())]
        results = [op.get_result(i) for i in range(op.get_num_results())]
        if op.get_num_regions() or len(results) > 1:
            raise ValueError('only straight-line, single-result operations are supported')
        if kind == 'tt.return':
            if args or results or attrs.strip():
                raise ValueError('unexpected return')
            return
        t = type_of(results[0]) if results else None
        if results:
            self.record_pointer_metadata(op, results[0], args, attrs)
        count = t.count if t else type_of(args[0]).count
        refs = [self.operand(arg, count) for arg in args]
        if t and t.count and kind != 'tt.load' and not (kind == 'arith.mulf'):
            self.vector_expressions[results[0].id()] = self.expression(kind, t, args, refs, attrs)
            return
        _, lhs = self.declare(results[0]) if results else (None, None)
        dst = lhs + ('[lane]' if count else '') if lhs else None
        if kind in ('tt.load', 'tt.store'):
            statements = self.access(kind, args, refs, dst, attrs)
        else:
            statements = [f'{dst} = {self.expression(kind, t, args, refs, attrs)};']
        if count:
            self.output.append(f'    for (unsigned lane = 0; lane < {count}u; ++lane) {{')
        indent = '        ' if count else '    '
        self.output.extend(indent + line for line in statements)
        if count:
            self.output.append('    }')

    def access(self, kind, args, refs, dst, attrs):
        if '{' in attrs or '[' in attrs:
            raise ValueError('unimplemented memory operands or policies')
        ptr = type_of(args[0])
        width = ptr.width
        isinstance_wide = width == 8
        target = [dst + '.lo', dst + '.hi'] if isinstance_wide and dst else [dst, 'ignored']
        if kind == 'tt.load':
            if not 1 <= len(args) <= 3:
                raise ValueError('unsupported tt.load arity')
            if ptr.count:
                default = refs[2] if len(args) == 3 else '0u'
                predicate = f'{refs[1]} && ' if len(args) >= 2 else ''
                return [
                    f'unsigned bits = {default};',
                    f'if ({predicate}!ddr_read<{width}>(memory, {refs[0]}, bits, ignored)) '
                    '{ packet->failed |= bit; return; }', f'{dst} = bits;'
                ]
            call = f'ddr_read<{width}>(memory, {refs[0]}, {target[0]}, {target[1]})'
            if len(args) >= 2:
                default = refs[2] if len(args) == 3 else ('LogicalPointer{0, 0}' if isinstance_wide else '0u')
                return [
                    f'if ({refs[1]}) {{', f'    if (!{call}) {{ packet->failed |= bit; return; }}',
                    f'}} else {{ {dst} = {default}; }}'
                ]
            return [f'if (!{call}) {{ packet->failed |= bit; return; }}']
        if not 2 <= len(args) <= 3:
            raise ValueError('unsupported tt.store arity')
        payload = refs[1] + '.lo, ' + refs[1] + '.hi' if isinstance_wide else refs[1]
        predicate = f'{refs[2]} && ' if len(args) == 3 else ''
        return [
            f'if ({predicate}!ddr_write<{width}>(memory, {refs[0]}, {payload})) '
            '{ packet->failed |= bit; return; }'
        ]

    def expression(self, kind, t, args, refs, attrs):
        if kind == 'arith.constant':
            match = ARITH_VALUE.match(attrs)
            if not match:
                raise ValueError(f'unsupported constant {attrs}')
            return constant(t, match[2] or match[1])
        if kind == 'tt.get_program_id':
            match = AXIS.match(attrs)
            if not match or match[1] != 'x':
                raise ValueError('only x program axis supported')
            return 'program'
        if kind == 'tt.make_range':
            match = RANGE.match(attrs)
            if not match or int(match[1]) - int(match[2]) != t.count:
                raise ValueError('unsupported make_range')
            return f'lane + {u32(int(match[2]))}'
        if kind in ('tt.bitcast', 'tt.int_to_ptr', 'tt.splat'):
            if type_of(args[0]).cpp != t.cpp:
                raise ValueError(f'unimplemented bit width conversion {kind}')
            return refs[0]
        if kind == 'tt.addptr':
            index = refs[1] if type_of(args[1]).atom == 'i64' else f'sign_extend({refs[1]})'
            return f'wide_add({refs[0]}, wide_shift<{t.width.bit_length() - 1}>({index}))'
        if kind == 'arith.extsi' and type_of(args[0]).atom == 'i32' and t.atom == 'i64':
            return f'sign_extend({refs[0]})'
        if kind == 'arith.mulf' and t.atom == 'f32':
            return f'binary32_mul({refs[0]}, {refs[1]})'
        if kind in ('arith.minsi', 'arith.maxsi') and t.atom == 'i32':
            first, last = (refs if kind.endswith('minsi') else refs[::-1])
            return f'signed_less({refs[0]}, {refs[1]}) ? {first} : {last}'
        if kind == 'arith.cmpi' and type_of(args[0]).atom == 'i32':
            match = PREDICATE.match(attrs)
            if not match:
                raise ValueError(f'unimplemented comparison {attrs}')
            predicate = match[1]
            a, b = refs
            if predicate[0] == 's':
                a, b = f'({a} ^ 0x80000000u)', f'({b} ^ 0x80000000u)'
            return f'{a} {COMPARE[predicate[-2:]]} {b}'
        if kind.startswith('arith.') and kind[6:] in BINARY:
            opname = kind[6:]
            if t.atom == 'i32' or (t.atom == 'i1' and opname in ('andi', 'ori', 'xori')):
                return f'{refs[0]} {BINARY[opname]} {refs[1]}'
            if t.atom == 'i64' and opname in ('addi', 'muli'):
                call = 'wide_add' if opname == 'addi' else 'wide_mul'
                return f'{call}({refs[0]}, {refs[1]})'
        raise ValueError(f'unimplemented op {kind} result {t}')

    def lower(self, module):
        entry = module.get_entry_func_name()
        if not re.fullmatch(r'[A-Za-z_]\w*', entry):
            raise ValueError('invalid external kernel name')
        fun = module.get_function(entry)
        args = [fun.args(i) for i in range(fun.get_num_args())]
        arg_types = [type_of(arg) for arg in args]
        self.signature = [t.atom for t in arg_types]
        for idx, arg in enumerate(args):
            if arg_types[idx].pointer:
                self.pointer_origins[arg.id()] = (idx, 0)
        if not args or any(t.count for t in arg_types):
            raise ValueError('unsupported TTIR function signature')
        ops = []
        module.walk(ops.append)
        funcs = [op for op in ops if op.get_name() == 'tt.func']
        if len(funcs) != 1 or funcs[0].get_region(0).size() != 1:
            raise ValueError('expected one single-block kernel')
        actual = [op for op in ops if op.get_name() not in ('tt.func', 'builtin.module')]
        text = [
            m.groups() for line in module.str_nodebug().splitlines() if (m := OP_LINE.match(line)) and m[1] != 'tt.func'
        ]
        if [kind for kind, _ in text] != [op.get_name() for op in actual]:
            raise ValueError('canonical MLIR printer mismatch')
        self.output.extend([
            PRELUDE, 'struct LaunchPacket {', '    unsigned table_count, completed, failed, reserved;',
            f'    LogicalPointer args[{len(args)}];', '    unsigned scratch[SCRATCH_WORDS];', '};', ''
        ])
        self.output.extend([
            f'__rprog__ void {entry}(LaunchPacket* packet, unsigned supplied_pid) {{',
            '    if (static_cast<unsigned>(threadId) != 0) return;',
            '    unsigned program = supplied_pid;',
            '    if (program >= 32u) return;',
            '    unsigned bit = 1u << program;',
            '    auto* table = reinterpret_cast<Mapping*>(packet + 1);',
            '    const DeviceMemory memory{table, packet->table_count, reinterpret_cast<volatile unsigned*>(packet)};',
            '    unsigned ignored;',
        ])
        for idx, arg in enumerate(args):
            t = type_of(arg)
            v = 'arg' + str(idx)
            self.names[arg.id()] = v
            suffix = '' if t.cpp == 'LogicalPointer' else '.lo'
            self.output.append(f'    const {t.cpp} {v} = packet->args[{idx}]{suffix};')
        for op, (_, attrs) in zip(actual, text):
            self.op(op, attrs)
        self.output.extend(['    packet->completed |= bit;', '}', ''])
        output = '\n'.join(self.output)
        output = output.replace('SCRATCH_WORDS', str(max(8, self.scratch_words)))
        return output


def lower(module, metadata):
    emitter = Emitter()
    source = emitter.lower(module)
    device = Path(__file__).with_name("native_tle_device")
    for header in ("spm_typed_memory.h", "binary32_mul.h"):
        source = source.replace(f'#include "{header}"', (device / header).read_text(encoding="utf-8"))
    metadata["rpu_native_tle"] = emitter.metadata()
    return source
