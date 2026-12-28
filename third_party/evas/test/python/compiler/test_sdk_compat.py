# Copyright 2025-     FlagOS Contributors
# SPDX-License-Identifier: MIT
"""SDK command and executable host checks for the automatic adapter."""
import shutil
import subprocess
import ctypes
import importlib
import sys
from types import ModuleType, SimpleNamespace

import pytest
from triton.backends.evas import compiler
from evas_test_support import BACKEND_ROOT
from evas_test_support.buffer_runtime import Runtime, Tensor

SDK_CPP = r"""
MCU void kernel(int64_t* out, int64_t output_bias, const int32_t* input,
                int64_t input_bias, int32_t gx, int32_t gy, int32_t gz) {
  int32_t step = 16;
  int32_t cores = 4;
  size_t core = EvamindId();
  size_t cluster = ClusterId();
  FENCE_ALL();
  for (int32_t pid = (int32_t) cluster * cores + (int32_t) core;
       pid < ((gx * gy) * gz); pid += step) {
    record(out, output_bias, input, input_bias, pid,
           pid % gx, (pid / gx) % gy, pid / (gx * gy), gx, gy, gz);
  }
  FENCE_ALL();
}
"""


def metadata(local=False):
    value = dict(name='probe')
    if local:
        value.update(local_access=dict(abi=True, supported=True, element_bytes=[8, 0, 4, 0]),
                     buffer_access=dict(supported=True, roles=['w', 'none', 'r', 'none']))
    return value


@pytest.mark.parametrize('local', [False, True])
def test_current_sdk_command_uses_only_existing_pipeline_options(monkeypatch, local):
    monkeypatch.setattr(compiler, 'sdk_compiler_paths', lambda: ('fc-opt', 'fc-translate'))
    monkeypatch.setattr(compiler, 'get_cache_manager', lambda _: SimpleNamespace(cache_dir='/tmp/incbin'))
    command = compiler.fc_opt_command('input.mlir', 'out.mlir', {'hash': 'a' * 64, **metadata(local)})
    assert 'auto-dual-die=' not in command[1]
    assert 'local-shards=' not in command[1]
    assert '--evofc-flagtree-evas-codegen-pipeline=' in command[1]


def test_adapt_sdk_cpp_always_partitions_the_sdk_schedule():
    source = compiler.adapt_sdk_cpp(SDK_CPP, metadata())
    assert '__evas_auto_total' in source
    assert 'DieId() == 0' in source
    assert 'kernel_block(out, output_bias, input, input_bias, gx, gy, gz);' in source


@pytest.mark.parametrize('source', [
    SDK_CPP.replace('step = 16', 'step = 32'),
    SDK_CPP.replace('cluster * cores', 'DieId() * 16 + cluster * cores'),
    SDK_CPP.replace('((gx * gy) * gz)', '(gx * gy)'),
    SDK_CPP.replace('FENCE_ALL();', 'consume(input);', 1),
    SDK_CPP.replace(
        '  FENCE_ALL();', '  int64_t descriptor[3] = {-1, 0, 0}; descriptor[0] = (int64_t) input + (int64_t) 0 * 4;\n'
        '  consume(descriptor);', 1),
    SDK_CPP.replace('int32_t gx', 'int64_t gx'),
    SDK_CPP.replace('int32_t step', 'int32_t __evas_auto_step'),
    SDK_CPP.replace('for (int32_t pid', 'for (int64_t pid'),
    SDK_CPP.replace('FENCE_ALL();', 'step = 32;', 1),
    SDK_CPP.replace('FENCE_ALL();', 'if (DieId()) return;', 1),
    SDK_CPP.replace('FENCE_ALL();', 'gx = 1;', 1),
    SDK_CPP.replace('  FENCE_ALL();\n}',
                    '  for (int32_t extra = cluster * cores + core; extra < ((gx * gy) * gz); extra += step) {}\n}'),
])
def test_unknown_sdk_scheduler_is_rejected(source):
    with pytest.raises(RuntimeError, match='SDK'):
        compiler.adapt_sdk_cpp(source, metadata())


@pytest.mark.parametrize('use', [
    'consume(root);',
    'int64_t value = *input;',
    'int64_t value = root[gx];',
    'int64_t value = extract(root[0]);',
    'root[4] = 0;',
    'int64_t *alias = root;',
    'subview_rank_1_unverified(root, view, 0, 4);',
])
def test_hoisted_descriptor_consumers_require_known_pure_forms(use):
    prefix = ('  int64_t root[4] = {-1, 0, 0, -1}; '
              'int64_t view[4] = {-1, -1, -1, -1}; '
              'root[0] = (int64_t) input + 0; root[3] = 12;\n  ' + use)
    source = SDK_CPP.replace('  FENCE_ALL();', prefix, 1)
    with pytest.raises(RuntimeError, match='SDK.*(?:pointer|descriptor)'):
        compiler.adapt_sdk_cpp(source, metadata())


def test_impure_subview_helper_is_not_hoisted():
    impure_helper = ('MCU ALWAYS_INLINE void subview_rank_1_impure(int64_t* arg_1, int64_t* arg_2, size_t arg_3) {\n'
                     '  arg_2[0] = *(int64_t*) arg_1[0];\n'
                     '  return;\n'
                     '}\n')
    prefix = ('  int64_t root[3] = {-1, 0, 0}; root[0] = (int64_t) input + 0;\n'
              '  int64_t view[3] = {-1, -1, -1}; subview_rank_1_impure(root, view, 0);\n')
    source = impure_helper + SDK_CPP.replace('  FENCE_ALL();', prefix, 1)
    with pytest.raises(RuntimeError, match='SDK descriptor use outside'):
        compiler.adapt_sdk_cpp(source, metadata())


def test_hoists_descriptor_arithmetic_and_pure_subview_helpers():
    helper = (
        'MCU ALWAYS_INLINE void subview_rank_1_dyn_0_0(int64_t* arg_1, int64_t* arg_2, size_t arg_3, int64_t arg_4) {\n'
        '  int64_t v5 = 2;\n'
        '  arg_2[0] = arg_1[0];\n'
        '  arg_2[2] = arg_1[2] + arg_3;\n'
        '  arg_2[1] = arg_1[1] + arg_3 * arg_4;\n'
        '  return;\n'
        '}\n')
    prefix = ('  size_t v0 = 0; size_t v1 = 1; size_t v4 = 4; int64_t step_b = 4;\n'
              '  size_t extent = (size_t) input_bias + v4;\n'
              '  int64_t root[4] = {-1, 0, 0, -1}; root[0] = (int64_t) input + (int64_t) v0 * step_b; '
              'root[3] = (int64_t) ((extent > v0 ? extent : v0) + v1);\n'
              '  int64_t scaled[4] = {-1, 0, 0, -1};\n'
              '  int64_t base = root[0]; int64_t off = root[1];\n'
              '  scaled[0] = (base + off) + 0;\n'
              '  scaled[3] = (int64_t) (extent / v4);\n'
              '  int64_t view[4] = {-1, -1, -1, -1}; subview_rank_1_dyn_0_0(scaled, view, v0, step_b);\n')
    source = helper + SDK_CPP.replace('  FENCE_ALL();', prefix, 1)
    adapted = compiler.adapt_sdk_cpp(source, metadata())
    loop_pos = adapted.index('for (int32_t pid = __evas_auto_begin')
    assert adapted.index('subview_rank_1_dyn_0_0(scaled, view, v0, step_b);') > loop_pos
    assert adapted.index('scaled[3] = (int64_t) (extent / v4);') > loop_pos
    assert adapted.index('root[3] = (int64_t) ((extent > v0 ? extent : v0) + v1);') > loop_pos


def test_hoists_parenthesized_subview_args_and_size_t_descriptor_scalars():
    helper = (
        'MCU ALWAYS_INLINE void subview_rank_1_dyn_0_0(int64_t* arg_1, int64_t* arg_2, size_t arg_3, int64_t arg_4) {\n'
        '  arg_2[0] = arg_1[0];\n'
        '  arg_2[1] = arg_1[1] + (int64_t) arg_3 * arg_4;\n'
        '  return;\n'
        '}\n')
    prefix = ('  size_t v0 = 0; size_t v4 = 4; int64_t step_b = 4;\n'
              '  int64_t root[4] = {-1, 0, 0, -1}; root[0] = (int64_t) input + 0;\n'
              '  size_t derived_off = (size_t) root[1] + v4;\n'
              '  int64_t view[4] = {-1, -1, -1, -1};\n'
              '  subview_rank_1_dyn_0_0(root, view, (size_t) (derived_off < v4 ? derived_off : v4), (step_b + 0));\n')
    source = helper + SDK_CPP.replace('  FENCE_ALL();', prefix, 1)
    adapted = compiler.adapt_sdk_cpp(source, metadata())
    loop_pos = adapted.index('for (int32_t pid = __evas_auto_begin')
    assert adapted.index('size_t derived_off = (size_t) root[1] + v4;') > loop_pos
    assert adapted.index(
        'subview_rank_1_dyn_0_0(root, view, (size_t) (derived_off < v4 ? derived_off : v4), (step_b + 0));') > loop_pos


def test_local_cpp_requires_metadata_matching_the_sdk_signature():
    for sizes in ([4], [8, 0, 0, 0], [0, 0, 4, 0], [8, 0, 4, True]):
        options = metadata(True)
        options['local_access']['element_bytes'] = sizes
        with pytest.raises(RuntimeError, match='local|pointer'):
            compiler.adapt_sdk_cpp(SDK_CPP, options)


def compile_and_run(tmp_path, source):
    cxx = shutil.which('c++')
    if cxx is None:
        pytest.skip('host C++ compiler required')
    (tmp_path / 'hpe.h').write_text('')
    path = tmp_path / 'probe.cc'
    path.write_text(source)
    executable = tmp_path / 'probe'
    subprocess.run([
        cxx, '-std=c++17', '-O2', '-Wall', '-Werror', '-fsanitize=undefined', '-fno-sanitize-recover=all', '-I',
        str(tmp_path),
        str(path), '-o',
        str(executable)
    ], check=True)
    subprocess.run([str(executable)], check=True)


@pytest.mark.parametrize('local', [False, True])
@pytest.mark.parametrize('hoisted', [False, True, 'view'])
def test_generated_cpp_partitions_3d_grids_and_addresses_local_windows(tmp_path, local, hoisted):
    source = SDK_CPP
    if hoisted:
        descriptor = '  int64_t descriptor[3] = {-1, 0, 0}; descriptor[0] = (int64_t) input + (int64_t) 0 * 4;'
        if hoisted == 'view':
            descriptor = """  int64_t root[4] = {-1, 0, 0, -1}; root[0] = (int64_t) input + (int64_t) 0 * 4; root[3] = 12;
  int64_t descriptor[3] = {-1, 0, 0};
  int64_t base = root[0];
  int64_t offset = root[1];
  descriptor[0] = (base + offset) + 0;"""
        source = source.replace('  FENCE_ALL();', descriptor, 1)
        source = source.replace(
            'record(out, output_bias, input, input_bias,',
            'record(out, output_bias, reinterpret_cast<const int32_t *>(descriptor[0]), input_bias,')
    adapted = compiler.adapt_sdk_cpp(source, metadata(local))
    header = r"""
#include <stdint.h>
#include <stddef.h>
#include <vector>
#include <array>
#include <initializer_list>
#include <stdlib.h>
#define __device__
#define __global__
#define FENCE_ALL() ((void)0)
static int die = 0, cluster = 0, core = 0;
static int DieId() { return die; }
static size_t ClusterId() { return cluster; }
static size_t EvamindId() { return core; }
static std::vector<int> seen, owner;
static void record(int64_t *out, int64_t output_bias, const int32_t *input, int64_t input_bias,
                   int pid, int x, int y, int z, int gx, int gy, int gz) {
  if (x < 0 || x >= gx || y < 0 || y >= gy || z < 0 || z >= gz || x + gx * (y + gy * z) != pid) abort();
  seen.at(pid) += 1;
  owner.at(pid) = die;
  uintptr_t source = reinterpret_cast<uintptr_t>(input) + (uintptr_t(input_bias) + uintptr_t(pid) * 2) * sizeof(int32_t);
  uintptr_t target = reinterpret_cast<uintptr_t>(out) + (uintptr_t(output_bias) + uintptr_t(pid)) * sizeof(int64_t);
  *reinterpret_cast<int64_t *>(target) = int64_t(*reinterpret_cast<const int32_t *>(source)) * 1000 + pid;
}
"""
    main = r"""
int main() {
  for (std::array<int, 3> grid : {std::array<int,3>{0,2,3}, {1,1,1}, {3,1,1}, {17,1,1}, {33,1,1}, {3,5,7}, {7,2,3}}) {
    const int count = grid[0] * grid[1] * grid[2], split = count / 2 + count % 2;
    for (int64_t bias : BIASES) {
      seen.assign(count, 0); owner.assign(count, -1);
      std::vector<int64_t> out0((LOCAL ? split : count) + 2, -999), out1(count - split + 2, -999);
      std::vector<int32_t> in0(2 * (LOCAL ? split : count) + 2, -999), in1(2 * (count - split) + 2, -999);
      for (int pid = 0; pid < count; ++pid) {
        if (!LOCAL || pid < split) in0.at(1 + 2 * pid) = pid + 7;
        else in1.at(1 + 2 * (pid - split)) = pid + 7;
      }
      for (die = 0; die < 2; ++die)
        for (cluster = 0; cluster < 4; ++cluster)
          for (core = 0; core < 4; ++core) {
            CALL;
          }
      for (int pid = 0; pid < count; ++pid) {
        const int64_t value = (!LOCAL || pid < split) ? out0.at(1 + pid) : out1.at(1 + pid - split);
        if (seen.at(pid) != 1 || owner.at(pid) != (pid < split ? 0 : 1) || value != (pid + 7) * 1000 + pid) return 1;
      }
      if (out0.front() != -999 || out0.back() != -999 || out1.front() != -999 || out1.back() != -999) return 2;
      for (int i = 0; i < int(in0.size()); ++i) if (i % 2 == 0 && in0.at(i) != -999) return 3;
      for (int i = 0; i < int(in1.size()); ++i) if (i % 2 == 0 && in1.at(i) != -999) return 4;
    }
  }
}
"""
    if local:
        call = ('probe(out0.data()+1, bias, in0.data()+1, bias, '
                'out1.data()+1, bias, bias+split, '
                'in1.data()+1, bias, bias+2*split, grid[0], grid[1], grid[2])')
        biases = '{int64_t(0), int64_t(-5), int64_t(1) << 40}'
    else:
        call = 'probe(out0.data()+1, bias, in0.data()+1, bias, grid[0], grid[1], grid[2])'
        biases = '{int64_t(0)}'
    main = main.replace('LOCAL', 'true' if local else 'false').replace('BIASES', biases).replace('CALL', call)
    compile_and_run(tmp_path, header + adapted + main)


@pytest.fixture(scope='module')
def planned_kernel(tmp_path_factory):
    path = tmp_path_factory.mktemp('planned-kernel')
    (path / 'hpe.h').write_text('')
    source = r'''
MCU void kernel(float* x, float* y, int32_t gx, int32_t gy, int32_t gz) {
  int32_t step = 16;
  int32_t cores = 4;
  size_t core = EvamindId();
  size_t cluster = ClusterId();
  for (int32_t pid = (int32_t) cluster * cores + (int32_t) core;
       pid < ((gx * gy) * gz); pid += step) {
    for (int lane = 0; lane < 4; ++lane) {
      int offset = (pid * 4 + lane) * 2;
      auto source = reinterpret_cast<const float *>(reinterpret_cast<uintptr_t>(x) + uintptr_t(offset) * sizeof(float));
      auto destination = reinterpret_cast<float *>(reinterpret_cast<uintptr_t>(y) + uintptr_t(offset) * sizeof(float));
      *destination = *source + 100;
    }
  }
}
'''
    options = dict(name='planned', buffer_access=dict(supported=True, roles=['r', 'w']),
                   local_access=dict(supported=True, abi=True, element_bytes=[4, 4]))
    packed = compiler.adapt_sdk_cpp(source, options)
    prelude = r'''
#include <stdint.h>
#include <stddef.h>
#define __device__
#define __global__
static int die, cluster, core;
static int DieId() { return die; }
static size_t ClusterId() { return cluster; }
static size_t EvamindId() { return core; }
'''
    launch = r'''
extern "C" void run(float *x0, float *y0, float *x1, int64_t xo0, int64_t xo1,
                   float *y1, int64_t yo0, int64_t yo1) {
  for (die = 0; die < 2; ++die)
    for (cluster = 0; cluster < 4; ++cluster)
      for (core = 0; core < 4; ++core)
        planned(x0, y0, x1, xo0, xo1, y1, yo0, yo1, 2, 1, 1);
}
'''
    cpp, binary = path / 'planned.cc', path / 'planned.so'
    cpp.write_text(prelude + packed + launch)
    subprocess.run([
        shutil.which('c++'), '-std=c++17', '-shared', '-fPIC', '-O2', '-Wall', '-Werror', '-fsanitize=undefined',
        '-fno-sanitize-recover=all', '-I',
        str(path),
        str(cpp), '-o',
        str(binary)
    ], check=True)
    library = ctypes.CDLL(str(binary))
    function = library.run
    function.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p,
        ctypes.c_int64, ctypes.c_int64
    ]
    function.restype = None
    return function


@pytest.fixture
def planner(monkeypatch):
    package_name = '_evas_cpp_compat_planner'
    package = ModuleType(package_name)
    package.__path__ = [str(BACKEND_ROOT)]
    monkeypatch.setitem(sys.modules, package_name, package)
    modules = {
        name: importlib.import_module(package_name + '.' + name)
        for name in ('buffer_bridge', 'local_shards', 'readonly_data')
    }
    runtime = Runtime(modules['buffer_bridge'])
    monkeypatch.setattr(Tensor, 'runtime', runtime)
    monkeypatch.setitem(sys.modules, 'torch', runtime.torch)
    yield SimpleNamespace(runtime=runtime, **modules)
    assert not runtime.pending
    assert not modules['local_shards']._quarantined and not modules['buffer_bridge']._quarantined
    for name in list(sys.modules):
        if name.startswith(package_name + '.'):
            sys.modules.pop(name)


@pytest.mark.parametrize('placement', ['split', 'opposite', 'alias'])
def test_generated_wrapper_uses_production_planner_bindings_and_exact_writeback(planner, planned_kernel, placement):
    if placement == 'alias':
        root = Tensor(range(16), split=0)
        source, out = root[::2], root[1::2]
    else:
        source = Tensor(range(16), **({'split': 0} if placement == 'split' else {'die': 1}))
        out = Tensor([-1] * 16, **({'split': 0} if placement == 'split' else {'die': 0}))
    graph = dict(
        supported=True, abi=True, element_bytes=[4, 4], nodes=[
            dict(op='tt.make_range', start=0, end=4, shape=[4], bits=32),
            dict(op='pid', axis=0, shape=[], bits=32),
            dict(op='const', value=4, shape=[], bits=32),
            dict(op='arith.muli', args=[1, 2], shape=[], bits=32),
            dict(op='arith.addi', args=[0, 3], shape=[4], bits=32),
            dict(op='const', value=2, shape=[], bits=32),
            dict(op='arith.muli', args=[4, 5], shape=[4], bits=32),
        ], accesses=[
            dict(argument=0, offset=6, mask=-1, write=False, contexts=[]),
            dict(argument=1, offset=6, mask=-1, write=True, contexts=[])
        ])
    plan = planner.local_shards.LocalBufferPlan({1: '*fp32', 3: '*fp32'}, [source, out],
                                                dict(supported=True, roles=['r', 'w']), graph, (2, 1, 1),
                                                runtime=planner.runtime)
    assert plan.local_report['mode'] == 'local'
    with plan:
        arguments = [value.data_ptr() if hasattr(value, 'data_ptr') else value for value in plan.bindings]
        planned_kernel(*arguments)
    if placement == 'alias':
        assert root.logical() == [i if i % 2 == 0 else i - 1 + 100 for i in range(16)]
    else:
        assert out.logical() == [i + 100 if i % 2 == 0 else -1 for i in range(16)]
    assert not plan.local_temporaries


def test_sdk_async_transfers_complete_before_consumers_and_storage_reuse(tmp_path):
    source = r'''
MCU void kernel(int32_t *input, int32_t *output, int32_t gx, int32_t gy, int32_t gz) {
  int32_t step = 16;
  int32_t cores = 4;
  size_t core = EvamindId();
  size_t cluster = ClusterId();
  for (int32_t pid = (int32_t) cluster * cores + (int32_t) core;
       pid < ((gx * gy) * gz); pid += step) {
    static int32_t scratch = -999;
    constant_fill<TE, 1>(0, &scratch);
    scratch += *input;
    line_copy<TE, 1>(&scratch, output);
    scratch = -123;
  }
}
'''
    adapted = compiler.adapt_sdk_cpp(source, {'name': 'ordered'})
    prelude = r'''
#include <stdint.h>
#include <stddef.h>
#include <functional>
#include <vector>
#define __device__
#define __global__
static int DieId() { return 0; }
static size_t ClusterId() { return 0; }
static size_t EvamindId() { return 0; }
enum {TE};
static std::vector<std::function<void()>> pending;
static void FENCE_ALL() {
  for (auto &operation : pending) operation();
  pending.clear();
}
template<int Engine, int Width> void constant_fill(int32_t value, int32_t *dest) {
  pending.push_back([=] { *dest = value; });
}
template<int Engine, int Width> void line_copy(int32_t *source, int32_t *dest) {
  pending.push_back([=] { *dest = *source; });
}
'''
    main = r'''
int main() {
  for (int32_t value : {5, -3, 0, 16777217}) {
    int32_t storage[3] = {-991, -1, -991};
    ordered(&value, storage+1, 1, 1, 1);
    FENCE_ALL();
    if (storage[0] != -991 || storage[1] != value || storage[2] != -991) return 1;
  }
}
'''
    compile_and_run(tmp_path, prelude + adapted + main)


@pytest.mark.parametrize('target_die', [0, 1])
@pytest.mark.parametrize('local', [False, True])
def test_single_die_cluster_num_runs_full_grid_on_either_die(tmp_path, target_die, local):
    source = r'''
MCU void kernel(int64_t *out, int64_t output_bias, const int32_t *input, int64_t input_bias,
                int32_t gx, int32_t gy, int32_t gz) {
  int32_t step = 16;
  int32_t cores = 4;
  size_t core = EvamindId();
  size_t cluster = ClusterId();
  for (int32_t pid = (int32_t) cluster * cores + (int32_t) core;
       pid < ((gx * gy) * gz); pid += step) {
    int32_t x = pid % gx;
    int32_t y = (pid / gx) % gy;
    int32_t z = pid / (gx * gy);
    record(out, output_bias, input, input_bias, pid, x, y, z, gx, gy, gz);
  }
}
'''
    adapted = compiler.adapt_sdk_cpp(source, metadata(local))
    header = f"""
#define __EVAS_HOST_CLUSTER_NUM 4
#include <stdint.h>
#include <stddef.h>
#include <vector>
#include <array>
#include <initializer_list>
#include <stdlib.h>
#define __device__
#define __global__
#define FENCE_ALL() ((void)0)
static int die = {target_die}, cluster = 0, core = 0;
static int DieId() {{ return die; }}
static size_t ClusterId() {{ return cluster; }}
static size_t EvamindId() {{ return core; }}
static std::vector<int> seen, owner;
static void record(int64_t *out, int64_t output_bias, const int32_t *input, int64_t input_bias,
                   int pid, int x, int y, int z, int gx, int gy, int gz) {{
  if (x < 0 || x >= gx || y < 0 || y >= gy || z < 0 || z >= gz || x + gx * (y + gy * z) != pid) abort();
  seen.at(pid) += 1;
  owner.at(pid) = die;
  uintptr_t source = reinterpret_cast<uintptr_t>(input) + (uintptr_t(input_bias) + uintptr_t(pid) * 2) * sizeof(int32_t);
  uintptr_t target = reinterpret_cast<uintptr_t>(out) + (uintptr_t(output_bias) + uintptr_t(pid)) * sizeof(int64_t);
  *reinterpret_cast<int64_t *>(target) = int64_t(*reinterpret_cast<const int32_t *>(source)) * 1000 + pid;
}}
"""
    call = ('probe(out.data()+1, int64_t(0), in.data()+1, int64_t(0), '
            'out.data()+1, int64_t(0), int64_t(0), '
            'in.data()+1, int64_t(0), int64_t(0), grid[0], grid[1], grid[2])'
            if local else 'probe(out.data()+1, int64_t(0), in.data()+1, int64_t(0), grid[0], grid[1], grid[2])')
    main = f"""
int main() {{
  for (std::array<int, 3> grid : {{std::array<int,3>{{0,2,3}}, {{1,1,1}}, {{3,1,1}}, {{17,1,1}}, {{33,1,1}}, {{3,5,7}}, {{7,2,3}}}}) {{
    const int count = grid[0] * grid[1] * grid[2];
    seen.assign(count, 0);
    owner.assign(count, -1);
    std::vector<int64_t> out(count + 2, -999);
    std::vector<int32_t> in(2 * count + 2, -999);
    for (int pid = 0; pid < count; ++pid)
      in.at(1 + 2 * pid) = pid + 7;
    die = {target_die};
    for (cluster = 0; cluster < 4; ++cluster)
      for (core = 0; core < 4; ++core)
        {call};
    for (int pid = 0; pid < count; ++pid) {{
      if (seen.at(pid) != 1 || owner.at(pid) != {target_die} || out.at(1 + pid) != (pid + 7) * 1000 + pid)
        return 1;
    }}
    if (out.front() != -999 || out.back() != -999)
      return 2;
  }}
  return 0;
}}
"""
    compile_and_run(tmp_path, header + adapted + main)
