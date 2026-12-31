"""Draft of while, helper functions, break and continue on top of the current clike syntax.

Threads 0 to 3 normalize rows of source. Thread 4 multiplies a by b.
After both finish, the two results are added.
"""
import triton.language as tl
from triton.clike_backends.qualcomm.hexagon_cdsp import language as tlec
from triton.experimental.clike import clike


@tlec.struct
class RowStats:
    energy: tl.float32
    skipped: tl.int32


@clike(vendor="qualcomm", target="hexagon_cdsp")
def row_energy(source_ptr, m, N, TILE: tl.constexpr):
    energy = 0.0
    for start in tl.range(0, N, TILE):
        offs = start + tl.arange(0, TILE)
        x = tlec.to_vector(tl.load(source_ptr + m * N + offs))
        energy += tlec.call("sum_f32", x, dtype=tl.float32)
    return energy


@clike(vendor="qualcomm", target="hexagon_cdsp")
def apply_row(source_ptr, weight_ptr, bias_ptr, result_ptr, stats_ptr,
              m, N, epsilon, TILE: tl.constexpr):
    zero = tlec.call("Q6_V_vzero", dtype=tlec.vector)
    square_sum = tl.load(stats_ptr + m)
    inverse = 1.0 / tlec.call("sqrtf", square_sum / N + epsilon, dtype=tl.float32)
    inv = tlec.call("Q6_V_vsplat_R", tlec.bitcast(inverse, tl.int32), dtype=tlec.vector)

    for start in tl.range(0, N, 4 * TILE):
        x = tlec.array(tlec.vector, 4)
        w = tlec.array(tlec.vector, 4)
        b = tlec.array(tlec.vector, 4)

        for j in tl.static_range(4):
            offs = start + j * TILE + tl.arange(0, TILE)
            x[j] = tlec.to_vector(tl.load(source_ptr + m * N + offs))
            w[j] = tlec.to_vector(tl.load(weight_ptr + offs))
            b[j] = tlec.to_vector(tl.load(bias_ptr + offs))

        for j in tl.static_range(4):
            n_qf = tlec.call("Q6_Vqf32_vmpy_VsfVsf", x[j], inv, dtype=tlec.vector)
            w_qf = tlec.call("Q6_Vqf32_vadd_VsfVsf", w[j], zero, dtype=tlec.vector)
            s_qf = tlec.call("Q6_Vqf32_vmpy_Vqf32Vqf32", n_qf, w_qf, dtype=tlec.vector)
            r_qf = tlec.call("Q6_Vqf32_vadd_Vqf32Vsf", s_qf, b[j], dtype=tlec.vector)
            x[j] = tlec.call("Q6_Vsf_equals_Vqf32", r_qf, dtype=tlec.vector)

        for j in tl.static_range(4):
            offs = start + j * TILE + tl.arange(0, TILE)
            tl.store(result_ptr + m * N + offs, tlec.from_vector(x[j], tl.float32, TILE))


# Threads 0 to 3 each own every fourth row.
@clike(vendor="qualcomm", target="hexagon_cdsp")
def process_rows(group, source_ptr, stats_ptr, weight_ptr, bias_ptr, result_ptr, skip_ptr,
                 M, N, epsilon, TILE: tl.constexpr):
    with tlec.scope(group) as tid:
        m = tid
        while m < M:
            stats = tlec.var(RowStats, init=0)
            stats.energy = row_energy(source_ptr, m, N, TILE)
            if stats.energy == 0.0:
                stats.skipped = 1
                tl.store(skip_ptr + m, 1.0)
                m += group.count
                continue

            apply_row(source_ptr, weight_ptr, bias_ptr, result_ptr, stats_ptr,
                      m, N, epsilon, TILE)
            stats.skipped = 0
            tl.store(skip_ptr + m, 0.0)

            if m + group.count >= M:
                break
            m += group.count

    tlec.join(group)


# Thread 4 computes mm = a @ b.
@clike(vendor="qualcomm", target="hexagon_cdsp")
def matmul(group, a_ptr, b_ptr, mm_ptr, M, K, N):
    with tlec.scope(group) as tid:
        for i in tl.range(0, M):
            for j in tl.range(0, N):
                acc = 0.0
                for k in tl.range(0, K):
                    acc += tl.load(a_ptr + i * K + k) * tl.load(b_ptr + k * N + j)
                tl.store(mm_ptr + i * N + j, acc)

    tlec.join(group)


@clike(vendor="qualcomm", target="hexagon_cdsp")
def add_results(norm_ptr, mm_ptr, out_ptr, M, N, TILE: tl.constexpr):
    for start in tl.range(0, M * N, TILE):
        offs = start + tl.arange(0, TILE)
        a = tlec.to_vector(tl.load(norm_ptr + offs))
        b = tlec.to_vector(tl.load(mm_ptr + offs))
        s = tlec.call("Q6_Vsf_equals_Vqf32",
                      tlec.call("Q6_Vqf32_vadd_VsfVsf", a, b, dtype=tlec.vector),
                      dtype=tlec.vector)
        tl.store(out_ptr + offs, tlec.from_vector(s, tl.float32, TILE))


@clike(vendor="qualcomm", target="hexagon_cdsp")
def syntax(source_ptr, stats_ptr, weight_ptr, bias_ptr, result_ptr, skip_ptr,
           a_ptr, b_ptr, mm_ptr, out_ptr, M, K, N, epsilon, TILE: tl.constexpr):
    workers = tlec.threads()
    vec = workers[0:4]
    mm = workers[4]

    process_rows(vec, source_ptr, stats_ptr, weight_ptr, bias_ptr, result_ptr, skip_ptr,
                 M, N, epsilon, TILE)
    matmul(mm, a_ptr, b_ptr, mm_ptr, M, K, N)
    add_results(result_ptr, mm_ptr, out_ptr, M, N, TILE)
