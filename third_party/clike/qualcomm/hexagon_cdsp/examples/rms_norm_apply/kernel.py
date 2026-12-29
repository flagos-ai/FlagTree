"""C-like version of ftt::hexagon::norm_apply_row (see cpp/norm_hvx.h)."""
import triton.language as tl
from triton.clike_backends.qualcomm.hexagon_cdsp import language as tlec
from triton.experimental.clike import clike


@clike(vendor="qualcomm", target="hexagon_cdsp", codegen="cpp")
def rms_norm_apply(source_ptr, stats_ptr, weight_ptr, bias_ptr, result_ptr,
                   M, N, epsilon, TILE: tl.constexpr):
    workers = tlec.threads()
    vec = workers[0:4]

    with tlec.scope(vec) as tid:
        for m in tl.range(M * tid // 4, M * (tid + 1) // 4):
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

    tlec.join(vec)
