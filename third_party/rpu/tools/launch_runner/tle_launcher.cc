#include <rhino_launch_buffer.h>
#include <rhino_launch_kernel.h>
#include <rhino_launch_program.h>
#include <rhino_launch_queue.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>

namespace {
using namespace rhino_lkn;
constexpr unsigned packet_address = 32 * 1024;
constexpr unsigned max_packet = 256 * 1024;
std::mutex launch_mutex;

void check(int rc, const char *stage) {
  if (rc)
    throw std::runtime_error(std::string(stage) + ": " + std::to_string(rc));
}

void launch(const char *code, const char *entry, const char *upload_ref,
            const char *download_ref, const void *input, void *output,
            unsigned bytes, unsigned pid) {
  if (!code || !entry || !upload_ref || !download_ref || !input || !output ||
      !bytes || bytes > max_packet || bytes % 32 || pid >= 32 ||
      std::getenv("LKN_SKIP"))
    throw std::invalid_argument("invalid native TLE launch");
  const std::lock_guard<std::mutex> lock(launch_mutex);
  HostDDR_t source(bytes, read_write, kStride256B, 1024);
  HostDDR_t dest(bytes, read_write, kStride256B, 1024);
  for (auto *ddr : {&source, &dest}) {
    int dma_fd = -1;
    check(ddr->get_dma_buf_fd(&dma_fd), "obtain genuine DDR allocation");
    if (dma_fd < 0 || !ddr->get_cpu_ptr() || !ddr->get_rpu_addr())
      throw std::runtime_error("invalid managed DDR allocation");
  }
  std::memcpy(source.get_cpu_ptr(), input, bytes);
  std::memset(dest.get_cpu_ptr(), 0, bytes);
  check(source.end_cpu_access(0, bytes), "release input DDR");
  check(dest.end_cpu_access(0, bytes), "release output DDR");
  Program_t upload_program, compute_program, download_program;
  check(
      upload_program.create_with_binary_file(upload_ref, "tle_transfer_packet"),
      "load TLE upload REF");
  check(compute_program.create_with_binary_file(code, entry),
        "load TLE compute REF");
  check(download_program.create_with_binary_file(download_ref,
                                                 "tle_transfer_packet"),
        "load TLE download REF");
  auto upload = upload_program.create_kernel();
  auto compute = compute_program.create_kernel();
  auto download = download_program.create_kernel();
  check(upload.set_regs(0, source, 0), "bind input DDR");
  check(upload.set_regs(2, uint32_t{bytes}), "bind upload byte count");
  check(compute.set_regs(0, uint32_t{packet_address}),
        "bind core-local packet");
  check(compute.set_regs(2, uint32_t{pid}), "bind logical program id");
  check(download.set_regs(0, dest, 0), "bind output DDR");
  check(download.set_regs(2, uint32_t{bytes}), "bind download byte count");

  Queue_t queue(1);
  check(queue.add_kernel(upload, {1, 1, 1}, {0}), "queue TLE upload");
  queue.add_barrier();
  check(queue.add_kernel(compute, {1, 1, 1}, {0}), "queue TLE computation");
  queue.add_barrier();
  check(queue.add_kernel(download, {1, 1, 1}, {0}), "queue TLE download");
  check(queue.build_batch(), "build TLE launch batch");
  check(queue.enqueue_batch(true), "execute TLE launch batch");
  check(dest.begin_cpu_access(0, bytes), "acquire output DDR");
  std::memcpy(output, dest.get_cpu_ptr(), bytes);
}
} // namespace

extern "C" int rpu_tle_launch_packet(const char *code, const char *entry,
                                     const char *upload_ref,
                                     const char *download_ref,
                                     const void *input, void *output,
                                     unsigned bytes, unsigned pid, char *error,
                                     size_t error_size) noexcept {
  try {
    launch(code, entry, upload_ref, download_ref, input, output, bytes, pid);
    return 0;
  } catch (const std::exception &exc) {
    std::snprintf(error, error_size, "%s", exc.what());
  } catch (...) {
    std::snprintf(error, error_size, "unknown native RPU launcher exception");
  }
  return 1;
}
