// Execute profile manifests using the public Rhino Launch Runtime API.
#include "rhino_launch_buffer.h"
#include "rhino_launch_queue.h"
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace rhino_lkn;
namespace fs = std::filesystem;

namespace {
void check(uint32_t code, const char *operation) {
  if (code)
    throw std::runtime_error(std::string(operation) +
                             " failed: " + std::to_string(code));
}
struct Argument {
  std::string kind, input, output;
  unsigned reg = 0, stride = 1;
  size_t bytes = 0;
  uint32_t value = 0;
  std::vector<std::unique_ptr<DeviceSPM_t>> spm;
  std::unique_ptr<HostDDR_t> ddr;
};
struct Test {
  std::string ref, kernel;
  unsigned cores = 1;
  std::vector<uint16_t> grid{1, 1, 1};
  std::vector<Argument> arguments;
};
std::string per_core(std::string name, unsigned core) {
  const auto pos = name.find("{core}");
  if (pos != std::string::npos)
    name.replace(pos, 6, std::to_string(core));
  return name;
}
fs::path resolve(const fs::path &base, const std::string &name) {
  fs::path p(name);
  return p.is_absolute() ? p : base / p;
}
std::vector<uint32_t> read_input(const fs::path &path, size_t bytes) {
  std::vector<uint32_t> data((bytes + 3) / 4, 0);
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  if (!in || in.tellg() != static_cast<std::streamoff>(bytes))
    throw std::runtime_error("Input size mismatch: " +
                             path.filename().string());
  in.seekg(0);
  if (!in.read(reinterpret_cast<char *>(data.data()), bytes))
    throw std::runtime_error("Input read failed");
  return data;
}
// The host SPM mapping requires aligned 32-bit accesses.
void spm_write(void *destination, const std::vector<uint32_t> &data) {
  auto *p = static_cast<volatile uint32_t *>(destination);
  for (size_t i = 0; i < data.size(); ++i)
    p[i] = data[i];
}
void spm_save(const fs::path &path, const void *source, size_t bytes) {
  std::vector<uint32_t> data(bytes / 4);
  const auto *p = static_cast<const volatile uint32_t *>(source);
  for (size_t i = 0; i < data.size(); ++i)
    data[i] = p[i];
  if (!path.parent_path().empty())
    fs::create_directories(path.parent_path());
  std::ofstream out(path, std::ios::binary);
  if (!out.write(reinterpret_cast<const char *>(data.data()), bytes))
    throw std::runtime_error("Output write failed");
}
Test read_test(const fs::path &path) {
  Test t;
  std::ifstream input(path);
  if (!input)
    throw std::runtime_error("Test configuration could not be opened");
  std::string line;
  while (std::getline(input, line)) {
    std::istringstream s(line);
    std::string key;
    if (!(s >> key) || key[0] == '#')
      continue;
    if (key == "ref")
      s >> std::quoted(t.ref);
    else if (key == "kernel")
      s >> std::quoted(t.kernel);
    else if (key == "cores")
      s >> t.cores;
    else if (key == "grid") {
      unsigned x, y, z;
      if (!(s >> x >> y >> z) || !x || !y || !z || x > 65535 || y > 65535 ||
          z > 65535)
        throw std::runtime_error("Grid dimensions must be 1..65535");
      t.grid = {static_cast<uint16_t>(x), static_cast<uint16_t>(y),
                static_cast<uint16_t>(z)};
    } else if (key == "spm" || key == "ddr") {
      Argument a;
      a.kind = key;
      s >> a.reg >> a.stride >> a.bytes >> std::quoted(a.input) >>
          std::quoted(a.output);
      if (!a.bytes || a.bytes % 4 ||
          (a.stride != 1 && a.stride != 16 && a.stride != 32 &&
           a.stride != 256))
        throw std::runtime_error("Buffer size or address unit is invalid");
      if (key == "ddr" && a.output != "-")
        throw std::runtime_error(
            "DDR output requires a matching readback configuration");
      t.arguments.push_back(std::move(a));
    } else if (key == "u16" || key == "u32") {
      Argument a;
      a.kind = key;
      uint64_t value = 0;
      if (!(s >> a.reg >> value))
        throw std::runtime_error("Incomplete scalar argument");
      if (value > (key == "u16" ? 65535ULL : 4294967295ULL))
        throw std::runtime_error("Scalar value is out of range");
      a.value = static_cast<uint32_t>(value);
      t.arguments.push_back(std::move(a));
    } else
      throw std::runtime_error("Unknown configuration field: " + key);
    if (s.fail())
      throw std::runtime_error("Incomplete configuration field: " + key);
    std::string extra;
    if (s >> extra)
      throw std::runtime_error("Unexpected configuration value: " + key);
  }
  if (t.ref.empty() || t.kernel.empty() || t.arguments.empty() || t.cores < 1 ||
      t.cores > 8)
    throw std::runtime_error(
        "REF, kernel, arguments and 1..8 cores must be specified");
  uint64_t occupied = 0;
  for (const auto &a : t.arguments) {
    const unsigned width = a.kind == "u16" ? 1 : 2;
    if (a.reg >= 64 || a.reg + width > 64)
      throw std::runtime_error("Argument register exceeds the launch ABI");
    if (width == 2 && a.reg % 2)
      throw std::runtime_error(
          "Paired argument registers must start at an even index");
    const uint64_t mask = ((uint64_t{1} << width) - 1) << a.reg;
    if (occupied & mask)
      throw std::runtime_error("Argument registers overlap");
    occupied |= mask;
  }
  for (const auto &a : t.arguments)
    if ((a.kind == "spm") && a.output != "-" && t.cores > 1 &&
        a.output.find("{core}") == std::string::npos)
      throw std::runtime_error("Per-core output names must contain {core}");
  return t;
}
MemStride stride(unsigned bytes) {
  return bytes == 256  ? kStride256B
         : bytes == 32 ? kStride32B
         : bytes == 16 ? kStride16B
                       : kStride1B;
}
} // namespace

int main(int argc, char **argv) {
  try {
    if (argc != 3) {
      std::cerr << "Usage: profile_runner test.launch result.json\n";
      return 2;
    }
    const fs::path config = fs::absolute(argv[1]);
    const fs::path base = config.parent_path();
    auto test = read_test(config);
    // Reject output aliases before creating a kernel or opening output files.
    std::set<fs::path> inputs{fs::weakly_canonical(config),
                              fs::weakly_canonical(resolve(base, test.ref))};
    for (const auto &a : test.arguments)
      if (a.input != "-" && !a.input.empty())
        for (unsigned core = 0; core < test.cores; ++core)
          inputs.insert(
              fs::weakly_canonical(resolve(base, per_core(a.input, core))));
    std::set<fs::path> outputs{fs::weakly_canonical(argv[2])};
    if (inputs.count(*outputs.begin()))
      throw std::runtime_error("Result path aliases a manifest or input");
    for (const auto &a : test.arguments)
      if (a.output != "-" && !a.output.empty())
        for (unsigned core = 0; core < test.cores; ++core) {
          const auto path =
              fs::weakly_canonical(resolve(base, per_core(a.output, core)));
          if (inputs.count(path) || !outputs.insert(path).second)
            throw std::runtime_error(
                "Output paths must be distinct from inputs and each other");
        }
    fs::remove(fs::path(argv[2]));
    Program_t program;
    check(program.create_with_binary_file(resolve(base, test.ref).string(),
                                          test.kernel.c_str()),
          "Load REF");
    auto kernel = program.create_kernel();
    check(kernel.reset_regs(), "Reset parameters");
    for (auto &a : test.arguments) {
      if (a.kind == "u16")
        check(kernel.set_regs(a.reg, static_cast<uint16_t>(a.value)),
              "Set scalar");
      else if (a.kind == "u32")
        check(kernel.set_regs(a.reg, a.value), "Set scalar");
      else if (a.kind == "ddr") {
        a.ddr = std::make_unique<HostDDR_t>(a.bytes, read_write,
                                            stride(a.stride), 4096);
        if (a.input == "-")
          std::memset(a.ddr->get_cpu_ptr(), 0, a.bytes);
        else {
          auto data = read_input(resolve(base, a.input), a.bytes);
          std::memcpy(a.ddr->get_cpu_ptr(), data.data(), a.bytes);
        }
        check(a.ddr->flush(), "Make DDR input visible");
        check(kernel.set_reg(a.reg, *a.ddr), "Bind DDR");
      } else {
        // Preserve 256-byte alignment between consecutive SPM allocations.
        const size_t allocation_bytes = (a.bytes + 255) / 256 * 256;
        for (unsigned core = 0; core < test.cores; ++core) {
          a.spm.push_back(std::make_unique<LocalSPM_t>(
              allocation_bytes, read_write, stride(a.stride), 256, core));
          auto &buffer = *a.spm.back();
          if (!buffer.get_cpu_ptr())
            throw std::runtime_error("SPM mapping is unavailable");
          const uint64_t expected = a.spm.front()->get_rpu_addr();
          if (buffer.get_rpu_addr() != expected)
            throw std::runtime_error("SPM offsets differ between cores");
          auto data =
              a.input == "-"
                  ? std::vector<uint32_t>(a.bytes / 4, 0)
                  : read_input(resolve(base, per_core(a.input, core)), a.bytes);
          spm_write(buffer.get_cpu_ptr(), data);
        }
        check(kernel.set_reg(a.reg, *a.spm.front()), "Bind SPM");
      }
    }
    __sync_synchronize();
    std::vector<uint8_t> cores;
    for (unsigned i = 0; i < test.cores; ++i)
      cores.push_back(static_cast<uint8_t>(i));
    {
      // Configure the full physical core range; cores selects this kernel's
      // participating cores independently, as in launch_kernel_runner.
      Queue_t queue(8);
      queue.set_broadcast_mode(true);
      check(queue.add_kernel(kernel, test.grid, cores), "Prepare launch");
      check(queue.build_batch(), "Build batch");
      check(queue.enqueu_batch(true), "Execute kernel");
    }
    __sync_synchronize();
    for (auto &a : test.arguments)
      if ((a.kind == "spm") && a.output != "-")
        for (unsigned core = 0; core < test.cores; ++core)
          spm_save(resolve(base, per_core(a.output, core)),
                   a.spm[core]->get_cpu_ptr(), a.bytes);
    std::ofstream result(argv[2]);
    result << "{\"completed\":true,\"cores\":" << test.cores << ",\"grid\":["
           << test.grid[0] << "," << test.grid[1] << "," << test.grid[2]
           << "]}\n";
    if (!result)
      throw std::runtime_error("Result write failed");
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "profile_runner: " << error.what() << '\n';
    return 1;
  }
}
