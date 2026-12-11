// CLI for the SPM pointer ABI; profile DDR/packed ABIs use their profile
// launcher.
// --cores selects physical cores; --grid is the block grid on EACH core.
// Compiler metadata binds the ELF and required grid before kernel staging and
// dispatch.

#include "rhino_launch_buffer.h"
#include "rhino_launch_kernel.h"
#include "rhino_launch_program.h"
#include "rhino_launch_queue.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <regex>
#include <sstream>
#include <string>
#include <vector>

#if defined(__aarch64__)
static inline void flush_cache_range(void *addr, size_t size) {
  if (size == 0)
    return;
  constexpr size_t CACHE_LINE = 64;
  uintptr_t start = (uintptr_t)addr & ~(CACHE_LINE - 1);
  uintptr_t end = ((uintptr_t)addr + size + CACHE_LINE - 1) & ~(CACHE_LINE - 1);
  for (uintptr_t p = start; p < end; p += CACHE_LINE)
    __asm__ volatile("dc civac, %0" : : "r"(p) : "memory");
  __asm__ volatile("dsb ish" ::: "memory");
}
#else
static inline void flush_cache_range(void *, size_t) {}
#endif

using namespace rhino_lkn;

namespace {

constexpr int kMaxCores = 8;
constexpr int kMaxWarps = 8;
constexpr int kMaxGrid = 65535;
constexpr size_t kSpmBankSize = 256;

struct ArgSpec {
  bool is_out = false;
  size_t size_bytes = 0;
  std::string path;
};

struct Options {
  int n_cores = 1;
  int core_base = 0;
  int grid[3] = {1, 1, 1};
  bool grid_given = false;
  std::string metadata_path;
};

bool parse_size(const std::string &s, size_t &out) {
  if (s.empty() || s[0] == '-')
    return false;
  errno = 0;
  char *end = nullptr;
  unsigned long long v = std::strtoull(s.c_str(), &end, 10);
  if (errno != 0 || *end != '\0' || v == 0 || v > (1ull << 31))
    return false;
  out = static_cast<size_t>(v);
  return true;
}

ArgSpec parse_arg(const std::string &spec) {
  ArgSpec a;
  size_t p1 = spec.find(':');
  size_t p2 = spec.find(':', p1 + 1);
  if (p1 == std::string::npos || p2 == std::string::npos) {
    std::cerr << "bad arg_spec: " << spec << " (expected role:size:path)"
              << std::endl;
    std::exit(2);
  }
  std::string role = spec.substr(0, p1);
  if (!parse_size(spec.substr(p1 + 1, p2 - p1 - 1), a.size_bytes)) {
    std::cerr << "bad size in arg_spec: " << spec << std::endl;
    std::exit(2);
  }
  a.path = spec.substr(p2 + 1);
  if (role == "in") {
    a.is_out = false;
  } else if (role == "out") {
    a.is_out = true;
  } else {
    std::cerr << "bad role '" << role << "' (expect in/out)" << std::endl;
    std::exit(2);
  }
  return a;
}

bool parse_int(const std::string &s, int hi, int &out) {
  if (s.empty())
    return false;
  errno = 0;
  char *end = nullptr;
  long v = std::strtol(s.c_str(), &end, 10);
  if (errno != 0 || *end != '\0' || v < 0 || v > hi)
    return false;
  out = static_cast<int>(v);
  return true;
}

bool parse_grid(const std::string &s, int (&grid)[3]) {
  int axis = 0;
  size_t pos = 0;
  grid[0] = grid[1] = grid[2] = 1;
  while (axis < 3) {
    size_t comma = s.find(',', pos);
    const std::string tok = s.substr(
        pos, comma == std::string::npos ? std::string::npos : comma - pos);
    if (!parse_int(tok, kMaxGrid, grid[axis]) || grid[axis] < 1)
      return false;
    ++axis;
    if (comma == std::string::npos)
      return true; // trailing axes stay 1
    pos = comma + 1;
  }
  return false; // more than three components
}

std::string expand_core(const std::string &path, int core) {
  size_t p = path.find("%d");
  if (p == std::string::npos)
    return path;
  return path.substr(0, p) + std::to_string(core) + path.substr(p + 2);
}

std::vector<uint8_t> read_file(const std::string &path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) {
    std::cerr << "read_file: cannot open " << path << std::endl;
    std::exit(3);
  }
  return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)),
                              std::istreambuf_iterator<char>());
}

void write_file(const std::string &path, const void *data, size_t size) {
  std::ofstream f(path, std::ios::binary);
  if (!f) {
    std::cerr << "write_file: cannot open " << path << std::endl;
    std::exit(3);
  }
  f.write(reinterpret_cast<const char *>(data), size);
  f.close();
  if (!f) {
    std::cerr << "write_file: failed to write " << path << std::endl;
    std::exit(3);
  }
}

size_t round_up(size_t v, size_t a) { return ((v + a - 1) / a) * a; }

void spm_copy(void *dst, const void *src, size_t bytes) {
  volatile uint32_t *d32 = static_cast<volatile uint32_t *>(dst);
  const volatile uint32_t *s32 = static_cast<const volatile uint32_t *>(src);
  size_t words = bytes / 4;
  for (size_t i = 0; i < words; ++i)
    d32[i] = s32[i];
  volatile uint8_t *d8 = static_cast<volatile uint8_t *>(dst);
  const volatile uint8_t *s8 = static_cast<const volatile uint8_t *>(src);
  for (size_t i = words * 4; i < bytes; ++i)
    d8[i] = s8[i];
}

void spm_zero(void *dst, size_t bytes) {
  volatile uint32_t *d32 = static_cast<volatile uint32_t *>(dst);
  size_t words = bytes / 4;
  for (size_t i = 0; i < words; ++i)
    d32[i] = 0;
  volatile uint8_t *d8 = static_cast<volatile uint8_t *>(dst);
  for (size_t i = words * 4; i < bytes; ++i)
    d8[i] = 0;
}

// Metadata is emitted by FlagTree, not a general configuration language.
// Read only the three scalar/array fields this runner consumes; reject missing
// or duplicated fields rather than accepting an ambiguous launch contract.
bool metadata_field(const std::string &text, const char *key,
                    const char *value_pattern, std::string &value) {
  const std::regex field(std::string(R"re([{,]\s*")re") + key +
                         R"re("\s*:\s*()re" + value_pattern +
                         R"re()\s*(?=[,}]))re");
  bool found = false;
  for (std::sregex_iterator it(text.begin(), text.end(), field), end; it != end;
       ++it) {
    // Trace metadata may contain nested keys with the same name. Only the
    // root object's fields form the launch contract.
    int depth = 0;
    bool quoted = false, escaped = false;
    for (size_t p = 0; p <= static_cast<size_t>(it->position()); ++p) {
      const char ch = text[p];
      if (quoted) {
        if (escaped)
          escaped = false;
        else if (ch == '\\')
          escaped = true;
        else if (ch == '"')
          quoted = false;
      } else {
        if (ch == '"')
          quoted = true;
        else if (ch == '{' || ch == '[')
          ++depth;
        else if (ch == '}' || ch == ']')
          --depth;
      }
    }
    if (depth != 1)
      continue;
    if (found)
      return false;
    value = (*it)[1].str();
    found = true;
  }
  return found;
}

bool validate_metadata(Options &opt, const std::string &elf,
                       const std::string &kernel) {
  std::ifstream input(opt.metadata_path);
  if (!input) {
    std::cerr << "compiler metadata required: " << opt.metadata_path
              << std::endl;
    return false;
  }
  const std::string text((std::istreambuf_iterator<char>(input)), {});
  std::string name, grid, digest, abi, cores;
  if (!metadata_field(text, "name", R"re("[A-Za-z_][A-Za-z_0-9]*")re", name) ||
      !metadata_field(text, "rpu_launch_grid", R"re(\[[0-9, \t\r\n]+\])re",
                      grid) ||
      !metadata_field(text, "rpu_launch_elf_fnv1a64", R"re("[0-9a-f]{16}")re",
                      digest) ||
      !metadata_field(text, "rpu_launch_abi", R"re("[a-z_]+")re", abi) ||
      !metadata_field(text, "rpu_launch_cores", R"re([0-9]+)re", cores)) {
    std::cerr << "invalid compiler metadata: require name, rpu_launch_grid and "
                 "rpu_launch_elf_fnv1a64, rpu_launch_abi and rpu_launch_cores"
              << std::endl;
    return false;
  }
  if (abi != "\"spm\"") {
    std::cerr << "this runner supports only the SPM pointer ABI; "
                 "use the profile launcher for packed DDR/scratch arguments"
              << std::endl;
    return false;
  }
  int required_cores = 0;
  if (!parse_int(cores, kMaxCores, required_cores) ||
      (required_cores && opt.n_cores != required_cores)) {
    std::cerr << "--cores differs from compiled rpu_launch_cores" << std::endl;
    return false;
  }
  if (name.substr(1, name.size() - 2) != kernel) {
    std::cerr << "metadata kernel name differs from launch name" << std::endl;
    return false;
  }
  grid = grid.substr(1, grid.size() - 2);
  grid.erase(std::remove_if(grid.begin(), grid.end(),
                            [](unsigned char c) { return std::isspace(c); }),
             grid.end());
  int required[3];
  if (std::count(grid.begin(), grid.end(), ',') != 2 ||
      !parse_grid(grid, required)) {
    std::cerr << "invalid metadata launch grid" << std::endl;
    return false;
  }
  for (int axis = 0; axis < 3; ++axis) {
    if (opt.grid_given && opt.grid[axis] != required[axis]) {
      std::cerr << "--grid differs from compiled rpu_launch_grid" << std::endl;
      return false;
    }
    opt.grid[axis] = required[axis];
  }
  uint64_t hash = 14695981039346656037ull;
  for (uint8_t byte : read_file(elf)) {
    hash ^= byte;
    hash *= 1099511628211ull;
  }
  std::ostringstream actual;
  actual << std::hex << std::setfill('0') << std::setw(16) << hash;
  if (actual.str() != digest.substr(1, 16)) {
    std::cerr << "ELF differs from compiler metadata (launch checksum)"
              << std::endl;
    return false;
  }
  return true;
}

void usage(const char *argv0) {
  std::cerr
      << "Usage: " << argv0
      << " [options] <elf> <kernel_name> <arg_spec> [<arg_spec> ...]\n"
      << "  arg_spec: in:<size_bytes>:<input.bin>\n"
      << "         |  out:<size_bytes>:<output.bin>\n"
      << "  options:\n"
      << "    --cores <N>       dispatch on N cores (default 1)\n"
      << "    --core-base <B>   first core id (default 0)\n"
      << "    --grid X[,Y[,Z]]  blocks per core; must match compiler metadata\n"
      << "    --metadata FILE  compiler metadata (default <elf>.json)\n"
      << "    -h, --help        print this usage\n"
      << "  One block runs on one warp and a core has 8 of them, so --grid is\n"
      << "  the intra-core parallelism knob; blocks past 8 queue up. It only\n"
      << "  helps a kernel that slices by blockIdx -- one that ignores the\n"
      << "  block id would just redo the same work in every block.\n"
      << "  Whenever a core other than 0 is used, a \"%d\" in an arg path\n"
      << "  expands to the core id so each core reads its own slice. An\n"
      << "  input path without \"%d\" is replicated to every core; with\n"
      << "  --cores > 1 an output path without \"%d\" is rejected,\n"
      << "  because the cores would overwrite one another." << std::endl;
}

} // namespace

int main(int argc, char *argv[]) {
  Options opt;
  std::vector<std::string> positional;

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto need_value = [&](const char *name) -> std::string {
      if (i + 1 >= argc) {
        std::cerr << name << " requires a value" << std::endl;
        std::exit(2);
      }
      return argv[++i];
    };
    if (a == "-h" || a == "--help") {
      usage(argv[0]);
      return 0;
    } else if (a == "--cores") {
      if (!parse_int(need_value("--cores"), kMaxCores, opt.n_cores)) {
        std::cerr << "bad --cores value" << std::endl;
        return 2;
      }
    } else if (a == "--core-base") {
      if (!parse_int(need_value("--core-base"), kMaxCores - 1, opt.core_base)) {
        std::cerr << "bad --core-base value" << std::endl;
        return 2;
      }
    } else if (a == "--metadata") {
      opt.metadata_path = need_value("--metadata");
    } else if (a == "--grid") {
      if (!parse_grid(need_value("--grid"), opt.grid)) {
        std::cerr << "bad --grid value (expect X[,Y[,Z]] with each in 1.."
                  << kMaxGrid << ")" << std::endl;
        return 2;
      }
      opt.grid_given = true;
    } else if (a.rfind("--", 0) == 0) {
      std::cerr << "unknown option: " << a << std::endl;
      return 2;
    } else {
      positional.push_back(a);
    }
  }

  if (positional.size() < 3) {
    usage(argv[0]);
    return 1;
  }
  if (opt.n_cores < 1 || opt.core_base < 0 ||
      opt.core_base + opt.n_cores > kMaxCores) {
    std::cerr << "cores [" << opt.core_base << ", "
              << opt.core_base + opt.n_cores << ") is outside [0, " << kMaxCores
              << ")" << std::endl;
    return 2;
  }

  const std::string elf_path = positional[0];
  const std::string kernel_name = positional[1];

  if (opt.metadata_path.empty())
    opt.metadata_path = elf_path + ".json";
  if (!validate_metadata(opt, elf_path, kernel_name))
    return 2;

  std::vector<ArgSpec> args;
  for (size_t i = 2; i < positional.size(); ++i)
    args.push_back(parse_arg(positional[i]));
  if (args.empty()) {
    std::cerr << "no args" << std::endl;
    return 2;
  }

  const int n_cores = opt.n_cores;
  const bool multi_core = n_cores > 1;
  const bool direct_spm = multi_core || opt.core_base != 0;
  if (multi_core) {
    for (const ArgSpec &a : args) {
      if (a.is_out && a.path.find("%d") == std::string::npos) {
        std::cerr << "output '" << a.path << "' needs a \"%d\" with --cores > 1"
                  << std::endl;
        return 2;
      }
    }
  }

  std::cerr << "[runner] start" << std::endl;
  if (direct_spm)
    std::cerr << "[runner] cores [" << opt.core_base << ", "
              << opt.core_base + n_cores << ") staging=direct" << std::endl;
  std::unique_ptr<Program_t> prog;
  std::unique_ptr<Kernel_t> kernel_ptr;
  if (std::getenv("LK_USE_RPUBIN")) {
#if RHINO_LAUNCH_HAS_DEV_PROGRAM_API
    auto instr_bytes = read_file(elf_path); // here elf_path actually = rpubin
    std::cerr << "[runner] direct ctor with " << instr_bytes.size()
              << " bytes of raw instr" << std::endl;
    kernel_ptr = std::make_unique<Kernel_t>(
        reinterpret_cast<const char *>(instr_bytes.data()), instr_bytes.size(),
        kernel_name.c_str());
#else
    std::cerr << "LK_USE_RPUBIN requires a development runtime" << std::endl;
    return 2;
#endif
  } else {
    prog = std::make_unique<Program_t>();
    if (prog->create_with_binary_file(elf_path, kernel_name.c_str()) != 0) {
      std::cerr << "Failed to load ELF " << elf_path
                << " kernel=" << kernel_name << std::endl;
      return 4;
    }
    kernel_ptr = std::make_unique<Kernel_t>(*prog, kernel_name.c_str());
  }
  Kernel_t &kernel = *kernel_ptr;
  kernel.reset_regs();

  std::vector<std::vector<std::unique_ptr<LocalSPM_t>>> spms(n_cores);
  std::vector<std::vector<std::unique_ptr<HostDDR_t>>> ddrs(n_cores);
  std::vector<size_t> allocs(args.size());

  for (int c = 0; c < n_cores; ++c) {
    const int core = opt.core_base + c;
    for (size_t i = 0; i < args.size(); ++i) {
      if (c == 0) {
        allocs[i] = round_up(args[i].size_bytes, kSpmBankSize);
        if (allocs[i] < kSpmBankSize)
          allocs[i] = kSpmBankSize;
      }
      const size_t alloc = allocs[i];

      auto spm = std::make_unique<LocalSPM_t>(alloc, read_write, kStride32B,
                                              /*align=*/2, /*core_id=*/core);
      if (direct_spm && !spm->get_cpu_ptr()) {
        std::cerr << "LocalSPM cpu_ptr nullptr for core " << core << " arg "
                  << i << std::endl;
        return 6;
      }
      if (c > 0) {
        if (spm->get_rpu_addr() != spms[0][i]->get_rpu_addr()) {
          std::cerr << "SPM offset for arg " << i << " differs on core " << core
                    << std::endl;
          return 9;
        }
        for (int d = 0; d < c; ++d) {
          if (spm->get_cpu_ptr() == spms[d][i]->get_cpu_ptr()) {
            std::cerr << "SPM mapping for arg " << i << " aliases cores "
                      << opt.core_base + d << " and " << core << std::endl;
            return 9;
          }
        }
      }
      spms[c].push_back(std::move(spm));
      LocalSPM_t &spm_ref = *spms[c][i];

      if (direct_spm) {
        void *dst = spm_ref.get_cpu_ptr();
        spm_zero(dst, alloc);
        if (!args[i].is_out) {
          auto bytes = read_file(expand_core(args[i].path, core));
          if (bytes.size() < args[i].size_bytes) {
            std::cerr << "input " << args[i].path << " short" << std::endl;
            return 5;
          }
          spm_copy(dst, bytes.data(), args[i].size_bytes);
        }
        flush_cache_range(dst, alloc);
      } else {
        auto ddr = std::make_unique<HostDDR_t>(alloc, read_write, kStride256B,
                                               /*align=*/4096);
        if (!ddr->get_cpu_ptr()) {
          std::cerr << "HostDDR cpu_ptr nullptr for arg " << i << std::endl;
          return 6;
        }
        std::memset(ddr->get_cpu_ptr(), 0, alloc);
        if (!args[i].is_out) {
          auto bytes = read_file(args[i].path);
          if (bytes.size() < args[i].size_bytes) {
            std::cerr << "input " << args[i].path << " short" << std::endl;
            return 5;
          }
          std::memcpy(ddr->get_cpu_ptr(), bytes.data(), args[i].size_bytes);
        }
        ddr->flush();
        if (CopyToDevice(spm_ref, *ddr) != 0) {
          std::cerr << "CopyToDevice failed for arg " << i << std::endl;
          return 7;
        }
        ddrs[c].push_back(std::move(ddr));
      }

      if (c != 0)
        continue;
      uint32_t addr = static_cast<uint32_t>(spm_ref.get_rpu_addr());
      uint32_t lo =
          kernel.set_regs(2 * i, static_cast<uint16_t>(addr & 0xFFFF));
      uint32_t hi =
          kernel.set_regs(2 * i + 1, static_cast<uint16_t>(addr >> 16));
      std::cerr << "[runner]   arg " << i
                << " role=" << (args[i].is_out ? "out" : "in ")
                << " size=" << args[i].size_bytes << " alloc=" << alloc
                << " rpu_addr=0x" << std::hex << addr << " set_regs("
                << std::dec << (2 * i) << ",lo=0x" << std::hex
                << (addr & 0xFFFF) << ")/(" << std::dec << (2 * i + 1)
                << ",hi=0x" << std::hex << (addr >> 16) << ") rc=" << std::dec
                << lo << "/" << hi << std::endl;
      if (lo != 0 || hi != 0)
        return 7;
    }
  }

#if RHINO_LAUNCH_HAS_DEV_PROGRAM_API
  std::cerr << "[runner] kernel_info ----" << std::endl;
  kernel.print_kernel_info();
  std::cerr << "------------------------" << std::endl;
#endif
  std::cerr << "[runner] launching" << std::endl;
  Queue_t queue(8);
  if (const char *wn = std::getenv("LK_WARP_NUM")) {
    int warps = 0;
    if (!parse_int(wn, kMaxWarps, warps) || warps < 1) {
      std::cerr << "bad LK_WARP_NUM value '" << wn << "' (expect 1.."
                << kMaxWarps << ")" << std::endl;
      return 2;
    }
#if RHINO_LAUNCH_HAS_DEV_PROGRAM_API
    queue.set_warp_num(static_cast<uint8_t>(warps));
#else
    std::cerr << "LK_WARP_NUM requires a development runtime" << std::endl;
    return 2;
#endif
  }
  if (multi_core)
    queue.set_broadcast_mode(true);

  std::vector<uint8_t> core_ids;
  for (int c = 0; c < n_cores; ++c)
    core_ids.push_back(static_cast<uint8_t>(opt.core_base + c));

  if (opt.grid_given)
    std::cerr << "[runner] grid " << opt.grid[0] << "," << opt.grid[1] << ","
              << opt.grid[2] << std::endl;

  const std::vector<uint16_t> block_dims = {static_cast<uint16_t>(opt.grid[0]),
                                            static_cast<uint16_t>(opt.grid[1]),
                                            static_cast<uint16_t>(opt.grid[2])};
  uint32_t rc = queue.enqueu_kernel(kernel, block_dims, core_ids);
  std::cerr << "[runner] kernel done rc=" << rc << std::endl;
  if (rc != 0) {
    std::cerr << "enqueu_kernel rc=" << rc << std::endl;
    return 7;
  }

  for (int c = 0; c < n_cores; ++c) {
    const int core = opt.core_base + c;
    for (size_t i = 0; i < args.size(); ++i) {
      if (!args[i].is_out)
        continue;
      const std::string path =
          direct_spm ? expand_core(args[i].path, core) : args[i].path;
      if (direct_spm) {
        flush_cache_range(spms[c][i]->get_cpu_ptr(), allocs[i]);
        std::vector<uint8_t> host(allocs[i]);
        spm_copy(host.data(), spms[c][i]->get_cpu_ptr(), allocs[i]);
        write_file(path, host.data(), args[i].size_bytes);
      } else {
        if (CopyFromDevice(*spms[c][i], *ddrs[c][i]) != 0) {
          std::cerr << "CopyFromDevice failed for arg " << i << std::endl;
          return 8;
        }
        ddrs[c][i]->flush();
        write_file(path, ddrs[c][i]->get_cpu_ptr(), args[i].size_bytes);
      }
    }
  }

  return 0;
}
