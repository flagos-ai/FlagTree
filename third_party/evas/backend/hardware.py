# Copyright 2025-     FlagOS Contributors
# SPDX-License-Identifier: MIT
"""Source-owned EVAS target parameters and the SDK scheduling bound.

HardwareConfig groups die count, launch geometry, vector width and SDK target
definitions in one immutable record. epoch100 is the only enabled profile. Die IDs,
total resources and the grid bound are derived from that record.
utils.py uses the same record for host/device compiler flags and VISA headers.

launcher.py embeds the profile in SDK launch configuration and native grid
guards; eager.py uses the same profile for Python grid validation. Single-die
launches use clusters_per_die clusters; dual-die launches use total_clusters.
The launcher requires two physical dies to match the current SDK/buffer ABI.
The i32 scheduling margin remains one die's worker count in both modes.

SCHEDULER_I32_MAX describes the EvoFC scheduling loop's induction/argument ABI, not a
configurable hardware capacity. Numerical and analysis limits live separately
in include/evas/Support/CompilerLimits.h; they are not hardware properties.

Profiles describe the geometry expected by the SDK compiler's PID scheduling.
They perform no device discovery, allocation or data movement and introduce no
runtime/environment-variable selector. A new profile must be paired with target
selection and matching compiler scheduling; defining it alone does not enable
new hardware, more than two dies or a different argument/index ABI.
"""

from dataclasses import dataclass

# EvoFC AutoBlockify uses signed i32 grid arguments and loop induction variables.
SCHEDULER_I32_MAX = (1 << 31) - 1


@dataclass(frozen=True)
class HardwareConfig:
    """SDK compilation and launch parameters; fields cannot be reassigned.

    name identifies generated source/cache content. die_count is the physical
    die count, with contiguous zero-based die IDs. clusters_per_die counts
    clusters on one die, and cores_per_cluster counts workers in each cluster.
    vector_bits controls the compile-time RISC-V vector width. visa_target is
    relative to VISA's include/target directory; device_defines selects its SDK
    instruction interface. These must agree with the chosen EvoFC/SDK build.
    """

    name: str
    die_count: int
    clusters_per_die: int
    cores_per_cluster: int
    vector_bits: int
    visa_target: str
    device_defines: tuple[str, ...]

    @property
    def die_ids(self) -> tuple[int, ...]:
        """Physical die IDs; the currently enabled epoch100 profile gives (0, 1)."""
        return tuple(range(self.die_count))

    @property
    def workers_per_die(self) -> int:
        """Number of physical workers used by one die's PID schedule."""
        return self.clusters_per_die * self.cores_per_cluster

    @property
    def total_clusters(self) -> int:
        """Physical cluster count across all dies."""
        return self.die_count * self.clusters_per_die

    @property
    def total_workers(self) -> int:
        """Physical worker count across all dies; not the per-die PID stride."""
        return self.die_count * self.workers_per_die

    @property
    def max_grid_programs(self) -> int:
        """Maximum grid product under the current i32 scheduling ABI.

        AutoBlockify steps by one die's worker count. Reserve that margin below
        INT32_MAX so the final loop increment cannot overflow, including in
        dual-die mode. This is a scheduling bound, not a memory/caching budget.
        """
        return SCHEDULER_I32_MAX - self.workers_per_die

    def die_affinity_mask(self, die: int) -> int:
        """Return the SDK affinitymap bitmask targeting one physical die."""
        if not isinstance(die, int) or isinstance(die, bool) or die not in self.die_ids:
            raise ValueError(f"EVAS die affinity must be one of {self.die_ids}, got {die!r}")
        return 1 << die


# The only enabled target; keep aligned with EvoFC AutoBlockify's epoch100 mapping.
EPOCH100 = HardwareConfig(name="epoch100", die_count=2, clusters_per_die=4, cores_per_cluster=4, vector_bits=1024,
                          visa_target="evamind/evamind-v1", device_defines=("__evamind_v1", "__EVAMIND_DEVICE_V1"))
