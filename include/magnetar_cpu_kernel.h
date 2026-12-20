#ifndef MAGNETAR_CPU_KERNEL_H
#define MAGNETAR_CPU_KERNEL_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define MAGNETAR_CPU_KERNEL_ABI 1u
#define MAGNETAR_CPU_FEATURE_SSE42       (UINT64_C(1) << 0)
#define MAGNETAR_CPU_FEATURE_AVX2        (UINT64_C(1) << 1)
#define MAGNETAR_CPU_FEATURE_FMA         (UINT64_C(1) << 2)
#define MAGNETAR_CPU_FEATURE_AVX512F     (UINT64_C(1) << 3)
#define MAGNETAR_CPU_FEATURE_AVX512BW    (UINT64_C(1) << 4)
#define MAGNETAR_CPU_FEATURE_AVX512BF16  (UINT64_C(1) << 5)
#define MAGNETAR_CPU_FEATURE_AMX_BF16    (UINT64_C(1) << 6)
#define MAGNETAR_CPU_FEATURE_NEON        (UINT64_C(1) << 7)
#define MAGNETAR_CPU_FEATURE_SVE         (UINT64_C(1) << 8)

#define MAGNETAR_CPU_F32 1u
#define MAGNETAR_CPU_BF16 2u
#define MAGNETAR_CPU_ATTR_I64 1u
#define MAGNETAR_CPU_ATTR_F64 2u

/* Shape and strides each have rank elements. Strides count elements.
 * The Provider owns all storage and lends it only for the current call. */
typedef struct {
    const void *data;
    uint32_t dtype, rank;
    const int64_t *shape, *strides;
} magnetar_tensor_view;
typedef struct {
    void *data;
    uint32_t dtype, rank;
    const int64_t *shape, *strides;
} magnetar_tensor_view_mut;
typedef struct {
    const char *name;
    uint32_t kind;
    int64_t i;
    double f;
} magnetar_attribute;
typedef struct { uint64_t first, count, total; } magnetar_task_range;

/* Process only [first, first + count). No threads, allocations, retained
 * state or I/O. Return zero on success, nonzero on failure. */
typedef int32_t (*magnetar_cpu_kernel_fn)(
    const magnetar_tensor_view *inputs, uint32_t input_count,
    const magnetar_tensor_view_mut *outputs, uint32_t output_count,
    const magnetar_attribute *attributes, uint32_t attribute_count,
    void *workspace, uint64_t workspace_bytes, magnetar_task_range range);

typedef struct {
    const char *operator_name;
    uint32_t operator_version;
    uint64_t required_features, workspace_bytes_per_task;
    uint64_t (*task_count)(const magnetar_tensor_view *inputs, uint32_t input_count);
    magnetar_cpu_kernel_fn run;
} magnetar_cpu_kernel_entry;
typedef struct {
    uint32_t abi_version, entry_count;
    const magnetar_cpu_kernel_entry *entries;
} magnetar_cpu_kernel_table;

/* Return the address of a static table without performing initialization. */
const magnetar_cpu_kernel_table *magnetar_cpu_kernel_table_v1(void);

#ifdef __cplusplus
}
#endif
#endif
